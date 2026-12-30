"""Shared KV-cache sizing primitives.

Used by ``perplexity-report.py``, ``perplexity.py`` and ``gguf-meta-extract.py``,
so the three cannot drift apart. **Stdlib only.**
"""

import sys
from typing import NamedTuple

# Flat bits per weight, block overhead included. The inline `=> N/M` derivations
# are the on-disk block layout in bits (total block bits / block values).
BPW = {
    "f32": 32.0,
    "f16": 16.0,
    "bf16": 16.0,
    "q8_0": 8.5,  # d(fp16)=16 + qs(8b*32)=256 => 272/32
    "q5_1": 6.0,  # d(fp16)=16 + m(fp16)=16 + qh(1b*32)=32 + qs(4b*32)=128 => 192/32
    "q5_0": 5.5,  # d(fp16)=16 + qh(1b*32)=32 + qs(4b*32)=128 => 176/32
    "q4_1": 5.0,  # d(fp16)=16 + m(fp16)=16 + qs(4b*32)=128 => 160/32
    "q4_0": 4.5,  # d(fp16)=16 + qs(4b*32)=128 => 144/32
    "iq4_nl": 4.5,  # d(fp16)=16 + qs(4b*32)=128 => 144/32 (same size as q4_0)
    # beellama.cpp low/high-bit KV quants (block of 32 unless noted; d/m = fp16
    # scale/min), checked against ggml-common.h static_asserts.
    "q6_1": 7.0,  # d(fp16)=16 + m(fp16)=16 + qs(6b*32)=192 => 224/32
    "q6_0": 6.5,  # d(fp16)=16 + qs(6b*32)=192 => 208/32
    "q3_1": 4.0,  # d(fp16)=16 + m(fp16)=16 + qs(3b*32)=96 => 128/32
    "q3_0": 3.5,  # d(fp16)=16 + qs(3b*32)=96 => 112/32
    "q2_1": 3.0,  # d(fp16)=16 + m(fp16)=16 + qs(2b*32)=64 => 96/32
    "q2_0": 2.25,  # QK2_0=64: d(fp16)=16 + qs(2b*64)=128 => 144/64
    # beellama.cpp KVarN N-bit cache: 128x128 tile, N-bit payload + per-row/col
    # fp16 scales. Per element = (16384*N + 6144) / 16384 = N + 3/8 bpw (K==V).
    "kvarn8": 8.375,  # 8 + 3/8
    "kvarn6": 6.375,  # 6 + 3/8
    "kvarn5": 5.375,  # 5 + 3/8
    "kvarn4": 4.375,  # 4 + 3/8
    "kvarn3": 3.375,  # 3 + 3/8
    "kvarn2": 2.375,  # 2 + 3/8
    # TheTom's TurboQuant
    "turbo4": 4.25,  # 4.25 bits/val
    "turbo3": 3.5,  # 3.5 bits/val
    "turbo2": 2.5,  # 2.5 bits/val
    # K-quant types (block of 256), not used for a KV cache; kept for reference
    "q2_k": 2.5,
    "q3_k_s": 2.5,
    "q3_k_m": 3.0,
    "q3_k_l": 3.5,
    "q4_k_s": 4.0,
    "q4_k_m": 4.5,
    "q5_k_s": 5.0,
    "q5_k_m": 5.5,
    "q6_k": 6.0,
    # TheTom's TurboQuant K-quant types, likewise reference only
    "tq3_1s": 4.0,
    "tq4_1s": 5.0,
}


def resolve_bpw(name: str) -> float:
    key = name.strip().lower()
    try:
        return BPW[key]
    except KeyError:
        print(f"WARNING: unknown quant '{name}', using 32.0 bpw", file=sys.stderr)
        return 32.0


# `-ctk kvarnN` selects a structured KVarN cache *and* a plain ggml fallback type
# (`kvarn_fallback_cache_type` in common/arg.cpp), which is what a cache that
# never receives the KVarN params stores -- every component of DeepSeek-V4's
# bespoke cache (llama-kv-cache-dsv4.cpp passes `llama_kvarn_default_params()`).
KVARN_FALLBACK = {
    "kvarn2": "q2_0",
    "kvarn3": "q3_0",
    "kvarn4": "q4_0",
    "kvarn5": "q5_0",
    "kvarn6": "q6_0",
    "kvarn8": "q8_0",
}

# Head dims KVarN can quantize (`llama_kvarn_head_slices` in src/llama-kvarn.cpp):
# the CUDA kernels rotate each head through a Walsh-Hadamard transform in fixed
# 128-element slices, so a head must be exactly 1, 2 or 4 slices wide.
KVARN_HEAD_DIMS = (128, 256, 512)

# A KVarN cache keeps a **persistent** f16 staging ring beside its quantized
# records: KVarN quantizes a whole 128-token tile at once and the tile being
# filled has to live somewhere exact (llama-kv-cache-kvarn.cpp `k_stage`/
# `v_stage`, allocated in the same buffer and unconditional). Its depth is
# `n_stage_tokens = KVAR_N_GROUP * stage_groups * n_stream`:
#   * non-SWA: `stage_groups = llama_kvarn_non_swa_tail_groups() * n_seq_max + 1`
#     -- the +1 is the live tile, the 2 per sequence the rollback reserve;
#   * SWA: `stage_groups = KVAR_N_SWA_TAIL_GROUPS`, and a single stream is
#     mandatory (`GGML_ASSERT(n_stream == 1)`).
KVARN_GROUP = 128  # KVAR_N_GROUP: tokens per KVarN tile
KVARN_NON_SWA_TAIL_GROUPS = 2  # llama_kvarn_non_swa_tail_groups(): a constant 2
KVARN_SWA_TAIL_GROUPS = 2  # KVAR_N_SWA_TAIL_GROUPS


# Per-model KV-cache geometry. ModelKV captures the layer geometry and models
# beellama v0.4.1's persistent KV-cache allocation (commits cc71513 + e289bb8,
# "compact SWA precision-tail storage"):
#   * full-attention layers keep a shared quant body over the whole context
#     (kv_unified) plus a per-sequence f16 exact-tail overlay of (N + R) rows;
#   * a sliding-window group whose tail covers its window is a bodyless exact f16
#     ring of (window + R) rows per sequence; otherwise a quant body over the
#     window plus a per-sequence (tail + R) f16 overlay;
#   * a `compressed` group (DeepSeek-V4's CSA / HCA / lightning-indexer caches)
#     keeps one row per `ratio` tokens per sequence, tail-less, padded to 256
#     cells;
#   * a KVarN run adds the persistent f16 staging ring on top of either token
#     group.
# N is the resolved tail, R the rollback horizon (1 whenever a tail exists;
# llama-kv-cache-tail.cpp: persistent rows = (N + R) * n_seq_max, sink = 0). The
# sink / ubatch / tile padding are graph-local and are NOT counted here, so the
# figure is deployment-dependent. Derived from reading the v0.4.1 source; NOT
# re-validated against v0.4.1 llama-server logs.
F16_BPW = 16  # bits per f16 cache element
# Persistent exact rows = (N + R) per sequence, R = rollback horizon (cparams
# kv_tail_rollback_tokens; defaults to 1 when a tail is present).
KV_TAIL_ROLLBACK = 1


class CacheGroupSize(NamedTuple):
    """One layer group's contribution to the cache, as returned by
    ``ModelKV.cache_breakdown``. ``key_dim`` / ``value_dim`` are that group's own
    head dims (``value_dim == 0`` for a K-only group), so a caller never has to
    reach back into ``ModelKV`` for them."""

    name: str
    layers: int  # cache layers, loop expansion included
    kv_heads: float
    key_dim: int
    value_dim: int
    note: str  # human-readable row derivation
    nbytes: float


class CompressedKV(NamedTuple):
    """A cache group that stores one row per ``ratio`` tokens, not one per token.

    DeepSeek-V4 keeps its history in three of these next to a tiny raw
    sliding-window cache (llama-kv-cache-dsv4.cpp): CSA (one row per 4 tokens),
    HCA (one per 128) and the lightning-indexer LID (one per 4, at the indexer
    head dim). Each is a plain ``llama_kv_cache`` of ``GGML_PAD(ceil(n_ctx /
    ratio), 256)`` cells *per sequence*, K-only, at the run's K quant, no tail.

    ``ratio = 1`` is a plain full-context side cache, tail-less and so not
    expressible as a full-attention group (DeepSeek-V3.2 / GLM-DSA indexer key
    cache, llama-kv-cache-dsa.cpp). ``ratio = 0`` is a buffer that does not scale
    with the context, of ``fixed_rows`` rows: DSV4's per-cache compressor ring
    state, two f32 tensors (kv + score) of ``n_embd_state`` per layer, hence
    ``key_dim == value_dim == n_embd_state`` and ``elem_bpw = 32``.
    """

    name: str
    layers: int  # physical blocks in the group, before loop expansion
    kv_heads: float
    key_dim: int  # per-head key dim (the whole row width when kv_heads == 1)
    value_dim: int  # 0 for a K-only cache
    ratio: int = 0  # tokens per stored row; 0 => `fixed_rows`
    fixed_rows: int = 0  # rows when ratio == 0
    pad: int = 1  # row count is padded up to a multiple of this
    elem_bpw: float = 0.0  # 0 => the run's K/V quant; >0 => forced (f32 state)
    # One set of rows per sequence, as for a `unified = false` cache. False means
    # a single shared allocation, which is how the full-attention body above is
    # modelled (kv_unified).
    per_seq: bool = True


class ModelKV(NamedTuple):
    """KV-cache geometry of a model: enough to size its cache at any context.

    Full-attention layers cache the whole context; sliding-window (SWA) layers
    cache only the most recent ``sliding_window_size`` tokens. The KV-head count
    is uniform within a group but may differ between groups (Gemma's global
    layers use fewer KV heads than its local ones), so each group carries its
    own count. Layers with no KV cache (hybrid conv/recurrent layers) are in
    neither count.

    Only the product ``layers * kv_heads`` of a group enters the arithmetic, so a
    model whose per-layer count varies *within* a group is described by passing
    the group average as a fractional ``*_kv_heads`` -- what
    ``gguf-meta-extract.py`` does for a GGUF with a per-layer ``head_count_kv``
    array.

    ``value_dim`` 0 expresses an MLA / latent cache (DeepSeek, GLM-4.6+): a
    single fused entry per token per layer, width in ``key_dim``, stored at the
    K cache type.

    The two layer counts are **cache layers**. For an ordinary transformer they
    are the physical blocks (``{arch}.block_count``). A looped / recursive
    transformer gives every pass its own KV-cache layer, so the cache spans
    ``block_count * num_loops`` layers: set ``n_loops`` and never pre-multiply
    the layer counts by hand. When a loop adds a different cache group per pass
    (``GLM-5.4``, ``sensenova_loop``) the counts are already the final cache
    layers and ``n_loops`` stays 1.

    ``compressed`` groups are additive to the two token groups: a DeepSeek-V4
    layer holds a raw sliding-window row *and* a compressed row.
    """

    full_attn_layers: int  # physical blocks, before loop expansion
    full_attn_kv_heads: float  # KV heads per full-attention layer
    sliding_window_layers: int  # physical blocks, before loop expansion
    sliding_window_kv_heads: float  # KV heads per sliding-window layer
    sliding_window_size: int  # tokens; 0 when the model has no SWA
    key_dim: int  # per-head key dimension
    value_dim: int  # per-head value dimension
    # `{arch}.num_loops`: passes over the physical blocks, each with its own
    # cache layer (llama.cpp: `n_layer_all = block_count * num_loops`). 1 for
    # every ordinary transformer.
    n_loops: int = 1
    # Sub-token-rate cache groups (DeepSeek-V4's CSA / HCA / LID + their
    # compressor state); empty for every ordinary transformer.
    compressed: tuple[CompressedKV, ...] = ()

    @property
    def full_attn_layers_all(self) -> int:
        """Full-attention cache layers, loop expansion included."""
        return self.full_attn_layers * self.n_loops

    @property
    def sliding_window_layers_all(self) -> int:
        """Sliding-window cache layers, loop expansion included."""
        return self.sliding_window_layers * self.n_loops

    @property
    def support_kvarn(self) -> bool:
        """Whether this geometry admits a ``kvarn*`` cache type.

        KVarN quantizes a 128x128 tile, so every cached head dim must be one of
        ``KVARN_HEAD_DIMS``. llama-context.cpp checks that per layer before
        allocating, and ``fail_if_unsupported`` defaults to true with no CLI
        override: a run that asks for ``-ctk kvarnN`` on a narrower head *fails
        to start*, so a report must not quote KVarN figures for such a model. A
        zero ``value_dim`` is not checked -- it encodes the absence of a V cache,
        not a head dim. Arch-level exclusions (MLA, DSA, DFlash, caches never
        handed the KVarN params) are the caller's to apply.
        """
        dims = (self.key_dim, self.value_dim) if self.value_dim else (self.key_dim,)
        return all(dim in KVARN_HEAD_DIMS for dim in dims)

    @property
    def elems_per_token(self) -> int:
        """K+V cache elements per token over all *token-rate* cache layers, loop
        expansion included and *ignoring* the SWA window cap (the no-SWA baseline,
        not the allocation). Multiply by a context length for elems, by bpw/8 for
        bytes. ``compressed`` groups are excluded -- use ``compressed_rows`` for
        their geometry."""
        width = self.key_dim + self.value_dim
        return int(
            self.full_attn_layers_all * self.full_attn_kv_heads * width
            + self.sliding_window_layers_all * self.sliding_window_kv_heads * width
        )

    def _exact_rows(self, exact_tokens: int, n_parallel: int) -> int:
        """Persistent exact-tail rows for a group: (N + R) per sequence."""
        return (exact_tokens + KV_TAIL_ROLLBACK) * n_parallel

    def _swa_tail(self, ctx_size: int, tail: int) -> int:
        """The exact tail a sliding-window group actually gets. llama-context.cpp
        clamps it to the window (`kv_tail_tokens_swa = min(N, n_ctx, n_swa)`) and
        `llama_kv_cache_iswa` hands that clamped value to whichever cache class
        it builds, so a `--kv-tail-tokens` above the window buys nothing here."""
        return min(tail, min(ctx_size, self.sliding_window_size))

    def _kvarn_stage_rows(self, n_parallel: int, swa: bool) -> int:
        """Persistent f16 staging rows a KVarN cache holds for this group:
        `KVAR_N_GROUP * stage_groups * n_stream` in llama-kv-cache-kvarn.cpp,
        modelled unified (`n_stream = 1`). These rows are *additional* to the
        quantized records, which already span the whole context, and independent
        of the tail -- an exact tail is a third allocation.

        Two SWA-only approximations remain. `kvarn_record_groups_per_stream`
        gives the sliding-window records `ceil(window / 128) + 1` tiles plus the
        in-flight ubatch, a few hundred tokens more than the window itself, which
        is not modelled. And on an interleaved-SWA model with `n_seq_max > 1`,
        `llama_kvarn_iswa_policy_for` returns STANDARD_SWA_FALLBACK: the
        sliding-window half is then a *plain* cache at `KVARN_FALLBACK`, and
        sizing it needs the quant *names*, which this API does not take.
        """
        groups = (
            KVARN_SWA_TAIL_GROUPS if swa else KVARN_NON_SWA_TAIL_GROUPS * n_parallel + 1
        )
        return KVARN_GROUP * groups

    def _full_group_bytes(
        self,
        ctx_size: int,
        bpw_k: float,
        bpw_v: float,
        tail: int,
        n_parallel: int,
        kvarn: bool = False,
    ) -> float:
        """Unified full-attention group: a shared quant body over the whole
        context, a per-sequence f16 exact-tail overlay of (tail + R) rows (absent
        for an exact f16 body or a zero tail), and a KVarN run's persistent f16
        staging ring."""
        layers, heads = self.full_attn_layers_all, self.full_attn_kv_heads
        stage = self._kvarn_stage_rows(n_parallel, swa=False) if kvarn else 0

        def side(head_dim: int, bpw: float) -> float:
            elems = layers * heads * head_dim
            body = elems * ctx_size * bpw / 8 + elems * stage * F16_BPW / 8
            if bpw >= F16_BPW or tail <= 0:  # exact body -> no overlay
                return body
            return body + elems * self._exact_rows(tail, n_parallel) * F16_BPW / 8

        return side(self.key_dim, bpw_k) + side(self.value_dim, bpw_v)

    def _swa_group_bytes(
        self,
        ctx_size: int,
        bpw_k: float,
        bpw_v: float,
        tail: int,
        n_parallel: int,
        kvarn: bool = False,
    ) -> float:
        """Sliding-window group. The tail is first clamped to the window
        (``_swa_tail``). When it then covers the window (or the body is exact
        f16) the group is a bodyless exact f16 ring of (window + R) rows per
        sequence; otherwise a quant body over the window plus a per-sequence
        (tail + R) f16 overlay, plus a KVarN run's persistent f16 staging ring.
        """
        layers, heads = self.sliding_window_layers_all, self.sliding_window_kv_heads
        window = min(ctx_size, self.sliding_window_size)
        tail = self._swa_tail(ctx_size, tail)
        stage = self._kvarn_stage_rows(n_parallel, swa=True) if kvarn else 0

        def side(head_dim: int, bpw: float) -> float:
            elems = layers * heads * head_dim
            # A KVarN cache never collapses to a bodyless ring: its records span
            # the window whatever the tail asks for.
            if not kvarn and (tail >= window or bpw >= F16_BPW):
                return elems * self._exact_rows(window, n_parallel) * F16_BPW / 8
            body = elems * window * bpw / 8  # quant body over the window
            body += elems * stage * F16_BPW / 8
            if tail <= 0:  # no exact tail -> body only
                return body
            return body + elems * self._exact_rows(tail, n_parallel) * F16_BPW / 8

        return side(self.key_dim, bpw_k) + side(self.value_dim, bpw_v)

    def compressed_rows(self, group: CompressedKV, ctx_size: int) -> int:
        """Rows a compressed group holds per sequence at ``ctx_size`` tokens:
        ``GGML_PAD(ceil(ctx / ratio), pad)``, or its fixed row count."""
        rows = group.fixed_rows if group.ratio <= 0 else -(-ctx_size // group.ratio)
        pad = max(1, group.pad)
        return -(-rows // pad) * pad

    def _comp_group_bytes(
        self,
        group: CompressedKV,
        ctx_size: int,
        bpw_k: float,
        bpw_v: float,
        n_parallel: int,
    ) -> float:
        """A compressed group: one row per ``ratio`` tokens (or a fixed row
        count), no exact-tail overlay."""
        rows = self.compressed_rows(group, ctx_size)
        if group.per_seq:
            rows *= n_parallel
        layers = group.layers * self.n_loops
        width = group.key_dim * (group.elem_bpw or bpw_k) + group.value_dim * (
            group.elem_bpw or bpw_v
        )
        return layers * group.kv_heads * width / 8 * rows

    def compressed_note(
        self, group: CompressedKV, ctx_size: int, n_parallel: int
    ) -> str:
        rows = self.compressed_rows(group, ctx_size)
        if group.ratio == 1:
            note = f"1 row per tok -> {rows} rows"
        elif group.ratio > 1:
            note = f"1 row per {group.ratio} tok -> {rows} rows"
        else:
            note = f"{rows} fixed rows"
        if group.elem_bpw:
            note += f" @ {group.elem_bpw:g} bpw"
        if n_parallel > 1 and group.per_seq:
            note += f" x{n_parallel} seq"
        return note

    def get_total_kv_cache_size(
        self,
        ctx_size: int,
        bpw_k: float,
        bpw_v: float,
        kv_tail_tokens: int,
        n_parallel: int,
        kvarn: bool = False,
    ) -> float:
        """Total K+V cache bytes at ``ctx_size`` tokens for ``n_parallel``
        parallel sequences, modelling llama-server's actual allocation. ``kvarn``
        says the run asked for a ``kvarn*`` cache type, which is a different
        cache class and not derivable from bpw -- pass it, or the f16 staging
        ring goes missing (``_kvarn_stage_rows``). Callers that substitute
        ``KVARN_FALLBACK`` for an architecture whose bespoke cache never sees the
        KVarN params must pass ``False``: such a run stores the plain type and
        allocates no ring."""
        total = 0.0
        if self.full_attn_layers:
            total += self._full_group_bytes(
                ctx_size, bpw_k, bpw_v, kv_tail_tokens, n_parallel, kvarn
            )
        if self.sliding_window_layers:
            total += self._swa_group_bytes(
                ctx_size, bpw_k, bpw_v, kv_tail_tokens, n_parallel, kvarn
            )
        for group in self.compressed:
            total += self._comp_group_bytes(group, ctx_size, bpw_k, bpw_v, n_parallel)
        return total

    def cache_breakdown(
        self,
        ctx_size: int,
        bpw_k: float,
        bpw_v: float,
        kv_tail_tokens: int,
        n_parallel: int,
        kvarn: bool = False,
    ) -> list[CacheGroupSize]:
        """Per-group derivation for the tooltip. Groups with no layers are
        omitted, so a model whose every layer is sliding-window (DeepSeek-V4)
        yields no full-attention row."""
        lossy = max(bpw_k, bpw_v) < F16_BPW
        rows: list[CacheGroupSize] = []

        def stage_note(swa: bool) -> str:
            if not kvarn:
                return ""
            return f" + f16 kvarn stage {self._kvarn_stage_rows(n_parallel, swa)} rows"

        if self.full_attn_layers:
            if not lossy:
                full_note = f"exact f16 body {ctx_size} tok"
            elif kv_tail_tokens > 0:
                full_note = (
                    f"body {ctx_size} tok + f16 exact tail "
                    f"{self._exact_rows(kv_tail_tokens, n_parallel)} rows"
                )
            else:  # lossy body, no overlay -- same shape as the SWA branch below
                full_note = f"quant body {ctx_size} tok"
            rows.append(
                CacheGroupSize(
                    "full-attn",
                    self.full_attn_layers_all,
                    self.full_attn_kv_heads,
                    self.key_dim,
                    self.value_dim,
                    full_note + stage_note(swa=False),
                    self._full_group_bytes(
                        ctx_size, bpw_k, bpw_v, kv_tail_tokens, n_parallel, kvarn
                    ),
                )
            )
        if self.sliding_window_layers:
            window = min(ctx_size, self.sliding_window_size)
            swa_tail = self._swa_tail(ctx_size, kv_tail_tokens)
            if not kvarn and (swa_tail >= window or not lossy):
                rows_n = self._exact_rows(window, n_parallel)
                swa_note = f"bodyless exact f16 ({window}+{KV_TAIL_ROLLBACK})x{n_parallel} = {rows_n} rows"
            elif swa_tail > 0:
                swa_note = (
                    f"body {window} tok + f16 exact tail "
                    f"{self._exact_rows(swa_tail, n_parallel)} rows"
                )
            else:
                swa_note = f"quant body {window} tok"
            rows.append(
                CacheGroupSize(
                    "sliding-window",
                    self.sliding_window_layers_all,
                    self.sliding_window_kv_heads,
                    self.key_dim,
                    self.value_dim,
                    swa_note + stage_note(swa=True),
                    self._swa_group_bytes(
                        ctx_size, bpw_k, bpw_v, kv_tail_tokens, n_parallel, kvarn
                    ),
                )
            )
        for group in self.compressed:
            rows.append(
                CacheGroupSize(
                    group.name,
                    group.layers * self.n_loops,
                    group.kv_heads,
                    group.key_dim,
                    group.value_dim,
                    self.compressed_note(group, ctx_size, n_parallel),
                    self._comp_group_bytes(group, ctx_size, bpw_k, bpw_v, n_parallel),
                )
            )
        return rows


# KV heads within a group are uniform, so full/sliding counts are just
# layers * kv_heads. Matched case-insensitively as the first key (longest first,
# so "Ternary-Bonsai-27B" wins over "Bonsai-27B") that is a substring of the
# model reference on the llama-perplexity command line (-hf / -m / --model).
#
# Geometry was read from the GGUF headers of the models pinned in models.ini.
# Transcribe each hparam as it appears in the header, and put `num_loops` in
# `n_loops`. Do NOT fold one field into another: every derived quantity is a
# ModelKV method, so a curated entry and a GGUF-derived one always agree.
#
# The layer counts are **cache layers, not `block_count`** -- the two coincide
# only for an ordinary dense transformer. Read them off the extractor's
# derivation block, which handles the two ways a block holds no cache: a
# NextN/MTP block sits past `n_layer()`, and a hybrid's linear-attention blocks
# keep a fixed-size recurrent state instead (a `CompressedKV` row, per
# `_recurrent_state_group`).
MODEL_KV: dict[str, ModelKV] = {
    "Qwen3.6-35B-A3B": ModelKV(
        full_attn_layers=10,
        full_attn_kv_heads=2,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=256,
        value_dim=256,
        compressed=(
            CompressedKV(
                "recurrent state", 30, 1, 24576, 524288, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    "Qwen3.6-27B": ModelKV(
        full_attn_layers=16,
        full_attn_kv_heads=4,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=256,
        value_dim=256,
        compressed=(
            CompressedKV(
                "recurrent state", 48, 1, 30720, 786432, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    "Qwen3.5-9B": ModelKV(
        full_attn_layers=8,
        full_attn_kv_heads=4,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=256,
        value_dim=256,
        compressed=(
            CompressedKV(
                "recurrent state", 24, 1, 24576, 524288, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # `sensenova_loop` (sensenova/SenseNova-Loop-9B-GGUF) is the one entry whose
    # layer counts are **visits**. `n_loops` must stay 1: the file stores the
    # looped block once and counts one block per visit in `block_count` (`blk.0`-
    # `blk.27` and `blk.52`-`blk.56`; 28-51 alias 4-27), so the plan is already
    # expanded. Only blocks 4..27 loop, so no single multiplier fits either: 8
    # full-attention + 24 recurrent physical layers, the 24 inside the loop
    # making 56 visits -> **14** cache layers and **42** recurrent states. The
    # MTP block (`blk.56`) is in neither group (`_ARCH_MTP_NO_CACHE`). 256-dim
    # heads on both sides, so `support_kvarn` holds: `create_memory` has no
    # bespoke cache here and the default hybrid branch hands the attention half
    # `params.kvarn`. Same gated-delta trunk as Qwen3.5-9B: n_embd_r 24576,
    # n_embd_s 524288 f32 elems per visit per sequence.
    "SenseNova-Loop-9B": ModelKV(
        full_attn_layers=14,
        full_attn_kv_heads=4,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=256,
        value_dim=256,
        compressed=(
            CompressedKV(
                "recurrent state", 42, 1, 24576, 524288, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # Qwen4 preview (`qwen4exp`): block_count 48 at `full_attention_interval` 4
    # leaves **12** cache layers; the other 36 are gated-delta linear-attention
    # blocks. Three side groups, all `compressed`:
    # * `idx (indexer)` -- `llama_memory_hybrid_idx` fools a plain
    #   `llama_kv_cache` with a hparam copy whose `n_head_kv_arr` is all 1s and
    #   whose `n_embd_head_k_full` is `attention.indexer.key_length` (128) times
    #   `indexer_kpool_row` (2, its QSA k-pool keeping the raw and the pooled key
    #   in one row) = 256, one row per token, no exact tail, shared across
    #   sequences. It doctors the K side only, so `has_v = !is_mla()` still
    #   holds -- and qwen4exp declares no MLA head dims, so unlike DeepSeek's
    #   identically built LID cache this one allocates a V of
    #   `attention.value_length` x 1 = 256 that the graph never reads.
    #   Transcribed as allocated, not as intended.
    # * `recurrent state` -- llama_hparams::n_embd_r/n_embd_s over the 36 linear
    #   blocks: (ssm.conv_kernel-1) * (ssm.inner_size + 2*ssm.group_count*
    #   ssm.state_size) = 30720 conv elems + ssm.state_size*ssm.inner_size =
    #   786432 state elems, f32, per layer per sequence.
    # * `ple conv state` -- `llama_memory_recurrent`'s third tensor
    #   `cache_ple_r_l`: (ple.conv_kernel-1) * ple.ngram_size *
    #   hyper_connection.count * n_embd = 92160 f32 elems. One layer: `ple.layers`
    #   is [1], a recurrent block, allocated behind `filter_recr`.
    #
    # The n-gram table itself (`per_layer_token_embd.weight`) is *weights*, read
    # straight from the mmap -- see gguf_common.ARCH_LAZY_TENSORS.
    "Qwen3.8-Flash-Next": ModelKV(
        full_attn_layers=12,
        full_attn_kv_heads=2,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=256,
        value_dim=256,
        compressed=(
            CompressedKV("idx (indexer)", 12, 1, 256, 256, ratio=1, per_seq=False),
            CompressedKV(
                "recurrent state", 36, 1, 30720, 786432, fixed_rows=1, elem_bpw=32.0
            ),
            CompressedKV("ple conv state", 1, 1, 92160, 0, fixed_rows=1, elem_bpw=32.0),
        ),
    ),
    # `qwen4exp` again, in the smaller 35B-A3B shape
    # (unsloth/Qwen4-35B-A3B-GGUF/UD-IQ4_XS): `block_count` 41,
    # `nextn_predict_layers` 1, a 41-entry `attention.recurrent_layers` array --
    # 30 recurrent trunk blocks, 10 full-attention trunk blocks, one
    # full-attention MTP block. That last block has `attn_k`/`attn_v` tensors,
    # but the trunk's `filter_attn` / `filter_idx` in llama-model.cpp require
    # `il < n_layer()`, so the main cache has **10** layers, not the 11 an
    # `attn_k` tensor count suggests (qwen4exp joins `_ARCH_MTP_NO_CACHE` in the
    # extractor). `head_count_kv` is 2, key/value lengths 256.
    #
    # The same three side groups as Qwen3.8-Flash-Next, at this model's sizes:
    # the k-pool indexer row is `indexer.key_length` 128 x `indexer_kpool_row` 2
    # = 256 K with an unused 256-wide V beside it; the 30 recurrent blocks hold
    # 24576 f32 conv elems and 524288 f32 state elems each; the single recurrent
    # PLE layer (block 1) adds 3*3*4*2048 = 73728 f32 elems. The QSA
    # `compress_ratios` select indexer pooling, not a compressed KV group.
    "Qwen4-35B-A3B": ModelKV(
        full_attn_layers=10,
        full_attn_kv_heads=2,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=256,
        value_dim=256,
        compressed=(
            CompressedKV("idx (indexer)", 10, 1, 256, 256, ratio=1, per_seq=False),
            CompressedKV(
                "recurrent state", 30, 1, 24576, 524288, fixed_rows=1, elem_bpw=32.0
            ),
            CompressedKV("ple conv state", 1, 1, 73728, 0, fixed_rows=1, elem_bpw=32.0),
        ),
    ),
    "Gemma4-E2B": ModelKV(
        full_attn_layers=7,
        full_attn_kv_heads=1,
        sliding_window_layers=28,
        sliding_window_kv_heads=1,
        sliding_window_size=512,
        key_dim=512,
        value_dim=512,
    ),
    "Gemma4-E4B": ModelKV(
        full_attn_layers=7,
        full_attn_kv_heads=2,
        sliding_window_layers=35,
        sliding_window_kv_heads=2,
        sliding_window_size=512,
        key_dim=512,
        value_dim=512,
    ),
    "Gemma4-12B": ModelKV(
        full_attn_layers=8,
        full_attn_kv_heads=1,
        sliding_window_layers=40,
        sliding_window_kv_heads=8,
        sliding_window_size=1024,
        key_dim=512,
        value_dim=512,
    ),
    "Gemma4-26B-A4B": ModelKV(
        full_attn_layers=5,
        full_attn_kv_heads=2,
        sliding_window_layers=25,
        sliding_window_kv_heads=8,
        sliding_window_size=1024,
        key_dim=512,
        value_dim=512,
    ),
    "Gemma4-31B": ModelKV(
        full_attn_layers=10,
        full_attn_kv_heads=4,
        sliding_window_layers=50,
        sliding_window_kv_heads=16,
        sliding_window_size=1024,
        key_dim=512,
        value_dim=512,
    ),
    # Layer counts are the non-zero entries of the per-layer
    # `attention.head_count_kv` array, not `block_count`: the other blocks are
    # shortconv layers with no KV cache, carrying a `n_embd * (shortconv.l_cache
    # - 1)` f32 state instead (no `n_embd_s` half -- LFM2 has no SSM state).
    "LFM2.5-230M": ModelKV(
        full_attn_layers=6,
        full_attn_kv_heads=8,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=64,  # kvarn not supported
        value_dim=64,
        compressed=(
            CompressedKV("recurrent state", 8, 1, 2048, 0, fixed_rows=1, elem_bpw=32.0),
        ),
    ),
    "LFM2.5-8B-A1B": ModelKV(
        full_attn_layers=6,
        full_attn_kv_heads=8,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=64,  # kvarn not supported
        value_dim=64,
        compressed=(
            CompressedKV(
                "recurrent state", 18, 1, 4096, 0, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # block_count=30; head_count_kv is 8 on blocks 2, 5, 9, 13, 17, 21, 24, 27.
    "LFM2.5-2.6B": ModelKV(
        full_attn_layers=8,
        full_attn_kv_heads=8,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=64,  # kvarn not supported
        value_dim=64,
        compressed=(
            CompressedKV(
                "recurrent state", 22, 1, 4096, 0, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # LFM3 (block_count 24): `head_count_kv` is 4 on the 11 even blocks 2..22
    # and 0 on the other 13, which are shortconv blocks. Its own
    # `attention.sliding_window_pattern` marks blocks 4, 8, 12, 16 and 20, so 5
    # of the 11 cache layers hold 256 tokens and the other 6 hold all of it.
    # The recurrent state is LFM2's, one dimension wider: `(shortconv.l_cache - 1)
    # * n_embd` = 12288 f32 per layer per sequence, no `n_embd_s` half. 128-dim
    # heads pass `support_kvarn`; whether llama.cpp hands LFM3 the KVarN params
    # at all is the arch-level question left to the caller.
    "LFM3-1.7B": ModelKV(
        full_attn_layers=6,
        full_attn_kv_heads=4,
        sliding_window_layers=5,
        sliding_window_kv_heads=4,
        sliding_window_size=256,
        key_dim=128,
        value_dim=128,
        compressed=(
            CompressedKV(
                "recurrent state", 13, 1, 12288, 0, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # `bailingmoe3` hybrid: `attention.head_count_kv` is 1 on the 7 MLA blocks
    # and 0 on the other 35, which are KDA (Kimi delta-net) linear-attention
    # blocks holding a fixed-size recurrent state instead:
    # llama_hparams::n_embd_r/n_embd_s = 3*(ssm.conv_kernel-1)*n_head*kda.head_dim
    # (36864) + kda.head_dim^2*n_head (524288) f32 elems per layer per sequence.
    #
    # `attention.key_length` = 576 is already the cached latent (kv_lora_rank 512
    # + rope.dimension_count 64), and `key_length_mla`/`value_length_mla`
    # (192/128) are present, so `is_mla()` holds and `attention.value_length`
    # (512) must not be counted. KVarN is doubly out: the MLA cache path is
    # rejected outright and 576 is not a KVarN head dim.
    #
    # block_count 43 with nextn_predict_layers 1, so n_layer() = 42 and block 42
    # is an MTP head. `is_recr_impl` is written only below n_layer() (and
    # zero-initialised), so the MTP block passes the hybrid's default attention
    # filter (`!is_recr`, llama-memory-hybrid.cpp) and `llama_kv_cache` gives it
    # a real 8th MLA cache layer; only the recurrent state stops at `n_layer()`.
    "Ling-3.0-flash": ModelKV(
        full_attn_layers=8,
        full_attn_kv_heads=1,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=576,  # kvarn not supported
        value_dim=0,
        compressed=(
            CompressedKV(
                "recurrent state", 35, 1, 36864, 524288, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # Same `bailingmoe3` hybrid one size down: block_count 24, `head_count_kv` 1
    # on blocks 3, 7, 11, 15, 19, 23 (MLA) and 0 on the 18 KDA blocks. No
    # `nextn_predict_layers`, so no MTP cache layer. n_head = 16 halves the
    # recurrent state per layer: 18432 + 262144 f32 elems. Same MLA latent (576,
    # no V cache), same KVarN exclusion.
    "Ling-3.0-tiny": ModelKV(
        full_attn_layers=6,
        full_attn_kv_heads=1,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=576,  # kvarn not supported
        value_dim=0,
        compressed=(
            CompressedKV(
                "recurrent state", 18, 1, 18432, 262144, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # Same `bailingmoe3` hybrid one size up: block_count 72, `head_count_kv` 1 on
    # every 8th block (9 MLA layers) and 0 on the 63 KDA blocks. No
    # `nextn_predict_layers`, so 9 cache layers, not 9+1. n_head = 64 doubles
    # the recurrent state per layer: 73728 + 1048576 f32 elems. Same MLA latent
    # (576, no V cache), same KVarN exclusion.
    "Ling-3.1-flash": ModelKV(
        full_attn_layers=9,
        full_attn_kv_heads=1,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=576,  # kvarn not supported
        value_dim=0,
        compressed=(
            CompressedKV(
                "recurrent state", 63, 1, 73728, 1048576, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # Looped transformer: block_count=22, num_loops=2 -> 44 cache layers.
    # Both values go in as-is; ModelKV does the multiplication.
    "Nanbeige4.2-3B": ModelKV(
        full_attn_layers=22,
        full_attn_kv_heads=8,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=128,
        value_dim=128,
        n_loops=2,
    ),
    # Laguna's hybrid SWA (3:1, window 512) lives in the arch code, not the GGUF
    # metadata; per models.ini: 36 sliding-window + 12 full layers, 8 KV heads.
    "Laguna-S-2.1": ModelKV(
        full_attn_layers=12,
        full_attn_kv_heads=8,
        sliding_window_layers=36,
        sliding_window_kv_heads=8,
        sliding_window_size=512,
        key_dim=128,
        value_dim=128,
    ),
    # The one entry whose token cache is NOT where the context lives. `deepseek4`
    # calls set_swa_pattern(0), so all 43 blocks are sliding-window at the
    # 128-token `attention.sliding_window`, and the history sits in the three
    # compressed side caches `llama_kv_cache_dsv4` allocates next to it. K-only
    # throughout: `dsv4_make_k_only()` fakes is_mla() on every cache hparam copy
    # so `attention.value_length` (512) is never allocated.
    #
    # The groups follow `attention.compress_ratios` (2 layers at 0, i.e. no
    # compressed cache; 21 at 4 -> CSA; 20 at 128 -> HCA) and, on the CSA layers,
    # `attention.indexer.key_length` = 128 -> LID with head_count_kv forced to 1.
    # Each compressed cache owns a context-independent f32 compressor ring state
    # of `state_size` rows x two tensors (kv + score) of `n_embd_state`.
    #
    # KVarN never reaches any of these caches (KVARN_FALLBACK), and the exact
    # tail reaches only the raw window: the compressed caches are built with
    # tail 0, and llama-context.cpp clamps the SWA tail to the window, so every
    # `--kv-tail-tokens >= 128` is the same allocation.
    "DeepSeek-V4-Flash": ModelKV(
        full_attn_layers=0,
        full_attn_kv_heads=0,
        sliding_window_layers=43,
        sliding_window_kv_heads=1,
        sliding_window_size=128,
        key_dim=512,
        value_dim=0,
        compressed=(
            CompressedKV("csa", 21, 1, 512, 0, ratio=4, pad=256),
            CompressedKV("csa state", 21, 1, 1024, 1024, fixed_rows=8, elem_bpw=32.0),
            CompressedKV("hca", 20, 1, 512, 0, ratio=128, pad=256),
            CompressedKV("hca state", 20, 1, 512, 512, fixed_rows=128, elem_bpw=32.0),
            CompressedKV("lid (indexer)", 21, 1, 128, 0, ratio=4, pad=256),
            CompressedKV("lid state", 21, 1, 256, 256, fixed_rows=8, elem_bpw=32.0),
        ),
    ),
    # Shares nothing with V4-Flash except the K-only fused latent. CSA2
    # ("compressed sparse attention 2") inverts the layout: only the `kv_source`
    # layers -- the 4 blocks carrying `attn_compressor_kv` (layers 2, 8, 14 at
    # ratio 2, layer 20 at ratio 1) -- pool their attention into latents that
    # every ratio-carrying layer then attends, so the compressed history is ONE
    # cache per source layer. The lightning-indexer keys sit in that same row:
    # the V4.1 branch of `llama_kv_cache_dsv4` sets the compressed head dim to
    # `n_embd_head_k + indexer_head_size` (512 + 128 = 640) with one kv head, so
    # a row is `[kv | index K]` and V4.1's `kv_lid` cache is filtered out
    # (`filter_lid` is V4-only). The tensor table says the same --
    # `indexer.attn_k`/`indexer.k_norm` live only on those 4 layers, and the
    # extra `attention.indexer.source_layers` (24, 28, 32, 36) own no rows. Rows
    # are padded to 256 cells as in DSV4. Each ratio also owns a compressor ring
    # of `ratio` rows x two f32 tensors of `key_length`: `csa_state_size` and
    # HCA's `state_size` are both the ratio on V4.1, so the ratio-1 source has a
    # 1-row ring, not none.
    # Raw cache: all 40 blocks sliding-window at 128 (K-only fused latent).
    #
    # Same two caveats as V4-Flash: KVarN never reaches these caches (V4.1 shares
    # the `LLM_ARCH_DEEPSEEK4` branch of `create_memory`, whose cache is built
    # with `llama_kvarn_default_params()` -- see KVARN_FALLBACK), and the tail
    # reaches only the raw window (clamped to 128).
    "DeepSeek-V4.1-Flash": ModelKV(
        full_attn_layers=0,
        full_attn_kv_heads=0,
        sliding_window_layers=40,
        sliding_window_kv_heads=1,
        sliding_window_size=128,
        key_dim=512,
        value_dim=0,
        compressed=(
            CompressedKV("comp kv r1", 1, 1, 640, 0, ratio=1, pad=256),
            CompressedKV("comp kv r2", 3, 1, 640, 0, ratio=2, pad=256),
            CompressedKV("comp state r1", 1, 1, 512, 512, fixed_rows=1, elem_bpw=32.0),
            CompressedKV("comp state r2", 3, 1, 512, 512, fixed_rows=2, elem_bpw=32.0),
        ),
    ),
    # GLM-5.4 (`glm-loop`): GLM-5.2's `glm-dsa` trunk with a repeated core.
    # `block_count` 78 (no MTP block), `loop.start` 26, `loop.end` 54,
    # `loop.count` 2. `glm-dsa.cpp` appends `loop_end - loop_start` = 28 extra
    # cache slots (`n_layer_all` 106) that alias the core's weights (26..53) and
    # are the only layers with `is_swa_impl` set. The physical blocks stay
    # full-attention, so `llama_kv_cache_dsa_iswa` splits into:
    #
    # * DSA MLA cache (`llama_kv_cache_dsa`): the 78 physical layers, K-only at
    #   the 576-dim latent (`kv_lora_rank` 512 + `rope.dimension_count` 64;
    #   `key_length_mla`/`value_length_mla` 256/256 make `is_mla()` true and
    #   `attention.value_length` 512 is never cached). `head_count_kv` is 1.
    #   The second pass attends the first pass's MLA rows
    #   (`get_mla()->get_k(visit - width)`) and allocates no full cache rows of
    #   its own.
    # * SWA cache (plain `llama_kv_cache`): the 28 appended slots, K-only at the
    #   same 576-dim width (`attention.key_length_swa` falls back to
    #   `key_length`), window `attention.sliding_window` 128. The second pass
    #   stores its own K here and appends the window to the DSA-selected rows in
    #   one softmax. `llama_kv_cache_dsa_iswa` sizes this cache
    #   `GGML_PAD(min(ctx, n_swa + n_ubatch), 256)` cells (768 at the default
    #   `-ub 512`), which ModelKV's SWA group models as the 128-token window
    #   like every other SWA model -- the ubatch/padding is deployment-dependent.
    # * LID indexer cache (`llama_kv_cache_dsa`'s `kv_lid`): one head of
    #   `attention.indexer.key_length` 128, K-only, ratio 1, on the 21 layers
    #   whose `attention.indexer.types` flag is true (0, 1, 2 and every fourth
    #   through 74); appended slots are flagged false.
    #
    # `n_loops` stays 1: ModelKV multiplies both token-rate groups by it, while
    # the repeated core's second pass adds the 28 SWA-only slots above, not a
    # second copy of every full-attention layer (nor 2x the LID cache).
    # KVarN never reaches `llama_kv_cache_dsa_iswa` (it takes no KVarN params)
    # and the 576-dim latent is outside `KVARN_HEAD_DIMS` anyway.
    "GLM-5.4": ModelKV(
        full_attn_layers=78,
        full_attn_kv_heads=1,
        sliding_window_layers=28,
        sliding_window_kv_heads=1,
        sliding_window_size=128,
        key_dim=576,  # kvarn not supported
        value_dim=0,
        compressed=(
            CompressedKV("lid (indexer)", 21, 1, 128, 0, ratio=1, per_seq=False),
        ),
    ),
    # Hy4-preview (`AngelSlim/Hy4-preview-GGUF`). Note the spelling: these GGUFs
    # ship `general.architecture = hyv4`, their own port of the upstream `hy_v4`
    # loader, which does not run on stock llama.cpp. MLA + DSA, `block_count` 78:
    #
    # * every block caches -- no MTP head, nothing recurrent, no
    #   `attention.sliding_window` -- so 78 full-context cache layers.
    # * MLA: `attention.key_length` = 576 is already the cached latent
    #   (`attention.kv_lora_rank` 512 + `rope.dimension_count` 64), and
    #   `key_length_mla` / `value_length_mla` (256/256) are present, so
    #   `is_mla()` holds and `attention.value_length` (512) must NOT be counted.
    # * DSA: `llama_kv_cache_dsa`'s second, tail-less cache (`kv_lid`) holds the
    #   lightning-indexer keys, built by fooling a plain `llama_kv_cache` with a
    #   hparam copy whose `n_head_kv_arr` is all 1s and whose
    #   `n_embd_head_k_full` is `attention.indexer.key_length` = 128. K-only,
    #   because that copy keeps MLA and `has_v = !is_mla()`. One row per token,
    #   at the run's K quant, shared across sequences (`kv_unified`).
    #
    # The `lid` layer count is all 78, NOT the 21 layers that own an indexer
    # (`attention.indexer.is_full`, layers 0, 1, 5, 9, ... 73, 77): upstream's
    # `hy_v4` branch passes `filter_lid = is_indexer_full(il)`, but the published
    # `hyv4` build passes `nullptr` for both filters, so every layer is
    # allocated an indexer cache only 21 of them ever write or read. Mirrored as
    # allocated; a re-conversion upstream would drop that row to 21 layers.
    #
    # KVarN is doubly out: `llama_kvarn_validate_runtime` rejects MLA before the
    # head-dim test, and 576 is not one of `KVARN_HEAD_DIMS`.
    "Hy4-preview": ModelKV(
        full_attn_layers=78,
        full_attn_kv_heads=1,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=576,  # kvarn not supported
        value_dim=0,
        compressed=(
            CompressedKV("lid (indexer)", 78, 1, 128, 0, ratio=1, per_seq=False),
        ),
    ),
    # Hy4.1-flash (`AngelSlim/Hy4.1-flash-GGUF`): `hy_v4_flash`, whose runnable
    # reference is the open llama.cpp PR #32517 (head 0a054d0b), not the pinned
    # fork. Reading only its generic GGUF hparams counts the MTP block and misses
    # the k-pool indexer; both rules live in gguf-meta-extract too. From that
    # loader:
    #
    # * `block_count` = 43 with `nextn_predict_layers` = 1, so n_layer() = 42 and
    #   `create_memory` filters the main caches with `il < n_layer()`, leaving the
    #   MTP block to a separate speculative-decoding context. Of the 42 trunk
    #   layers, `attention.sliding_window_pattern` marks 30 at 512 tokens; the
    #   other 12 (0, 1, 5, 9, ... 41) are sparse full-context layers.
    #   `head_count_kv` is the scalar 1.
    # * MLA as on Hy4-preview: `attention.key_length` 576 is the cached latent
    #   (kv_lora_rank 512 + rope 64), the MLA impl dims 256/256 are present, and
    #   the declared `attention.value_length` 512 is not cached. KVarN is out
    #   both because 576 is not a KVarN head dim and because llama.cpp rejects
    #   MLA.
    # * The 12 sparse layers carry the k-pool indexer. `llama_memory_idx_iswa`
    #   builds its side cache with one kv head, no V (it fools `llama_kv_cache`
    #   into MLA), one row per token, no exact tail, and `kv_unified` inherited
    #   from the main context. The row is `attention.indexer.key_length` 128 times
    #   `indexer_kpool_row` 3 -- the raw key, its gate and the pooled key -- so it
    #   is 384 elements wide, not 128. The pool size (`attention.indexer.kpool` 4)
    #   and top_k (2048) select rows at runtime and do not change the allocation.
    # The Engram n-gram table is weights, not cache: the 4 modules (layers
    # 1/11/21/31) share one lazily read `per_layer_token_embd.weight`, which
    # gguf-meta-extract reports separately from resident weights.
    "Hy4.1-Flash": ModelKV(
        full_attn_layers=12,
        full_attn_kv_heads=1,
        sliding_window_layers=30,
        sliding_window_kv_heads=1,
        sliding_window_size=512,
        key_dim=576,  # kvarn not supported
        value_dim=0,
        compressed=(
            CompressedKV("idx (k-pool)", 12, 1, 384, 0, ratio=1, per_seq=False),
        ),
    ),
    # `inkling2_loop` (ggml-org/Inkling-2-Mini-GGUF): 24 physical blocks, four
    # full-attention (5, 11, 17, 23) and 20 SWA at 1024 tokens.
    # `loop.start/end/count` 6/18/3 make the loader allocate `24 + 2*(18-6) = 48`
    # cache slots; the loop core has the same 1:5 full:SWA mix as the whole
    # stack, so the effective expansion factor is exactly 2. `n_loops` is that
    # factor, not the model's three execution passes -- the slots alias the
    # core's weights but each keeps its own KV and shortconv state
    # (src/models/inkling2-loop.cpp).
    #
    # Every layer also keeps a shortconv history on top of its KV cache:
    # `n_sconv_channels = 2*n_embd_k_gqa + 2*n_embd = 2*(8*128) + 2*2304 = 6656`,
    # and `shortconv.l_cache = 4` gives 3 rows of f32 per layer per sequence
    # (llama-hparams.cpp's `n_embd_r()`). 24 physical states x2 gives the same
    # 48 allocations as the attention slots.
    "Inkling-2-Mini": ModelKV(
        full_attn_layers=4,
        full_attn_kv_heads=8,
        sliding_window_layers=20,
        sliding_window_kv_heads=8,
        sliding_window_size=1024,
        key_dim=128,
        value_dim=128,
        n_loops=2,
        compressed=(
            CompressedKV(
                "shortconv state", 24, 1, 19968, 0, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # Mistral 5 NemoChonk Preview, `nemochonk` arch
    # (AtomicChat/NemoChonk-Nano-95B-A7B-Preview-GGUF): `block_count` 40 with
    # `attention.head_count_kv` 1 on eight full-attention blocks (3, 7, 12, 17,
    # 22, 27, 32, 36) and 0 on the other 32, which are GDP (Gated Delta
    # Product) recurrent blocks. `attention.key_length` / `value_length` 256,
    # `attention.head_count` 16. No SWA, MLA or MTP block.
    #
    # The lightning indexer is a K-only side cache in `llama_memory_hybrid_idx`
    # on those eight attention layers, one row per token, one head of
    # `attention.indexer.key_length` 128 kept in the run's K type (the cache
    # fakes MLA so `has_v = !is_mla()` is false).
    #
    # Each GDP block holds a per-sequence f32 recurrent state (llama-hparams.cpp,
    # `ssm_householder_count` 3): q = ssm.group_count (24) * ssm.state_size (128)
    # = 3072; n_embd_r = (conv_kernel 4 - 1) * (q + 3 * (q + ssm.inner_size
    # 1536)) = 50688; n_embd_s = state_size^2 * group_count = 393216.
    "NemoChonk-Nano-95B-A7B-Preview": ModelKV(
        full_attn_layers=8,
        full_attn_kv_heads=1,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=256,
        value_dim=256,
        compressed=(
            CompressedKV("idx (indexer)", 8, 1, 128, 0, ratio=1, per_seq=False),
            CompressedKV(
                "recurrent state", 32, 1, 50688, 393216, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # Same GDP + sparse-MQA architecture, Flash 422B-A24B shape, as converted
    # by mrfakename/NemoChonk-Flash-422B-A24B-Preview-GGUF (its GGUFs carry
    # `general.architecture = mistral5`, while the Nano one spells it
    # `nemochonk`). `block_count` 52: 12 full-attention blocks (3, 7, 11, 15,
    # 19, 23, 27, 32, 36, 40, 44, 48) with 1 kv-head and 256/256 head dims, and
    # 40 GDP recurrent blocks. The 12 attention layers each own an indexer
    # (`attention.indexer.types` is true there), again K-only at 128 dims.
    #
    # GDP state: q = 40 * 128 = 5120; n_embd_r = 3 * (5120 + 3 * (5120 + 2560))
    # = 84480; n_embd_s = 128^2 * 40 = 655360 f32 elems per layer per sequence.
    "NemoChonk-Flash-422B-A24B-Preview": ModelKV(
        full_attn_layers=12,
        full_attn_kv_heads=1,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=256,
        value_dim=256,
        compressed=(
            CompressedKV("idx (indexer)", 12, 1, 128, 0, ratio=1, per_seq=False),
            CompressedKV(
                "recurrent state", 40, 1, 84480, 655360, fixed_rows=1, elem_bpw=32.0
            ),
        ),
    ),
    # `k2-horizon`: three plain GQA stacks -- no SWA, no MLA, no MTP, no
    # recurrent blocks -- so `block_count` is the cache layer count. MoVA
    # ("mixture of value attention") changes **nothing** for the cache: on the
    # 36B's 45 MoE blocks `attn_v_gate` routes 4 of 64 `attn_v_exps` experts per
    # token, but the router reads the token's own normed hidden state and
    # `build_routed_value()` sums the selected experts into a single row of
    # `n_embd_v_gqa` = 8 x 128 before `build_attn()` sees it, so the cache is
    # handed exactly the 1024-wide V a plain `attn_v` produces. The 3 leading
    # dense blocks use that plain `attn_v` anyway. `attn_gate` is likewise
    # cache-neutral: a softplus gate on the attention result, not on K or V.
    # MoVA is a *weights* story, and unlike the FFN experts beside it
    # `--cpu-moe` cannot offload it (`_VALUE_EXPERTS` in gguf-meta-extract.py).
    "K2-Horizon-MoVA-36B-A4B": ModelKV(
        full_attn_layers=48,
        full_attn_kv_heads=8,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=128,
        value_dim=128,
    ),
    # Dense `k2-horizon`, 36 blocks: no MoE, no MoVA, no `attn_gate`. Identical
    # cache geometry at both sizes -- they differ only in `embedding_length` and
    # `feed_forward_length`, neither of which the cache sees.
    "K2-Horizon-7B": ModelKV(
        full_attn_layers=36,
        full_attn_kv_heads=8,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=128,
        value_dim=128,
    ),
    "K2-Horizon-3.7B": ModelKV(
        full_attn_layers=36,
        full_attn_kv_heads=8,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=128,
        value_dim=128,
    ),
    "Muse-Glimmer-30B": ModelKV(
        full_attn_layers=13,
        full_attn_kv_heads=2,
        sliding_window_layers=39,
        sliding_window_kv_heads=2,
        sliding_window_size=2048,
        key_dim=128,
        value_dim=128,
    ),
    "MiniCPM5-2B": ModelKV(
        full_attn_layers=42,
        full_attn_kv_heads=2,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=128,
        value_dim=128,
    ),
    # `minicpm5_moe` (openbmb/MiniCPM5-15B-A2.5B-GGUF): plain GQA trunk, no SWA,
    # MLA, recurrent blocks, MTP block or indexer, so `block_count` 28 is the
    # cache layer count. `attention.head_count_kv` is the scalar 2, key/value
    # lengths 128. `leading_dense_block_count` 1 does not touch the cache.
    "MiniCPM5-15B-A2.5B": ModelKV(
        full_attn_layers=28,
        full_attn_kv_heads=2,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=128,
        value_dim=128,
    ),
    "Maple-Preview": ModelKV(
        full_attn_layers=6,
        full_attn_kv_heads=4,
        sliding_window_layers=18,
        sliding_window_kv_heads=4,
        sliding_window_size=512,
        key_dim=128,
        value_dim=128,
    ),
    # `mimo2` (ggml-org/MiMo-V2.6-Flash-RL-GGUF): block_count 48, no recurrent,
    # MLA or MTP blocks, so 9 + 39 = block_count. Interleaved SWA is declared as
    # a per-layer `attention.sliding_window_pattern` bool array (so mimo2 needs
    # no _ARCH_SWA_PATTERN entry): 0 = full attention on blocks 0, 5, 11, 17, 23,
    # 29, 35, 41, 47 -- exactly the 9 layers whose `head_count_kv` is 4 -- and
    # 1 = sliding window on the other 39, at `attention.sliding_window` 128 with
    # 8 KV heads; those are also precisely the 39 layers carrying an `attn_sinks`
    # tensor. `attention.key_length` 192 / `value_length` 128. KVarN is out on
    # the 192-dim K: not one of KVARN_HEAD_DIMS, and llama-server refuses to
    # start rather than falling back.
    "MiMo-V2.6-Flash-RL": ModelKV(
        full_attn_layers=9,
        full_attn_kv_heads=4,
        sliding_window_layers=39,
        sliding_window_kv_heads=8,
        sliding_window_size=128,
        key_dim=192,  # kvarn not supported
        value_dim=128,
    ),
    # `flint` (`unsloth/flint-GGUF`, "Flint Preview"): the plainest geometry in
    # this table, and the reference for checking that a curated entry and the
    # same model derived from its header agree. `block_count` 49 IS the cache
    # layer count: `create_tensor_qkv` on every block (plain GQA, no MLA), no
    # linear-attention block, no `nextn_predict_layers` block past `n_layer()`
    # and no n-gram table to read lazily, so no `compressed` row.
    #
    # Interleaved SWA, and here the pattern is not optional: the loader takes it
    # with `ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, is_swa_impl)`, so
    # every Flint GGUF ships the per-layer array and `_ARCH_SWA_PATTERN` needs no
    # entry. 35 layers window at `attention.sliding_window` 513; the 14
    # full-context ones are blocks 0, 1, 5, 9, ... 45, 48.
    #
    # `attention.rope_pattern` (also required) is that same array, and per
    # llama-hparams.h 1 = use RoPE -- so the 35 windowed layers rotate and the 14
    # full-context ones are NoPE. Cache-neutral, but it is why the two arrays are
    # identical, which otherwise reads like a converter pasted one key into the
    # other. `attn_sinks` sits on all 49 blocks; it is a weight, not a cache.
    #
    # 128-dim heads on both sides, so KVarN is real here rather than assumed:
    # `create_memory` has no FLINT case, and its default branch builds a plain
    # `llama_kv_cache_iswa` handed `params.kvarn` plus the tail parameters, while
    # `llama_kvarn_context_route_for` routes every non-DFLASH trunk as OWNED. So
    # `flint` belongs in neither `_ARCH_NO_KVARN` nor `_ARCH_SWA_PATTERN`.
    "Flint": ModelKV(
        full_attn_layers=14,
        full_attn_kv_heads=4,
        sliding_window_layers=35,
        sliding_window_kv_heads=4,
        sliding_window_size=513,
        key_dim=128,
        value_dim=128,
    ),
    # Xing4.1-Preview (`zephel01/Xing4.1-Preview-32G96G-GGUF`, `general.name`
    # Xing4.1-Preview, `general.architecture = deepseek32`,
    # `general.base_model.0.repo_url` XingChen-AGI/Xing4.1-Preview): 45-layer
    # wide-and-shallow MLA + DSA MoE, 285B total / 17B active, native 1M context.
    #
    # * `block_count` 46 with `nextn_predict_layers` 1. `deepseek32` is in
    #   `_ARCH_MTP_NO_CACHE` in gguf-meta-extract.py (`filter_attn` requires
    #   `il < n_layer()`), so the MTP block is cached only in a separate
    #   speculative-decoding context: 45 full-attention cache layers, 1 KV head.
    #   No SWA, no loop, no recurrent state.
    # * MLA: `attention.key_length` 576 (`kv_lora_rank` 512 + rope 64) is the
    #   cached latent; `key_length_mla`/`value_length_mla` 192/128 make
    #   `is_mla()` true, so `attention.value_length` 512 is not cached.
    #   `head_count_kv` is 1 for every cached layer.
    # * DSA: `llama_kv_cache_dsa`'s `kv_lid` side cache holds one head of
    #   `attention.indexer.key_length` 128, K-only, ratio 1, on all 45 cached
    #   layers (`deepseek32` is not in `_ARCH_INDEXER_FULL_ONLY`), at the run's
    #   K quant and `kv_unified` (`per_seq=False`), with no exact tail.
    #
    # KVarN is out: `llama_kv_cache_dsa` takes no KVarN params and 576 is not a
    # `KVARN_HEAD_DIMS` width. Curated to match gguf-meta-extract's header
    # derivation: 45 x (576 + 128) = 31680 elems/token, 15.47 GiB f16 at 256k.
    #
    "Xing4.1-Preview": ModelKV(
        full_attn_layers=45,
        full_attn_kv_heads=1,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=576,  # kvarn not supported
        value_dim=0,
        compressed=(
            CompressedKV("lid (indexer)", 45, 1, 128, 0, ratio=1, per_seq=False),
        ),
    ),
    # Xing4.1-Flash (`XingChen-AGI/Xing4.1-Flash`) is NOT an alias of Preview:
    # different weights (none of the 46 safetensors LFS OIDs match), different
    # custom code (`Xing4_1FlashForCausalLM` vs `DeepseekV32ForCausalLM`), and
    # IndexShare on top of Preview's MLA + DSA. Derived here from the HF
    # `config.json` and `modeling_xing4_1_flash.py`, NOT from a GGUF header or a
    # llama.cpp loader -- no Flash GGUF is published yet, so treat the side-cache
    # layer count as provisional until one is.
    #
    # * Same 45 trunk layers (`num_hidden_layers` 45, `num_nextn_predict_layers`
    #   1, `kv_lora_rank` 512 + `qk_rope_head_dim` 64 = 576 MLA latent, 1 KV
    #   head, `value_dim` 0, no SWA, no KVarN) as Preview.
    # * `indexer_types` marks 12 of the 45 layers "full" (0, 1, then every
    #   fourth: 5, 9, ... 41); the 33 "shared" layers carry no indexer weights
    #   and reuse the top-k indices of the preceding full layer
    #   (`modeling_xing4_1_flash.py`: `skip_topk`, `self.indexer = None`). So
    #   only those 12 layers have a DSA `kv_lid` side cache: 1 head of
    #   `index_head_dim` 128, K-only, ratio 1, tail-less, `kv_unified`.
    #
    # 45 x 576 + 12 x 128 = 27456 elems/token, 13.41 GiB f16 at 256k
    # (Preview is 31680 elems/token / 15.47 GiB).
    "Xing4.1-Flash": ModelKV(
        full_attn_layers=45,
        full_attn_kv_heads=1,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=576,  # kvarn not supported
        value_dim=0,
        compressed=(
            CompressedKV("lid (indexer)", 12, 1, 128, 0, ratio=1, per_seq=False),
        ),
    ),
}
MODEL_KV["Majorana-1"] = MODEL_KV["Inkling-2-Mini"]
MODEL_KV["Ornith-1.5-35B"] = MODEL_KV["Qwen3.6-35B-A3B"]
MODEL_KV["Kat-Coder-V2.5-Dev"] = MODEL_KV["Qwen3.6-35B-A3B"]
MODEL_KV["Nex-N2.5-mini"] = MODEL_KV["Qwen3.6-35B-A3B"]
MODEL_KV["Ternary-Bonsai-27B"] = MODEL_KV["Qwen3.6-27B"]
MODEL_KV["Bonsai-27B"] = MODEL_KV["Qwen3.6-27B"]
MODEL_KV["Qwen3.8-27B"] = MODEL_KV["Qwen3.6-27B"]
# `nanbeige` again: 22 physical blocks, `num_loops` 2, 8 KV heads, 128-dim K and
# V -- the same cache rows as 4.2-3B. Only `context_length` (524288) and
# `rope.freq_base` (1.2e8) moved, neither of which sizes a cache. llama.cpp
# agrees: `n_layer_all` 44, `n_embd_k_gqa` 1024 and "44 layers, 704.00 MiB" at
# `n_ctx` 4096, which is 44 * 8 * 256 * 4096 * 2 bytes exactly.
MODEL_KV["Nanbeige4.3-3B"] = MODEL_KV["Nanbeige4.2-3B"]


def resolve_model(model_ref: str):
    """Return (key, spec) for the first MODEL_KV name that is a case-insensitive
    substring of ``model_ref`` (longest key first), or None."""
    if not model_ref:
        return None
    ref = model_ref.lower()
    for key, value in MODEL_KV.items():
        if key.lower() in ref:
            return key, value
    return None
