"""Shared KV-cache sizing primitives.

Used by ``perplexity-report.py`` (KLD sweep report), ``perplexity.py`` (quant
precision ordering) and ``gguf-meta-extract.py`` (VRAM estimate from a GGUF
header). Keeping the bits-per-weight table and the cache-geometry model in one
place stops the three from drifting apart.

The scripts that import this live in the same directory and are invoked as
``python scripts/<name>.py``, so ``sys.path[0]`` is ``scripts/`` and a plain
``import kv_cache_common`` resolves. (Their own file names are hyphenated and
therefore not importable, which is why this module carries the shared code.)
"""

import sys
from typing import NamedTuple

# ---------------------------------------------------------------------------
#  Bits-per-weight (bpw) conversion table.
#  Values are flat bpw.  The inline `=> N/M` derivations are the on-disk block
#  layout in bits (total block bits / block values), so they equal the bpw.
#  Includes block-overhead where relevant.
# ---------------------------------------------------------------------------
BPW = {
    "f32": 32.0,  # 32-bit float
    "f16": 16.0,  # 16-bit float
    "bf16": 16.0,  # bfloat16
    "q8_0": 8.5,  # d(fp16)=16 + qs(8b*32)=256 => 272/32
    "q5_1": 6.0,  # d(fp16)=16 + m(fp16)=16 + qh(1b*32)=32 + qs(4b*32)=128 => 192/32
    "q5_0": 5.5,  # d(fp16)=16 + qh(1b*32)=32 + qs(4b*32)=128 => 176/32
    "q4_1": 5.0,  # d(fp16)=16 + m(fp16)=16 + qs(4b*32)=128 => 160/32
    "q4_0": 4.5,  # d(fp16)=16 + qs(4b*32)=128 => 144/32
    "iq4_nl": 4.5,  # d(fp16)=16 + qs(4b*32)=128 => 144/32 (same size as q4_0)
    # beellama.cpp low/high-bit KV quants (block of 32 unless noted;
    # d/m = fp16 scale/min).  Sizes verified against ggml-common.h static_asserts.
    "q6_1": 7.0,  # d(fp16)=16 + m(fp16)=16 + qs(6b*32)=192 => 224/32
    "q6_0": 6.5,  # d(fp16)=16 + qs(6b*32)=192 => 208/32
    "q3_1": 4.0,  # d(fp16)=16 + m(fp16)=16 + qs(3b*32)=96 => 128/32
    "q3_0": 3.5,  # d(fp16)=16 + qs(3b*32)=96 => 112/32
    "q2_1": 3.0,  # d(fp16)=16 + m(fp16)=16 + qs(2b*32)=64 => 96/32
    "q2_0": 2.25,  # QK2_0=64: d(fp16)=16 + qs(2b*64)=128 => 144/64
    # beellama.cpp KVarN N-bit cache: 128x128 tile, N-bit payload + per-row/col
    # fp16 scales.  Per element = (16384*N + 6144) / 16384 = N + 3/8 bpw (K==V).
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
    # K-quant types (block of 256) — not used for KV cache but kept for reference
    "q2_k": 2.5,
    "q3_k_s": 2.5,
    "q3_k_m": 3.0,
    "q3_k_l": 3.5,
    "q4_k_s": 4.0,
    "q4_k_m": 4.5,
    "q5_k_s": 5.0,
    "q5_k_m": 5.5,
    "q6_k": 6.0,
    # TheTom's TurboQuant K-quant types — not used for KV cache but kept for reference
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
# (`kvarn_fallback_cache_type` in common/arg.cpp), which is what actually gets
# stored by a cache that never receives the KVarN params -- e.g. every component
# of DeepSeek-V4's bespoke cache (llama-kv-cache-dsv4.cpp passes
# `llama_kvarn_default_params()`, i.e. DISABLED).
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
# 128-element slices (`KVAR_N_DIM = 128`, 128-thread launches,
# `GGML_ASSERT(head_width == 128 || 256 || 512)`), so a head must be exactly 1, 2
# or 4 slices wide. See ModelKV.support_kvarn.
KVARN_HEAD_DIMS = (128, 256, 512)

# A KVarN cache is not one tensor per layer: alongside the quantized *records*
# it keeps a **persistent** f16 staging ring, because KVarN quantizes a whole
# 128-token tile at once and the tile still being filled has to live somewhere
# exact (llama-kv-cache-kvarn.cpp, `k_stage`/`v_stage`, allocated in the same
# buffer as the records and unconditional -- "records and stages are always the
# persistent KVarN body"). Its depth is
# `n_stage_tokens = KVAR_N_GROUP * stage_groups * n_stream`:
#   * non-SWA: `tail_groups = llama_kvarn_non_swa_tail_groups() * n_seq_max` and
#     `stage_groups = tail_groups + 1` -- the +1 is the live tile, the 2 per
#     sequence are the rollback reserve;
#   * SWA: `stage_groups = tail_groups = KVAR_N_SWA_TAIL_GROUPS`, and a single
#     stream is mandatory (`GGML_ASSERT(n_stream == 1)`).
# See ModelKV._kvarn_stage_rows.
KVARN_GROUP = 128  # KVAR_N_GROUP: tokens per KVarN tile
KVARN_NON_SWA_TAIL_GROUPS = 2  # llama_kvarn_non_swa_tail_groups(): a constant 2
KVARN_SWA_TAIL_GROUPS = 2  # KVAR_N_SWA_TAIL_GROUPS


# ---------------------------------------------------------------------------
#  Per-model KV-cache geometry.
#
#  The KV-cache VRAM of a run does not follow from bpw alone. ModelKV captures
#  the model's layer geometry and models beellama v0.4.1's persistent KV-cache
#  allocation (commits cc71513 + e289bb8, "compact SWA precision-tail storage"):
#    * full-attention layers keep a shared quant body over the whole context
#      (kv_unified) plus a per-sequence f16 exact-tail overlay of (N + R) rows;
#    * a sliding-window group whose tail covers its window is a bodyless exact
#      f16 ring of (window + R) rows per sequence; otherwise a quant body over
#      the window plus a per-sequence (tail + R) f16 overlay -- with the tail
#      first clamped to the window, see ModelKV._swa_tail;
#    * a `compressed` group (DeepSeek-V4's CSA / HCA / lightning-indexer caches)
#      keeps one row per `ratio` tokens per sequence, tail-less, padded to 256
#      cells -- see CompressedKV;
#    * a KVarN run adds a persistent f16 staging ring on top of either token
#      group -- see KVARN_GROUP and ModelKV._kvarn_stage_rows.
#  N is the resolved tail, R the rollback horizon (=1 whenever a tail exists;
#  llama-kv-cache-tail.cpp: persistent rows = (N + R) * n_seq_max, sink = 0).
#  The pre-v0.4.1 per-stream sink / batch / ubatch / tile padding are now
#  graph-local (transient) and are NOT counted here. The overlay scales with the
#  tail and n_parallel, so the figure is deployment-dependent. Derived from
#  reading the v0.4.1 source; NOT yet re-validated against v0.4.1 llama-server
#  logs.
# ---------------------------------------------------------------------------
F16_BPW = 16  # bits per f16 cache element
# v0.4.1 compact precision-tail: persistent exact rows = (N + R) per sequence,
# R = rollback horizon (cparams kv_tail_rollback_tokens; defaults to 1 when a
# tail is present). The sink / ubatch / tile padding are graph-local, not here.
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

    DeepSeek-V4 keeps its whole history in three of these alongside a tiny raw
    sliding-window cache (llama-kv-cache-dsv4.cpp): CSA (one row per 4 tokens),
    HCA (one row per 128) and the lightning-indexer LID (one row per 4, at the
    indexer head dim). Each is a plain ``llama_kv_cache`` of
    ``GGML_PAD(ceil(n_ctx / ratio), 256)`` cells *per sequence*, K-only, stored at
    the run's K quant and with no exact tail.

    ``ratio = 1`` is therefore also meaningful -- one row per token, i.e. a plain
    full-context side cache such as the DeepSeek-V3.2 / GLM-DSA lightning-indexer
    key cache (llama-kv-cache-dsa.cpp), which is tail-less and so cannot be
    expressed as a full-attention group.

    ``ratio = 0`` instead describes a buffer that does not scale with the context
    at all, of ``fixed_rows`` rows -- DSV4's per-cache compressor ring state, two
    f32 tensors (kv + score) of ``n_embd_state`` per layer, hence ``key_dim ==
    value_dim == n_embd_state`` and ``elem_bpw = 32``.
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

    Attention layers fall into two groups. Full-attention layers cache the whole
    context; sliding-window (SWA) layers cache only the most recent
    ``sliding_window_size`` tokens. The KV-head count is uniform within a group
    but may differ between groups -- e.g. Gemma's global (full) layers use fewer
    KV heads than its local (sliding) layers -- so each group carries its own
    count. Layers with no KV cache (hybrid conv/recurrent layers) are left out of
    both counts.

    Only the product ``layers * kv_heads`` of a group enters the arithmetic, so a
    model whose per-layer KV-head count varies *within* a group can be described
    by passing the group average as a fractional ``*_kv_heads`` -- which is what
    ``gguf-meta-extract.py`` does when a GGUF carries a per-layer
    ``head_count_kv`` array.

    ``value_dim`` may be 0, which is how an MLA / latent cache (DeepSeek, GLM-4.6+)
    is expressed: a single fused entry per token per layer, whose width goes in
    ``key_dim`` and which is stored at the K cache type.

    The two layer counts are **physical blocks**, i.e. `{arch}.block_count`
    straight out of the GGUF. A looped / recursive transformer runs those blocks
    ``n_loops`` times and *every pass gets its own KV-cache layer*, so the cache
    spans ``block_count * num_loops`` layers; set ``n_loops`` and the arithmetic
    below expands both groups for you. Never pre-multiply the layer counts by
    hand -- ``layers_all`` / ``elems_per_token`` are the only loop-aware
    quantities and every caller must go through them.

    ``compressed`` holds any cache groups that are not one row per token -- see
    ``CompressedKV``. They are additive to the two token groups above: a
    DeepSeek-V4 layer holds a raw sliding-window row *and* a compressed row, so
    the same layer is counted in both.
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
        """Whether this geometry admits a ``kvarn*`` cache type at all.

        KVarN quantizes a 128x128 tile, so every cached head dim must be one of
        ``KVARN_HEAD_DIMS``. llama-context.cpp checks that per layer before
        allocating anything, and because ``fail_if_unsupported`` defaults to true
        with no CLI override, a run that asks for ``-ctk kvarnN`` on a narrower
        head *fails to start* -- it does not fall back. So a report must not
        quote KVarN figures for such a model: the whole LFM2 family, for one, has
        64-dim heads.

        A zero ``value_dim`` is not checked: it encodes the absence of a V cache
        (MLA / fused-latent / K-only), not a head dim.

        Head dims are all the geometry can answer. The arch-level exclusions --
        MLA, DSA, DFlash, and the architectures whose bespoke cache is never
        handed the KVarN params (see ``KVARN_FALLBACK``) -- are the caller's to
        apply.
        """
        dims = (self.key_dim, self.value_dim) if self.value_dim else (self.key_dim,)
        return all(dim in KVARN_HEAD_DIMS for dim in dims)

    @property
    def elems_per_token(self) -> int:
        """K+V cache elements per token over all *token-rate* cache layers, loop
        expansion included and *ignoring* the SWA window cap (so it is the no-SWA
        baseline, not the allocation). The quant-independent half of the sizing:
        multiply by a context length for elems, by bpw/8 for bytes.
        ``compressed`` groups are excluded -- their rows are not per-token, so
        they have no elems/token; use ``compressed_rows`` for their geometry."""
        width = self.key_dim + self.value_dim
        return int(
            self.full_attn_layers_all * self.full_attn_kv_heads * width
            + self.sliding_window_layers_all * self.sliding_window_kv_heads * width
        )

    def _exact_rows(self, exact_tokens: int, n_parallel: int) -> int:
        """Persistent exact-tail rows for a group: (N + R) per sequence
        (kv_unified). In v0.4.1 the sink and current-ubatch padding are
        graph-local, so they add no persistent rows."""
        return (exact_tokens + KV_TAIL_ROLLBACK) * n_parallel

    def _swa_tail(self, ctx_size: int, tail: int) -> int:
        """The exact tail a sliding-window group actually gets. llama-context.cpp
        clamps it to the window (`kv_tail_tokens_swa = min(N, n_ctx, n_swa)`) and
        `llama_kv_cache_iswa` hands that clamped value to the SWA cache, whichever
        cache class it builds -- so a `--kv-tail-tokens` above the window buys
        nothing on these layers. The non-KVarN path collapses to a bodyless exact
        ring at `tail >= window` and so was already right; a KVarN SWA ring keeps
        its records and a separate overlay, and without the clamp would be charged
        for an overlay several times the window it protects."""
        return min(tail, min(ctx_size, self.sliding_window_size))

    def _kvarn_stage_rows(self, n_parallel: int, swa: bool) -> int:
        """Persistent f16 staging rows a KVarN cache holds for this group.

        `KVAR_N_GROUP * stage_groups * n_stream` in
        llama-kv-cache-kvarn.cpp; modelled unified (`n_stream = 1`), as the rest
        of this module is. These rows are *additional* to the quantized records,
        which already span the whole context: the ring is where a tile lives
        until it is complete and can be quantized, so it does not shrink the
        body. Independent of the tail -- an exact tail is a third allocation.

        Two SWA-only approximations remain. `kvarn_record_groups_per_stream`
        gives the sliding-window records `ceil(window / 128) + 1` tiles plus the
        in-flight ubatch, i.e. a few hundred tokens more than the window itself,
        which is not modelled. And on an interleaved-SWA model with
        `n_seq_max > 1`, `llama_kvarn_iswa_policy_for` returns
        STANDARD_SWA_FALLBACK and the sliding-window half is a *plain* cache at
        `KVARN_FALLBACK` instead -- records, stage and bpw are all wrong there,
        and sizing it needs the quant *names*, which this API does not take.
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
        context, plus a per-sequence f16 exact-tail overlay of (tail + R) rows
        (absent for an exact f16 body or a zero tail), plus a KVarN run's
        persistent f16 staging ring."""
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
        ``GGML_PAD(ceil(ctx / ratio), pad)``, or its fixed row count when the
        group does not scale with the context."""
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
        count), with no exact-tail overlay."""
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
        parallel sequences, modelling llama-server's actual allocation. K/V quant
        widths are ``bpw_k`` / ``bpw_v`` (bits per element). ``kvarn`` says the
        run asked for a ``kvarn*`` cache type, which is a different cache class
        and not derivable from bpw -- pass it, or the f16 staging ring goes
        missing (see ``_kvarn_stage_rows``). Callers that substitute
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
# Geometry values were read from the GGUF headers of the models pinned in
# models.ini (via scripts/gguf-meta-extract.py). Transcribe each hparam as it
# appears in the header, and a `num_loops` goes in `n_loops`. Do NOT fold one
# field into another: every derived quantity is a ModelKV method, so a curated
# entry and a GGUF-derived one always agree.
#
# The layer counts are **cache layers, not `block_count`** -- the two coincide
# only for an ordinary dense transformer. Read them off the extractor's
# derivation block rather than the header, which is what makes them right for
# the two ways a block can hold no cache: a NextN/MTP block sits past
# `n_layer()`, and a hybrid's linear-attention blocks keep a fixed-size
# recurrent state instead (a `CompressedKV` row here, per `_recurrent_state_group`).
# Qwen3.5/3.6 is both at once -- of Qwen3.6-27B's 65 blocks, 48 are recurrent and
# 1 is MTP, leaving 16 that cache.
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
    # The same Qwen3.5-9B body, looped: `sensenova_loop`, from
    # `sensenova/SenseNova-Loop-9B-GGUF`. Identity, as the header carries it:
    # block_count 57, `loop.start`/`end`/`count` 4/28/2, `mhc.start`/`end` 4/28
    # over 2 streams, `nextn_predict_layers` 1, and `attention.recurrent_layers`
    # a 57-entry array (full attention every 4th block). 32 distinct decoder
    # layers, 56 executions per forward pass, 24 of them twice; head_count 16,
    # head_count_kv 4, key/value 256, no SWA, no MLA.
    #
    # This is the one entry whose layer counts are **visits**, and both of the
    # usual ways of describing a loop get it wrong here:
    #
    # * `n_loops` must stay 1. `sensenova_loop` stores the looped block ONCE and
    #   counts **one block per visit** in `block_count` (the file carries
    #   `blk.0`-`blk.27` and `blk.52`-`blk.56`; 28-51 alias 4-27), so the plan is
    #   already expanded and `ModelKV`'s `n_loops` expansion would square it.
    # * only blocks 4..27 loop, so no single multiplier describes it either: the
    #   32 physical layers are 8 full-attention + 24 recurrent, and the 24 inside
    #   the loop make 56 visits -> **14** full-attention cache layers and **42**
    #   recurrent states. Those are the two counts below, verbatim from
    #   `gguf-meta-extract.py`'s derivation block.
    #
    # The MTP block (`blk.56`, the 1 `nextn_predict_layers`) is in neither group:
    # `sensenova_loop` is in `mtp_on_hybrid_qwen`, and its hybrid filters are
    # `il < n_layer() && ...`, so the block gets a plain attention cache of its
    # own only under speculative decoding (`_ARCH_MTP_NO_CACHE`).
    #
    # `support_kvarn` holds: 256-dim heads on both sides, and `create_memory` has
    # no bespoke cache for this arch -- the default hybrid branch hands the
    # attention half `params.kvarn`. The numbers match Qwen3.5-9B's because it is
    # the same gated-delta trunk: n_embd_r = (ssm.conv_kernel-1) * (ssm.inner_size
    # + 2*ssm.group_count*ssm.state_size) = 24576, n_embd_s = ssm.state_size *
    # ssm.inner_size = 524288 f32 elems, per visit per sequence.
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
    # Qwen4 preview (`qwen4exp`): the deepest layer stack here, and the one with
    # the most ways to get it wrong. block_count = 48 at
    # `full_attention_interval` 4 leaves **12** cache layers; the other 36 are
    # gated-delta linear-attention blocks holding a recurrent state instead. On
    # top of the ordinary K/V those 12 layers drive a second, full-context cache
    # for the QSA block-sparse indexer, and the model's n-gram PLE layer adds a
    # third recurrent tensor of its own. All three are `compressed` rows:
    #
    # * `idx (indexer)` -- `llama_memory_hybrid_idx` fools a plain
    #   `llama_kv_cache` with a copy of the hparams whose `n_head_kv_arr` is all
    #   1s and whose `n_embd_head_k_full` is `attention.indexer.key_length`
    #   (128) times `indexer_kpool_row` (2, its QSA k-pool keeping the raw key
    #   and the pooled key in one row) = 256, one row per token, at the run's
    #   K/V quant and with no exact tail. It doctors the K side only, so
    #   `has_v = !is_mla()` still holds -- and qwen4exp declares no MLA head
    #   dims, so unlike DeepSeek's identically built LID cache this one really
    #   does allocate a V of `attention.value_length` x 1 = 256 beside that K,
    #   which the graph never reads. Transcribed as allocated, not as intended:
    #   3.00 of the 9.11 GiB f16 total at 256k (2.25 of 8.36 before the k-pool
    #   row was modelled).
    # * `recurrent state` -- llama_hparams::n_embd_r/n_embd_s over the 36 linear
    #   blocks: (ssm.conv_kernel-1) * (ssm.inner_size + 2*ssm.group_count*
    #   ssm.state_size) = 30720 conv elems + ssm.state_size*ssm.inner_size =
    #   786432 state elems, f32, per layer per sequence.
    # * `ple conv state` -- the n-gram PLE layer's own conv history,
    #   `llama_memory_recurrent`'s third tensor `cache_ple_r_l`:
    #   (ple.conv_kernel-1) * ple.ngram_size * hyper_connection.count * n_embd =
    #   92160 f32 elems. One layer: `ple.layers` is [1], which is a recurrent
    #   block, and the tensor is allocated behind `filter_recr`.
    #
    # The n-gram table itself (`per_layer_token_embd.weight`, 160 x 320,001,536 =
    # 26.8 GiB at UD-Q4_K_XL) is *weights*, not cache, and llama.cpp reads its
    # rows straight from the mmap -- see gguf_common.ARCH_LAZY_TENSORS and the
    # `lazy=` field of the report's model provenance.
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
    # `qwen4exp` again, in the smaller 35B-A3B shape checked against
    # `unsloth/Qwen4-35B-A3B-GGUF/UD-IQ4_XS`. The header carries `block_count`
    # 41, `nextn_predict_layers` 1 and a 41-entry `attention.recurrent_layers`
    # array: 30 recurrent trunk blocks, 10 full-attention trunk blocks and one
    # full-attention MTP block. That last block has `attn_k`/`attn_v` tensors,
    # but the trunk's `filter_attn` / `filter_idx` in llama-model.cpp require
    # `il < n_layer()`; the MTP block is allocated only in a separate
    # speculative-decoding context. So the main cache has **10** layers, not
    # the 11 an `attn_k` tensor count suggests (this is why qwen4exp now joins
    # `_ARCH_MTP_NO_CACHE` in the extractor). `head_count_kv` is 2 and
    # key/value lengths are 256.
    #
    # The three side groups are the same ones as Qwen3.8-Flash-Next, at this
    # model's sizes: the k-pool indexer row is `indexer.key_length` 128 times
    # `indexer_kpool_row` 2 = 256 K, with an unused 256-wide V beside it; the
    # 30 recurrent blocks hold (conv_kernel-1) * (inner_size + 2*group_count*
    # state_size) = 24576 f32 conv elems and state_size*inner_size = 524288 f32
    # state elems each; and the single recurrent PLE layer (block 1) adds
    # (conv_kernel-1) * ngram_size * hc.count * n_embd = 3*3*4*2048 = 73728 f32
    # elems. With those, corrected f16 / q8_0 totals at 256k are 7.56 / 4.05 GiB.
    # The QSA `compress_ratios` select indexer pooling, not a compressed KV
    # group here; the n-gram PLE table remains lazy weights, not cache.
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
    # Layer counts are the non-zero entries of the per-layer `attention.head_count_kv`
    # array, not `block_count`: the remaining blocks are shortconv layers with no KV
    # cache, carrying a `n_embd * (shortconv.l_cache - 1)` f32 state instead (and no
    # `n_embd_s` half -- LFM2 has no SSM state). At a few hundred KiB total these
    # rows change no reported figure, but leaving them out would make a curated
    # entry disagree with the same model derived from its header.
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
    # LFM3 (block_count=24) reads differently from LFM2.5 above: `head_count_kv` is 4
    # on the 11 even blocks 2..22 and 0 on the other 13, which are shortconv blocks,
    # and it does not stop there -- this arch also carries a real SWA half. Its own
    # `attention.sliding_window_pattern` marks blocks 4, 8, 12, 16 and 20, so 5 of the
    # 11 cache layers hold 256 tokens rather than the whole context and the other 6
    # hold all of it. That key is present (LFM3-1.7B publishes it per layer), so the
    # pattern needs no entry in gguf-meta-extract's table.
    #
    # The recurrent state is LFM2's, one dimension wider: `(shortconv.l_cache - 1) *
    # n_embd` = 6 * 2048 = 12288 f32 per layer per sequence, no `n_embd_s` half (LFM
    # has no SSM state). 13 shortconv blocks, context-independent, so it rides along
    # as a `CompressedKV` like every other recurrent group.
    #
    # Both head dims are 128, which is a KVarN tile, so unlike the LFM2 family this one
    # passes `support_kvarn`; whether llama.cpp hands LFM3 the KVarN params at all is
    # the arch-level question the docstring above leaves to its caller.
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
    # blocks holding a fixed-size recurrent state instead of a KV cache. That
    # state is the `compressed` row below: llama_hparams::n_embd_r/n_embd_s =
    # 3*(ssm.conv_kernel-1)*n_head*kda.head_dim (36864) +
    # kda.head_dim^2*n_head (524288) f32 elems per layer per sequence,
    # ~0.07 GiB over the 35 blocks and context-independent.
    #
    # `attention.key_length` = 576 is already the cached latent (kv_lora_rank 512 +
    # rope.dimension_count 64), and `key_length_mla`/`value_length_mla` (192/128)
    # are present, so `is_mla()` holds and llama.cpp allocates no V cache:
    # `attention.value_length` (512) must not be counted. KVarN is doubly out here
    # -- the MLA cache path is rejected outright and 576 is not a KVarN head dim.
    #
    # block_count = 43 with nextn_predict_layers = 1, so n_layer() = 42 and block
    # 42 is an MTP head. `is_recr_impl` is written only below n_layer() (and
    # zero-initialised), so the MTP block is not recurrent and the hybrid's
    # default attention filter (`!is_recr`, llama-memory-hybrid.cpp) lets it
    # through: `llama_kv_cache` loops over `n_layer_all`, so block 42 gets a real
    # 8th MLA cache layer. Only the recurrent state stops at `n_layer()` (35
    # layers, llama-memory-recurrent.cpp). Qwen3.5/3.6, STEP35 and HY_V3 are the
    # only architectures that do drop the MTP block from the main cache.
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
    # Same `bailingmoe3` hybrid one size down: block_count = 24, with
    # `attention.head_count_kv` 1 on blocks 3, 7, 11, 15, 19, 23 (MLA) and 0 on
    # the other 18 KDA blocks. No `nextn_predict_layers` in the GGUF, so every
    # block is a main layer and there is no MTP cache layer to count.
    # n_head = 16 halves the flash geometry: recurrent state per layer =
    # 3*(ssm.conv_kernel-1)*n_head*kda.head_dim (18432) +
    # kda.head_dim^2*n_head (262144) f32 elems. Same MLA latent (576, no V
    # cache), same KVarN exclusion.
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
    # Same `bailingmoe3` hybrid one size up: block_count = 72, with
    # `attention.head_count_kv` 1 on blocks 7, 15, 23, 31, 39, 47, 55,
    # 63, 71 (every 8th block -- 9 MLA layers) and 0 on the other 63
    # KDA blocks. No `nextn_predict_layers` in the GGUF, so unlike
    # Ling-3.0-flash there is no MTP block passing the hybrid `!is_recr`
    # filter: 9 cache layers, not 9+1. n_head = 64 doubles the flash
    # recurrent state per layer: 3*(ssm.conv_kernel-1)*n_head*kda.head_dim
    # (73728) + kda.head_dim^2*n_head (1048576) f32 elems. Same MLA
    # latent (576, no V cache), same KVarN exclusion.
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
    # 128-token `attention.sliding_window` -- ~5 MiB, a rounding error -- and the
    # history sits in the three compressed side caches below, which
    # `llama_kv_cache_dsv4` allocates next to it. K-only throughout:
    # `dsv4_make_k_only()` fakes is_mla() on every one of its cache hparam copies
    # to get `has_v = false`, so `attention.value_length` (512) is never allocated.
    #
    # The groups follow `attention.compress_ratios` (2 layers at 0, i.e. no
    # compressed cache; 21 at 4 -> CSA; 20 at 128 -> HCA) and, on the CSA layers,
    # `attention.indexer.key_length` = 128 -> LID with head_count_kv forced to 1.
    # Each compressed cache owns a context-independent f32 compressor ring state of
    # `state_size` rows x two tensors (kv + score) of `n_embd_state`.
    #
    # Two caveats for a sweep on this model, both arch facts rather than geometry:
    # KVarN never reaches any of these caches (see KVARN_FALLBACK), and the exact
    # tail reaches only the raw window -- the compressed caches are built with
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
    # The V4 sibling that shares nothing of the above except the K-only fused
    # latent. CSA2 ("compressed sparse attention 2") inverts the layout: instead
    # of every compressed layer keeping its own cache, only the `kv_source`
    # layers -- the 4 blocks that carry `attn_compressor_kv` (layers 2, 8, 14 at
    # ratio 2, layer 20 at ratio 1) -- pool their attention into latents that
    # every ratio-carrying layer then attends, so the compressed history is ONE
    # cache per source layer. The lightning-indexer keys are stored inside that
    # same row: the V4.1 branch of `llama_kv_cache_dsv4` sets the compressed
    # caches' head dim to `n_embd_head_k + indexer_head_size` (512 + 128 = 640)
    # with one kv head, so a row is `[kv | index K]` and V4.1's `kv_lid` cache is
    # filtered out entirely (`filter_lid` is V4-only). The tensor table says the
    # same -- `indexer.attn_k`/`indexer.k_norm` live only on those 4 layers, and
    # the extra `attention.indexer.source_layers` (24, 28, 32, 36) own no rows.
    # Together, at fp4 with the checkpoint's scale formats (288 B of latents +
    # 68 B of index keys per row), that reproduces DeepSeek's published 890
    # bytes/token global KV exactly -- 3 x 178 + 356 -- the cross-check that
    # pins this geometry. Rows are padded to 256 cells as in DSV4. Each ratio also
    # owns a compressor ring of `ratio` rows x two f32 tensors of `key_length`:
    # `csa_state_size` and HCA's `state_size` are both the ratio on V4.1, so the
    # ratio-1 source has a 1-row ring, not none.
    # Raw cache: all 40 blocks are sliding-window at 128 (K-only fused latent,
    # `attention.value_length` never allocated).
    #
    # Same two caveats as V4-Flash: KVarN never reaches these caches (V4.1 shares
    # the `LLM_ARCH_DEEPSEEK4` branch of `create_memory`, whose cache is built
    # with `llama_kvarn_default_params()` -- see KVARN_FALLBACK), and the tail
    # reaches only the raw window (clamped to 128), because the compressed caches
    # are built with tail 0.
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
    # Hy4-preview (`AngelSlim/Hy4-preview-GGUF`). Note the spelling: these
    # GGUFs ship `general.architecture = hyv4`, their own port of the upstream
    # `hy_v4` loader, shipped as a patch set in the repo -- "Neither file runs on
    # stock llama.cpp". Both are MLA + DSA, so of `block_count` 78:
    #
    # * every block caches: no `nextn_predict_layers` (no MTP head), nothing
    #   recurrent, and no `attention.sliding_window` -- this is a plain full-
    #   context trunk, so 78 cache layers.
    # * MLA: `attention.key_length` = 576 is already the cached latent
    #   (`attention.kv_lora_rank` 512 + `rope.dimension_count` 64), and
    #   `key_length_mla` / `value_length_mla` (256/256) are present, so
    #   `is_mla()` holds and llama.cpp allocates no V cache --
    #   `attention.value_length` (512) must NOT be counted.
    # * DSA: `llama_kv_cache_dsa`'s second, tail-less cache (`kv_lid`) holds the
    #   lightning-indexer keys. It is built by fooling a plain `llama_kv_cache`
    #   with a copy of the hparams whose `n_head_kv_arr` is all 1s and whose
    #   `n_embd_head_k_full` is `attention.indexer.key_length` = 128; K-only,
    #   because that copy keeps MLA and `has_v = !is_mla()`. One row per token,
    #   at the run's K quant, shared across sequences (`kv_unified`).
    #
    # The `lid` layer count is all 78, NOT the 21 layers that own an indexer
    # (`attention.indexer.is_full`, layers 0, 1, 5, 9, ... 73, 77): upstream's
    # `hy_v4` branch passes `filter_lid = is_indexer_full(il)`, but the published
    # `hyv4` build passes `nullptr` for both filters, so every layer is
    # allocated an indexer cache that only the 21 full layers ever write or read.
    # Mirrored as allocated, as always -- but if these weights are ever
    # re-converted upstream, that row drops to 21 layers (~0.7 GiB at q8_0/256k
    # instead of 2.59 GiB).
    #
    # KVarN is doubly out: `llama_kvarn_validate_runtime` rejects MLA before
    # the head-dim test, and 576 is not one of `KVARN_HEAD_DIMS` either.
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
    # Hy4-flash (`AngelSlim/Hy4-flash-GGUF`). This is `hy_v4_flash`, whose runnable
    # reference is the open llama.cpp PR #32517 (head 0a054d0b) rather than the
    # pinned fork. Reading only its generic GGUF hparams counts the MTP block and
    # misses the k-pool indexer; both rules now live in gguf-meta-extract too.
    # From that loader:
    #
    # * `block_count` = 43 with `nextn_predict_layers` = 1, so n_layer() = 42.
    #   `create_memory` filters the main caches with `il < n_layer()`, leaving the
    #   MTP block to a separate context that is only allocated for speculative
    #   decoding. Of the 42 trunk layers, `attention.sliding_window_pattern` marks
    #   30 at 512 tokens; the other 12 (0, 1, 5, 9, ... 41) are sparse full-context
    #   layers. `head_count_kv` is the scalar 1.
    # * MLA as on Hy4-preview: `attention.key_length` 576 is the cached latent
    #   (kv_lora_rank 512 + rope 64), the MLA impl dims 256/256 are present, and
    #   the declared `attention.value_length` 512 is not cached. KVarN is out both
    #   because 576 is not a KVarN head dim and because llama.cpp rejects MLA.
    # * The 12 sparse layers carry the k-pool indexer. `llama_memory_idx_iswa`
    #   builds its side cache with one kv head, no V (it fools `llama_kv_cache`
    #   into MLA), one row per token, no exact tail, and `kv_unified` inherited
    #   from the main context. The row is `attention.indexer.key_length` 128 times
    #   `indexer_kpool_row` 3 -- the raw key, its gate and the pooled key -- so it
    #   is 384 elements wide, not 128. The pool size (`attention.indexer.kpool` 4)
    #   and top_k (2048) select rows at runtime and do not change the allocation.
    # The Engram n-gram table is weights, not cache: the 4 modules (layers
    # 1/11/21/31) share one `per_layer_token_embd.weight` of 660,006,416 rows x
    # 96, created with `TENSOR_READ_LAZY` and gathered a few rows at a time from
    # the mmap. It is 59.01 GiB of this Q3_K repo's 144.70 GiB of weights, which
    # gguf-meta-extract reports separately from resident weights; `--lazy-mode
    # off` would make it resident, but still would not give it a KV-cache row.
    "Hy4-flash": ModelKV(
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
    # `inkling2_loop` (ggml-org/Inkling-2-Mini-GGUF). The GGUF has 24 physical
    # blocks, with four full-attention layers (5, 11, 17, 23) and 20 SWA layers
    # at 1024 tokens. `loop.start/end/count` 6/18/3 make the loader allocate
    # `24 + 2*(18-6) = 48` cache slots; the loop core has the same 1:5 full:SWA
    # mix as the whole stack, so the effective expansion factor is exactly 2.
    # `n_loops` is that factor, not the model's three execution passes -- the
    # slots alias the core's weights but each keeps its own KV and shortconv
    # state (src/models/inkling2-loop.cpp).
    #
    # Every layer also keeps a shortconv history on top of its KV cache:
    # `n_sconv_channels = 2*n_embd_k_gqa + 2*n_embd = 2*(8*128) + 2*2304 =
    # 6656`, and `shortconv.l_cache = 4` gives 3 rows of f32 per layer per
    # sequence (llama-hparams.cpp's `n_embd_r()`). 24 physical states x2 gives
    # the same 48 allocations as the attention slots.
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
    # `k2-horizon`. Three plain GQA stacks -- no SWA, no MLA, no MTP, no
    # recurrent blocks -- so `block_count` really is the cache layer count here
    # and the geometry is as boring as it looks. What is novel is MoVA
    # ("mixture of value attention"), and its whole significance for this table
    # is that it changes **nothing**:
    #
    # On the 36B's 45 MoE blocks the V projection is a router: `attn_v_gate`
    # (2560 x 64) picks `attention.value_expert_used_count` = 4 of
    # `attention.value_expert_count` = 64 experts out of `attn_v_exps`
    # (2560 x 1024 x 64). The tempting reading -- 4 value streams per token,
    # hence 4x the V cache -- is wrong on both counts. The router reads the
    # token's own normed hidden state, so the choice is token-local and
    # cacheable; and `build_routed_value()` SiLUs the selected experts, weights
    # them by the (optionally normalised, x`expert_weights_scale`) router probs
    # and **sums them into a single row** of `n_embd_v_gqa` = 8 x 128 before
    # `build_attn()` ever sees it. The cache is handed exactly the 1024-wide V a
    # plain `attn_v` would have produced. The 3 leading dense blocks
    # (`leading_dense_block_count`) use that plain `attn_v` anyway.
    #
    # `attn_gate` is likewise cache-neutral: a softplus output gate applied to
    # the attention result, not to K or V. `attention.group_norm_groups` only
    # regroups the RMS norms.
    #
    # So MoVA is a *weights* story, not a cache one -- 3.96 GiB of the 36B's
    # 20.82 GiB at Q4_K_M, and unlike the FFN experts beside it `--cpu-moe`
    # cannot offload it (see `_VALUE_EXPERTS` in gguf-meta-extract.py).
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
    # cache geometry at both sizes -- they differ only in `embedding_length`
    # (4096 vs 2560) and `feed_forward_length`, neither of which the cache sees.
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
    # `minicpm5_moe` (`openbmb/MiniCPM5-15B-A2.5B-GGUF`). Plain GQA trunk:
    # no SWA, MLA, recurrent blocks, MTP block or indexer, so `block_count` 28
    # is exactly the cache layer count. `attention.head_count_kv` is the scalar
    # 2 and key/value lengths are 128. `leading_dense_block_count` 1 makes block
    # 0 dense and the other 27 MoE, but FFN choice does not touch the cache.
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
    # `mimo2` (ggml-org/MiMo-V2.6-Flash-RL-GGUF): block_count 48, ordinary
    # transformer -- no recurrent, MLA or MTP blocks, so 9 + 39 = block_count.
    # Interleaved SWA is declared in the GGUF as a per-layer
    # `attention.sliding_window_pattern` bool array (so mimo2 needs no
    # _ARCH_SWA_PATTERN entry): 0 = full attention on blocks 0, 5, 11, 17, 23,
    # 29, 35, 41, 47 -- exactly the 9 layers whose `head_count_kv` is 4 -- and
    # 1 = sliding window on the other 39, at `attention.sliding_window` 128,
    # with 8 KV heads; those are also precisely the 39 layers carrying an
    # `attn_sinks` tensor. `attention.key_length` 192 / `value_length` 128.
    # KVarN is out on the 192-dim K -- not one of KVARN_HEAD_DIMS, and
    # llama-server refuses to start rather than falling back.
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
    # this table, and the one to read when checking that a curated entry and the
    # same model derived from its header agree byte for byte. The arch is a
    # preview, and its loader in the pinned fork ends `load_arch_hparams` with
    # `type = LLM_TYPE_UNKNOWN`, so nothing names its size -- `general.size_label`
    # "256x2.1B" and 12.63 GiB at UD-Q2_K_XL are all the file gives.
    #
    # `block_count` 49 IS the cache layer count: `create_tensor_qkv` on every
    # block (plain GQA, no MLA, no `attn_kv_a_mqa`), no linear-attention block
    # holding a recurrent state, no `nextn_predict_layers` block past `n_layer()`
    # and no n-gram table to read lazily. So no `compressed` row, and the
    # extractor's `total (model weights)` line is its only weight class.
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
    #
    # 32 heads x 128 = `attn_q` 2048x4096 (wider than the 2048 residual), and
    # `attention.head_count_kv` is the scalar 4 -- `attn_k`/`attn_v` 2048x512.
    # `leading_dense_block_count` 2 leaves 47 MoE blocks with 256 routed experts
    # (`expert_used_count` 6) and `expert_shared_count` 2, but the shared experts
    # do not scale with that count: flint's loader creates `ffn_*_shexp` **2-D**,
    # with no expert axis, so each MoE block ships one shared FFN of
    # `expert_shared_feed_forward_length` 1024. Weights either way -- and unlike
    # `attention.value_expert_count` of K2-Horizon, nothing here touches the
    # cache.
    "Flint": ModelKV(
        full_attn_layers=14,
        full_attn_kv_heads=4,
        sliding_window_layers=35,
        sliding_window_kv_heads=4,
        sliding_window_size=513,
        key_dim=128,
        value_dim=128,
    ),
}
MODEL_KV["Ornith-1.5-35B"] = MODEL_KV["Qwen3.6-35B-A3B"]
MODEL_KV["Kat-Coder-V2.5-Dev"] = MODEL_KV["Qwen3.6-35B-A3B"]
MODEL_KV["Nex-N2.5-mini"] = MODEL_KV["Qwen3.6-35B-A3B"]
MODEL_KV["Ternary-Bonsai-27B"] = MODEL_KV["Qwen3.6-27B"]
MODEL_KV["Bonsai-27B"] = MODEL_KV["Qwen3.6-27B"]
MODEL_KV["Qwen3.8-27B"] = MODEL_KV["Qwen3.6-27B"]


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
