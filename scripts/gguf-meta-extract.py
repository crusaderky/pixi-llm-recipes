#!/usr/bin/env python

"""
Point this at a Hugging Face repo directory (or whole repo), or at a single
.gguf file (a blob/resolve URL), containing split/single GGUF files. It finds
every .gguf file (or just the one named), downloads ONLY the header of each
(via HTTP Range requests -- a few MB, never the multi-GB tensor payload), parses
the tensor-info table, and writes a CSV with one row per tensor:

    layer, tensor_name, geometry, n_points, quant, bytes_per_point, total_bytes,
    bits_per_weight, size_source

`total_bytes` is the tensor's payload as the header's **offset column** records
it, which is what every byte figure this script prints is summed from -- see
`gguf_common.GgufHeader.sizes` for why not the quant's block size. `size_source`
says which of the two sources settled it: `table` (the block size agrees, so the
number excludes GGUF's alignment padding), `offsets` (they disagree, or the type
id is unknown here -- the file's own bytes won), or `table-unverified` (no usable
offset, i.e. the last tensor of a file whose total size went unreported).

`bits_per_weight` is `total_bytes * 8 / n_points`, the measured figure whatever
settled the size, and the one a quant name is quoted at. It equals
`bytes_per_point * 8` except where ik-llama's per-row scale overhead is part of
the payload, and it is the only bpw that means anything for a type id this table
does not describe.

Usage
-----
    pip install huggingface_hub requests        # gguf is optional (nicer names)

    # whole directory:
    python gguf_tensor_csv.py \
        https://huggingface.co/unsloth/GLM-5.2-GGUF/tree/main/UD-IQ1_S \
        -o glm52_iq1s.csv

    # single file (when several variant GGUFs share one folder):
    python gguf_tensor_csv.py \
        https://huggingface.co/owner/repo/blob/main/model-IQ2XXS.gguf \
        -o model.csv

    # glob pattern (match multiple .gguf files by name):
    python gguf_tensor_csv.py \
        'https://huggingface.co/owner/repo/blob/main/Hy3-UD128-*' \
        -o hy3_ud128.csv

    # private/gated repos:
    HF_TOKEN=hf_xxx python gguf_tensor_csv.py <url> -o out.csv

    # -v/--verbose additionally prints the KV-cache size derivation and the
    # per-layer-group breakdown behind every KV row (where the excluded
    # NextN/MTP blocks are named too)

The header parser, the ggml type table and the lazy-read rules live in
gguf_common.py, which perplexity.py shares so that a run's `# model:` provenance
records the same lazily-read byte count this script reports.
"""

import argparse
import csv
import fnmatch
import math
import re
import sys
import textwrap
from typing import NamedTuple
from urllib.parse import unquote, urlparse

import requests
from gguf_common import (
    HEADER_CAP,
    HEADER_START,
    RenumberedType,
    Truncated,
    lazy_tensor_names,
    parse_header,
    quant_info,
)
from kv_cache_common import KVARN_FALLBACK, CompressedKV, ModelKV, resolve_bpw

try:
    from huggingface_hub import HfApi, hf_hub_url
except ImportError:
    sys.exit("Need huggingface_hub:  pip install huggingface_hub")


# --------------------------------------------------------------------------- #
# Networking: list files, fetch a header prefix with a hard download cap.
# --------------------------------------------------------------------------- #
def parse_hf_url(url):
    """-> (repo_id, revision, subdir_prefix). Accepts tree/blob/bare URLs."""
    p = urlparse(url)
    parts = [unquote(x) for x in p.path.strip("/").split("/") if x]
    if len(parts) < 2:
        raise ValueError(f"cannot parse repo from URL: {url}")
    repo_id = "/".join(parts[:2])
    revision, subdir = "main", ""
    if len(parts) >= 4 and parts[2] in ("tree", "blob", "resolve"):
        revision = parts[3]
        subdir = "/".join(parts[4:])
    return repo_id, revision, subdir


def fetch_prefix(url, n, headers, timeout=120):
    """Download at most n bytes from the start of url, plus the file's total size
    when the server reported it.

    Streams and stops at n, so it is safe even if the server ignores the Range
    header. The total comes from `Content-Range` and is what lets the *last*
    tensor's size be read off its offset; it is None when the response carried
    none (a server that ignored the Range, or said `*/?`).
    """
    h = dict(headers)
    h["Range"] = f"bytes=0-{n - 1}"
    with requests.get(
        url, headers=h, stream=True, timeout=timeout, allow_redirects=True
    ) as r:
        r.raise_for_status()
        cr = r.headers.get("Content-Range", "")
        total = None
        if "/" in cr:
            try:
                total = int(cr.rsplit("/", 1)[1])
            except ValueError:
                total = None
        buf = bytearray()
        for chunk in r.iter_content(1 << 16):
            buf.extend(chunk)
            if len(buf) >= n:
                break
    return bytes(buf[:n]), total


def read_gguf_tensors(
    url, headers, start=HEADER_START, growth=4, cap=HEADER_CAP, quiet=False
):
    """Fetch increasing prefixes until the header parses.
    Returns a `gguf_common.GgufHeader` with `file_size` set when the server
    reported the total (see `fetch_prefix`)."""
    n = start
    while True:
        buf, total = fetch_prefix(url, n, headers)
        try:
            hdr = parse_header(buf)
            hdr.file_size = total
            if not quiet:
                sys.stderr.write(
                    f"    header parsed from first {len(buf) / 1e6:.1f} MB "
                    f"({len(hdr.tensors)} tensors)\n"
                )
            return hdr
        except Truncated:
            if len(buf) < n:  # got the whole file, still short
                raise ValueError("file ended before header finished parsing")
            if n >= cap:
                raise ValueError(f"header exceeds {cap} byte cap; raise --max-bytes")
            n = min(n * growth, cap)
            if not quiet:
                sys.stderr.write(
                    f"    need more bytes -> retrying with {n / 1e6:.0f} MB\n"
                )


# --------------------------------------------------------------------------- #
# Row building
# --------------------------------------------------------------------------- #
_BLK = re.compile(r"^blk\.(\d+)\.(.+)$")

# The dense (non-MoE) feed-forward matrices of a block. Their `_exps` / `_shexp`
# siblings are the routed and shared experts of an MoE block.
_DENSE_FFN = ("ffn_gate", "ffn_up", "ffn_down")

# MoVA ("mixture of value attention", `k2-horizon`): the V projection is itself a
# router over `attention.value_expert_count` experts, `attn_v_exps` replacing the
# block's plain `attn_v`. It is a routed expert tensor by name, but neither of the
# two things the `*_exps.*` bucket exists to say is true of it:
#
#   * its top-k is `attention.value_expert_used_count`, NOT the FFN router's
#     `expert_used_count` (4 of 64 vs 8 of 100 on K2-Horizon-MoVA-36B-A4B) -- so
#     the activated-bytes figure must not use the FFN's k;
#   * `--cpu-moe` cannot offload it. llama.cpp's override regex is
#     `\.ffn_(up|down|gate|gate_up)_(ch|)exps` (LLM_FFN_EXPS_REGEX in
#     common/common.h), which `attn_v_exps` does not match, so these weights stay
#     in VRAM however aggressively the FFN experts are pushed to host RAM.
#
# It changes nothing about the KV cache: build_routed_value() sums the selected
# experts' outputs into one `n_embd_v_gqa`-wide V row before build_attn(), so the
# cache is an ordinary GQA cache of the same width a plain `attn_v` would give.
_VALUE_EXPERTS = "attn_v_exps"


def build_row(ts):
    """One CSV row for a `gguf_common.TensorSize`.

    `bytes_per_point` keeps the block-payload meaning when the type table settled
    the size (the ik-llama per-row scale overhead is folded into `total_bytes` and
    is not expressible per point), and becomes the measured payload/point when the
    offsets settled it -- which is the only number that means anything for a type
    id this table does not describe, or for an unknown one.

    `bits_per_weight` is measured off the settled payload in both cases, so it is
    `bytes_per_point * 8` plus exactly that row-scale overhead -- and for an id
    with no entry in `GGML_SIZES`, it is the only bits-per-weight this file can
    report at all.
    """
    m = _BLK.match(ts.name)
    if m:
        layer, tname = m.group(1), m.group(2)
    else:
        layer, tname = "", ts.name

    geometry = "x".join(str(d) for d in ts.dims)
    n_points = math.prod(ts.dims)

    qname, block, tsize, _row_meta = quant_info(ts.ttype)
    if ts.nbytes is None:  # unknown type and no usable offset: no size info
        bpp, total = "", ""
    elif ts.source == "table" and block:
        bpp = f"{tsize / block:.6g}"
        total = ts.nbytes
    else:
        bpp = f"{ts.nbytes / n_points:.6g}" if n_points else ""
        total = ts.nbytes
    # Both operands come from the settled size and the header's own dims, so a
    # re-numbered type id still yields a real bpw; `n_points == 0` (a tensor with
    # an empty shape) has no bits per weight to report.
    bpw = f"{ts.nbytes * 8 / n_points:.6g}" if ts.nbytes and n_points else ""
    return [layer, tname, geometry, n_points, qname, bpp, total, bpw, ts.source]


def _size_source_note(gguf_headers, unverified, metadata, gib):
    """stderr note about where each tensor's byte size came from.

    A ggml type id is an integer with no registry behind it, so a quantization
    fork that re-numbered its enum makes `GGML_SIZES` -- and with it the CSV's
    `quant` column and any total derived from block sizes -- describe a format the
    file does not hold. Agention's Gyro trellis types, for instance, occupy ids
    144-149, which ik_llama.cpp spells IQ4_KS / IQ2_KS / IQ4_KSS / Q8_K16 /
    Q8_K32 / Q8_KR8 at 2.25-9.25 bpw, and hold 1.625-3.625 bpw instead.

    The offsets cannot be wrong about their own file, so sizes come from there and
    this note names the ids where the two sources disagreed.
    """
    renumbered = {}
    for hdr in gguf_headers:
        for rt in hdr.renumbered_types():
            prev = renumbered.get(rt.ttype)
            if prev is None:
                renumbered[rt.ttype] = rt
                continue
            # A split model can put the same id in several shards; one line per id.
            renumbered[rt.ttype] = RenumberedType(
                rt.ttype,
                rt.table_name,
                prev.tensors + rt.tensors,
                prev.points + rt.points,
                prev.table_bytes + rt.table_bytes,
                prev.offset_bytes + rt.offset_bytes,
            )
    note = ""
    if renumbered:
        maker = metadata.get("general.quantized_by")
        note += (
            textwrap.fill(
                "note: the byte totals below are tensor payloads read from the header's "
                "offset column, not derived from a quant's block size, because these "
                "ggml type ids do not mean what this project's type table says -- the "
                "file's own bytes disagree about how many they hold. The `quant` column "
                "keeps this table's name for the id, so on those rows it names the wrong "
                "format, and they carry `size_source=offsets`. A runtime built against "
                "the ids this table knows expects a different payload size than the file "
                "has, so it cannot read these tensors: upstream llama.cpp included."
                + (f" The file names '{maker}' as its quantizer." if maker else ""),
                width=88,
                initial_indent="  ",
                subsequent_indent=" " * 8,
            )
            + "\n"
        )
        for rt in sorted(
            renumbered.values(), key=lambda r: -abs(r.offset_bytes - r.table_bytes)
        ):
            note += (
                f'    id {rt.ttype} "{rt.table_name}" in {rt.tensors} tensor(s): '
                f"table {rt.table_bpw:.3f} bpw -> offsets {rt.offset_bpw:.3f} bpw"
                f"  ({rt.table_bytes / gib:.2f} -> {rt.offset_bytes / gib:.2f} GiB)\n"
            )
    if unverified:
        note += (
            textwrap.fill(
                "note: the offsets could not be checked for every tensor ("
                + "; ".join(sorted(set(unverified)))
                + "); those rows say `size_source=table-unverified` and keep the "
                "type table's size.",
                width=88,
                initial_indent="  ",
                subsequent_indent=" " * 8,
            )
            + "\n"
        )
    return note


# --------------------------------------------------------------------------- #
# Context / scratch VRAM estimate
# --------------------------------------------------------------------------- #
# Fixed CUDA context + driver/handle overhead per device. This is the part of
# VRAM usage that does NOT scale with context length, batch size, or KV-cache
# quantization. ~400 MiB is a rough but typical figure for the llama.cpp CUDA
# backend; adjust for your driver/GPU.
CUDA_CTX_OVERHEAD = 400 << 20


# Match the per-layer KV-cache-defining tensors by their exact (blk.N-stripped)
# name. Exact matching matters: a substring test would wrongly catch tensors
# like `indexer.attn_k.weight` (the sparse-attention lightning indexer in
# DeepSeek/GLM-style models), which is NOT part of the KV cache.
_RE_ATTN_K = re.compile(r"^blk\.\d+\.attn_k\.weight$")
_RE_ATTN_V = re.compile(r"^blk\.\d+\.attn_v\.weight$")
# MLA (Multi-head Latent Attention, e.g. DeepSeek / GLM-4.6+): llama.cpp caches
# the compressed latent produced by the kv down-projection, whose output width
# (kv_lora_rank + rope dims) IS the per-layer-per-token cache size.
_RE_MLA = re.compile(r"^blk\.\d+\.attn_kv_a_mqa\.weight$")


def _norm_per_layer(val, n_layer):
    """Coerce a scalar-or-list hparam into a length-n_layer list, or None."""
    if val is None:
        return None
    if isinstance(val, list):
        return val[:n_layer] if len(val) >= n_layer else None
    return [val] * n_layer


def _n_loops(md):
    """Effective cache-layer expansion factor of a looped model, >= 1.

    An arch that carries `{arch}.num_loops` (nanbeige) runs its `block_count`
    physical blocks that many times and gives **every pass its own KV-cache
    layer**: its loader tiles the per-layer hparam arrays and sets
    `n_layer_all = block_count * num_loops` (`src/models/nanbeige.cpp`), and
    the cache is allocated over `n_layer()` == `n_layer_all`. Sizing on
    `block_count` alone understates the cache by exactly this factor.

    `inkling2_loop` instead repeats only its `[loop.start, loop.end)` core, but
    allocates a cache slot for each extra visit: `n_slot = n_layer +
    (count - 1) * (end - start)` (`src/models/inkling2-loop.cpp`). When that is
    an integer multiple of `n_layer`, `ModelKV`'s uniform `n_loops` factor
    reproduces the slot count exactly -- on Inkling-2-Mini the core is half the
    stack, so 24 physical slots become 48.

    This function only *reads* the keys: the expansion itself is `ModelKV`'s
    `n_loops` field, so it applies to the hand-curated `MODEL_KV` table and the
    KLD report too.

    Not every looped architecture expands here. `sensenova_loop` counts one block
    per *visit* in `block_count` already and aliases the later visits onto the
    first visit's tensors, so its cache is sized correctly with `n_loops == 1`;
    reading a loop count for it too would square the expansion. `_loop_schedule`
    is what knows about that one.
    """
    arch = md.get("general.architecture")
    if arch == "inkling2_loop":
        start = md.get(f"{arch}.loop.start")
        end = md.get(f"{arch}.loop.end")
        count = md.get(f"{arch}.loop.count")
        n_blocks = md.get(f"{arch}.block_count") or 0
        n_nextn = int(md.get(f"{arch}.nextn_predict_layers") or 0)
        n_main = n_blocks - n_nextn if 0 < n_nextn < n_blocks else n_blocks
        if (
            n_main
            and all(isinstance(v, (int, float)) for v in (start, end, count))
            and 0 <= start < end <= n_main
            and count >= 2
        ):
            n_slot = n_main + int(count - 1) * int(end - start)
            if n_slot % n_main == 0:
                return n_slot // n_main
        return 1
    n = md.get(f"{arch}.num_loops") if arch else None
    return int(n) if isinstance(n, (int, float)) and int(n) > 1 else 1


def _loop_schedule(md):
    """Execution plan of a looped transformer, or None.

    Returns ``(start, end, count, n_physical)``: layers ``[start, end)`` of the
    *plan* run ``count`` times, and `n_physical` is how many distinct blocks the
    file actually stores weights for.

    Two shapes, and they expand differently -- which is why this is not folded
    into `_n_loops`:

    * **Aliased visits** (`sensenova_loop`): the file stores the looped block
      once and `block_count` counts one block *per visit*, so the plan is already
      expanded and `n_layer_all = block_count`. `start` / `end` / `count` are the
      GGUF's own keys, the second and later visits own no tensors (the loader
      aliases them onto the first visit's), and
      ``n_physical = n_layer - (count - 1) * (end - start)``. The weights are
      shared but every visit gets its own KV / recurrent state, so the cache is
      sized on the expanded plan -- decided by `block_count`, never here.
    * **Repeated passes** (`nanbeige`): `num_loops` runs every one of the
      `block_count` physical blocks again (`_n_loops`, which feeds `ModelKV`'s
      `n_loops`); there is nothing to alias, so the plan is the whole stack and
      the two counts coincide.

    The counts exist for the *weight* summary: a looped layer is traversed more
    than once per token, while the resident set stays one copy of each block.
    """
    arch = md.get("general.architecture")
    if not arch:
        return None
    n_blocks = md.get(f"{arch}.block_count") or 0
    n_nextn = int(md.get(f"{arch}.nextn_predict_layers") or 0)
    n_layer = n_blocks - n_nextn if 0 < n_nextn < n_blocks else n_blocks
    if not n_layer:
        return None

    start = md.get(f"{arch}.loop.start")
    end = md.get(f"{arch}.loop.end")
    count = md.get(f"{arch}.loop.count")
    if start is not None and end is not None and count is not None:
        start, end, count = int(start), int(end), int(count)
        if not 0 <= start < end <= n_layer or count < 2:
            return None
        if arch == "inkling2_loop":
            # The extra slots alias the core's weights; unlike sensenova_loop they
            # need no room of their own in the file, so the aliased-visit bound
            # below does not apply (src/models/inkling2-loop.cpp).
            return start, end, count, n_layer
        # `llama_model_sensenova_loop::load_arch_hparams` refuses all of these; no
        # plan is better than a wrong one, and `block_count` still sizes the cache.
        extra = (count - 1) * (end - start)
        if extra > n_layer - end:
            return None
        return start, end, count, n_layer - extra

    n_loops = _n_loops(md)
    if n_loops > 1:
        return 0, n_layer, n_loops, n_layer
    return None


def _swa_flags(pattern, n_layer, dense_first=False):
    """Per-layer SWA bool list, mirroring `llama_hparams::set_swa_pattern`.

    * Array form (e.g. gemma4, lfm2, mimo2): one bool per layer, True => SWA.
    * Scalar period `n`: with ``dense_first=False`` layer il is SWA iff
      `il % n < n-1` (the full-attention layer sits at the END of each group of
      n); with ``dense_first=True`` iff `il % n != 0` (at the START). `n == 0`
      means every layer is SWA, `n == 1` that none is.

    ``dense_first`` is never carried by the GGUF -- it is baked into each
    architecture's loader -- so it comes from `_ARCH_SWA_PATTERN`.

    Returns a list[bool] of length n_layer, or None if there is no pattern.
    """
    if pattern is None:
        return None
    if isinstance(pattern, list):
        return [bool(x) for x in pattern[:n_layer]] if len(pattern) >= n_layer else None
    n = int(pattern)
    if n <= 0:
        return [True] * n_layer
    if dense_first:
        return [(il % n) != 0 for il in range(n_layer)]
    return [(il % n) < (n - 1) for il in range(n_layer)]


# Per-architecture sliding-window pattern, mirroring the
# `hparams.set_swa_pattern(period, dense_first)` call in each arch's loader in
# llama.cpp (`src/models/<arch>.cpp`). arch name -> (default period, dense_first);
# period 0 => every layer is SWA, period 1 => none is.
#
# This table is not redundant with the GGUF: `attention.sliding_window_pattern`
# is optional and, when present, only overrides the *period* -- the dense-first
# phase lives exclusively in the arch code, as does the period itself for the
# many GGUFs that omit the key. Without it a model that declares
# `attention.sliding_window` but no pattern (every Laguna and Gemma-3 GGUF, for
# two) is sized as if all its layers were full-attention, overstating the cache
# several-fold.
#
# Architectures that read the pattern as a per-layer bool array (gemma4, lfm2,
# mimo2, step35, nanbeige, dflash) need no entry -- `_swa_flags` takes the array
# straight from the GGUF. cohere2moe and mellum are deliberately absent: their
# loaders apply a period only when the key is present, and fall back to no SWA.
_ARCH_SWA_PATTERN = {
    "afmoe": (4, False),
    "cohere2": (4, False),
    "deepseek4": (0, False),
    # DeepSeek-V4.1-Flash: same loader shape as deepseek4 -- every layer keeps
    # its own 128-token window (`attention.sliding_window`) while the history
    # lives in the shared compressed caches of `_dsv41_compressed_groups`, so
    # the pattern is all-SWA here too.
    "deepseek41": (0, False),
    "exaone-moe": (4, False),
    "exaone4": (4, False),
    "gemma-embedding": (6, False),
    "gemma2": (2, False),
    "gemma3": (6, False),
    "gemma3n": (5, False),
    "gpt-oss": (2, False),
    "laguna": (4, True),
    "llama4": (4, False),
    "modern-bert": (3, True),
    "olmo2": (4, False),
    "phi3": (1, False),
    "plamo3": (8, False),
    "smallthinker": (4, True),
}

# Hybrid architectures that mark their linear-attention blocks with a *stride*
# instead of a per-layer array, mirroring the identical block in
# `src/models/{qwen3next,qwen35,qwen35moe,qwen4exp}.cpp`:
#
#     is_recr(il) = il < n_layer() && (il + 1) % full_attention_interval != 0
#
# i.e. the attention layer sits at the END of each group of `interval`, and the
# NextN/MTP blocks past `n_layer()` are dense-attention and never recurrent.
#
# This table is what tells the sizing which layers cache at all on this family:
# every *other* hybrid (nemotron-h, falcon-h1, jamba, granite-hybrid, lfm2,
# plamo2, kimi-linear) zeroes `head_count_kv` on its recurrent blocks, which the
# generic path in `_model_kv_from_metadata` already picks up, but a Qwen3.5/3.6
# GGUF carries a plain scalar `attention.head_count_kv` covering every block.
# Without this, three quarters of a Qwen3.6 stack is sized as full attention --
# for Qwen3.6-27B, 65 cache layers instead of 16, a ~4x overstatement. Qwen4's
# `qwen4exp` is the same shape: 48 blocks at interval 4 leave 12 that cache.
# `sensenova_loop` is the same trunk (`llama_model_sensenova_loop` derives from
# `llama_model_qwen35` and its `load_arch_hparams` defers to the parent's): it
# *requires* `attention.recurrent_layers`, but the stride is what the parent
# falls back to when the key is missing.
_ARCH_FULL_ATTN_INTERVAL = {
    "qwen35",
    "qwen35moe",
    "qwen3next",
    "qwen4exp",
    "sensenova_loop",
}
_DEFAULT_FULL_ATTN_INTERVAL = 4  # the fallback every one of those loaders hardcodes

# Architectures whose NextN/MTP blocks get NO layer in the main attention cache.
# `llama_kv_cache` loops over `n_layer_all`, not `n_layer()`, so an MTP block is
# cached by default like any other dense block; only these architectures pass a
# filter that drops it, giving it a separate context of its own instead,
# allocated only when a run enables speculative decoding:
#
#   * `mtp_on_hybrid_qwen35` (qwen35, qwen35moe) and the STEP35/HY_V3 branch;
#   * hy_v4_flash's `il < n_layer()` pair of filters in llama-model.cpp;
#   * the shared GLM_DSA / DEEPSEEK32 case, whose `filter_mla = il < n_layer()`
#     covers the trunk alone ("the nextn layer(s) are never attended by the trunk
#     graph"). GLM-5.2 is a live example: 79 blocks, 1 MTP block, 78 cached.
#
# Every other MTP-carrying arch (glm4-moe, bailingmoe2/3, exaone-moe, mimo2,
# cohere2moe, ...) keeps the block in the main cache, so its layer count really
# is `block_count`.
_ARCH_MTP_NO_CACHE = {
    "qwen35",
    "qwen35moe",
    "step35",
    "hy_v3",
    "hy_v4_flash",
    "glm-dsa",
    "deepseek32",
    # `qwen4exp`'s QSA MTP block is a full-attention layer, but the trunk's
    # `filter_attn` / `filter_idx` both require `il < n_layer()`; the MTP context
    # allocates that one block on its own only for speculative decoding
    # (llama-model.cpp). Qwen4-35B-A3B's 41 blocks (40 trunk + 1 MTP) therefore
    # cache 10 layers, not the 11 its GGUF's `attn_k` tensor count suggests.
    "qwen4exp",
    # `sensenova_loop`'s MTP head is a `qwen35`-style dense block: llama-model.cpp
    # puts the arch in `mtp_on_hybrid_qwen` (its MTP context is a plain attention
    # cache, built only for speculative decoding) and its hybrid filters are
    # `il < n_layer() && ...`, so the block is in neither the attention cache nor
    # the recurrent state. Its `is_recr` entry is required to be false.
    "sensenova_loop",
}


def _recurrent_flags(md, arch, n_layer):
    """Per-layer "this block is recurrent" bool list, or None if not a hybrid.

    A recurrent (conv / linear-attention / SSM) block keeps a fixed-size state
    instead of a KV cache, so it must be excluded from the token cache and
    charged the state buffer of `_recurrent_state_group` instead.

    `{arch}.attention.recurrent_layers` is the explicit array form and wins
    wherever present (it is what `llama-model-saver.cpp` writes back);
    `_ARCH_FULL_ATTN_INTERVAL` is the stride fallback. Architectures marking
    recurrence by zeroing `head_count_kv` return None here and are handled by the
    caller's generic `head_kv[il] == 0` test.
    """
    flags = _norm_per_layer(md.get(f"{arch}.attention.recurrent_layers"), n_layer)
    if flags is not None:
        return [bool(x) for x in flags]
    if arch not in _ARCH_FULL_ATTN_INTERVAL:
        return None
    interval = md.get(f"{arch}.full_attention_interval") or _DEFAULT_FULL_ATTN_INTERVAL
    interval = int(interval)
    if interval <= 0:
        return None
    return [((il + 1) % interval) != 0 for il in range(n_layer)]


def _shortconv_state_group(md, arch, head_kv, n_embd, key_length, layers):
    """Inkling2's per-layer shortconv history, as a `CompressedKV`.

    Unlike LFM2's shortconv, Inkling2 keeps this state *alongside* the attention
    KV cache: every layer convolves K and V plus the attention output and FFN
    output, so the state is `n_sconv_channels * (l_cache - 1)` f32 elements
    (llama-hparams.cpp). `n_sconv_channels` is the widest layer's
    `2*n_embd_k_gqa + 2*n_embd` (src/models/inkling2.cpp). It does not scale with
    the context, and `ModelKV.n_loops` expands the layer count for the looped
    variant just as it does the KV slots.
    """
    if arch not in ("inkling2", "inkling2_loop") or not layers:
        return None
    l_cache = int(md.get(f"{arch}.shortconv.l_cache") or 0)
    if l_cache < 2 or not key_length or not n_embd:
        return None
    widths = [
        2 * int(kv) * int(key_length) + 2 * int(n_embd) for kv in head_kv[:layers] if kv
    ]
    if not widths:
        return None
    return CompressedKV(
        "shortconv state",
        layers,
        1,
        max(widths) * (l_cache - 1),
        0,
        fixed_rows=1,
        elem_bpw=32.0,
    )


def _recurrent_state_group(md, arch, n_head, n_embd, layers):
    """The recurrent blocks' state buffer, as a context-independent CompressedKV.

    `llama_memory_recurrent` allocates, per recurrent layer and per sequence, two
    f32 tensors: a rolling/conv state of `n_embd_r()` and a recurrent state of
    `n_embd_s()` (llama-hparams.cpp). Neither scales with the context, which is
    exactly `CompressedKV`'s `ratio == 0` shape -- one fixed row, forced f32,
    per_seq -- so it rides along in `ModelKV` with the rest of the arithmetic
    instead of being bolted on as a separate additive line.

    Both widths mirror llama.cpp's branch order: RWKV, then LFM2's short conv,
    then Kimi's KDA, then the Mamba default. Returns None when the model carries
    none of those hparams (every ordinary transformer).
    """
    if not layers:
        return None

    def g(key):
        return md.get(f"{arch}.{key}") or 0

    wkv_head_size = g("wkv.head_size")
    l_cache = g("shortconv.l_cache")
    kda_head_dim = g("kda.head_dim")
    d_conv, d_inner = g("ssm.conv_kernel"), g("ssm.inner_size")
    d_state, n_group = g("ssm.state_size"), g("ssm.group_count")

    if wkv_head_size:
        n_embd_r = (g("token_shift_count") or 2) * n_embd
        n_embd_s = n_embd * wkv_head_size
    elif l_cache:
        n_embd_r, n_embd_s = n_embd * (l_cache - 1), 0
    elif kda_head_dim:
        kda_inner = (n_head or 0) * kda_head_dim
        n_embd_r = 3 * ((d_conv - 1) if d_conv else 3) * kda_inner
        n_embd_s = kda_head_dim * kda_head_dim * (n_head or 0)
    else:
        n_embd_r = (d_conv - 1) * (d_inner + 2 * n_group * d_state) if d_conv else 0
        n_embd_s = d_state * d_inner

    if not (n_embd_r or n_embd_s):
        return None
    # key/value split the two tensors, as for DSV4's compressor rings: one row of
    # `n_embd_r + n_embd_s` f32 per layer per sequence, whatever the KV quant.
    return CompressedKV(
        "recurrent state",
        layers,
        1,
        n_embd_r,
        n_embd_s,
        fixed_rows=1,
        elem_bpw=32.0,
    )


def _ple_conv_state_group(md, arch, n_embd, recr_layers):
    """The n-gram PLE module's own conv-history row, as a CompressedKV.

    An n-gram PLE layer (`{arch}.ple.layers`, qwen4exp) runs a depthwise
    convolution over the hyper-connection streams and needs its history kept
    across tokens. It cannot share the delta-net conv state next door -- Meta
    mirrors `cache_r_l` per head, which leaves a history packed behind the first
    one unaddressable -- so `llama_memory_recurrent` gives it a third tensor,
    `cache_ple_r_l`, of

        ple_conv_state() = (ple.conv_kernel - 1) * ple.ngram_size
                           * hyper_connection.count * n_embd

    f32 elements (llama-hparams.cpp), on the same `mem_size * (1 + n_rs_seq)` rows
    as `r`/`s`. Context-independent, hence `ratio = 0` / one fixed row per
    sequence, exactly like `_recurrent_state_group`.

    Only PLE layers that are also *recurrent* get one: the tensor is allocated
    inside `llama_memory_recurrent`'s loop, after `filter_recr` has already
    rejected the dense-attention layers. Returns None when the model has no PLE
    layer, or when its PLE layer is not recurrent.
    """

    def g(key):
        return md.get(f"{arch}.{key}") or 0

    conv_kernel, ngram = g("ple.conv_kernel"), g("ple.ngram_size")
    hc_mult = g("hyper_connection.count")
    if not (conv_kernel and ngram and hc_mult and n_embd):
        return None
    ple_layers = md.get(f"{arch}.ple.layers")
    if not isinstance(ple_layers, list):
        return None
    layers = len(set(ple_layers) & set(recr_layers))
    if not layers:
        return None
    return CompressedKV(
        "ple conv state",
        layers,
        1,
        (conv_kernel - 1) * ngram * hc_mult * n_embd,
        0,  # a single tensor, unlike the recurrent state's r/s pair
        fixed_rows=1,
        elem_bpw=32.0,
    )


# Architectures whose loader forces K-only cache storage without the GGUF saying
# so. DeepSeek-V4 fakes `is_mla()` on all four of its cache hparam copies
# (`dsv4_make_k_only` in llama-kv-cache-dsv4.cpp) purely to get `has_v = false`
# storage, so `attention.value_length` is never allocated -- exactly as for a real
# MLA model, but without `key_length_mla` / `value_length_mla` in the header.
# deepseek41 fuses K and V the same way: the compressor and the raw `attn_kv`
# row both emit ONE 512-wide latent per token (`head_count_kv` = 1 covers all
# 64 attention heads, see `sparse_attn` in DeepSeek's own reference
# implementation), so the declared `attention.value_length` (512) is dead
# weight here too.
_ARCH_K_ONLY_CACHE = {"deepseek4", "deepseek41"}

# Architectures that keep their lightning-indexer keys in the *main* KV cache, as
# an extra f32 stream of `n_embd_k_idx(il)` next to K/V (`hparams.indexer_kv =
# true`, allocated in llama-kv-cache.cpp). MiniMax-M3's MSA is the only one.
# The other architectures that ship `.indexer.` tensors -- deepseek32, glm-dsa,
# qwen4exp, deepseek4, hyv4 and hy_v4 -- put those keys in a side cache of
# their own instead, at the run's K quant and (for deepseek4) at one row per 4
# tokens;
# `_compressed_groups` models those, so charging them a full-context f32 stream as
# well would both double-count and overstate the rate.
_ARCH_INDEXER_KV = {"minimax-m3"}

# Architectures that put their indexer keys in a **full-context side cache** of
# one row per token, built by fooling a plain `llama_kv_cache` with a doctored
# copy of the hparams: `n_head_kv_arr` filled with 1 and `n_embd_head_k_full`
# replaced by `attention.indexer.key_length` (`llama_kv_cache_dsa`'s
# `hparams_lid` for deepseek32 / glm-dsa, `llama_memory_hybrid_idx`'s
# `hparams_idx` for qwen4exp). It takes the run's K/V quant and, being a separate
# cache, is passed no `--kv-tail-tokens` at all.
#
# Only the *K* width is doctored, so the V side follows `has_v = !is_mla()` on
# that same copy -- which is why the width is not the same on all three:
# deepseek32 and glm-dsa are MLA and get no V cache, while qwen4exp declares no
# MLA head dims and therefore really does allocate a V of `attention.value_length
# x 1` next to its indexer K, which the graph never reads. Both are transcribed as
# allocated, not as intended: it is allocation, not arithmetic. That K is not a
# bare `indexer.key_length` on the k-pool archs -- see
# `_INDEXER_KPOOL_ROW_SLOTS`.
# Both DeepSeek-V4 architectures are absent -- their index keys are stored in
# compressed rows, modelled by `_dsv4_compressed_groups` (V4: a LID cache of its
# own beside the CSA/HCA caches) and by `_dsv41_compressed_groups` (V4.1: the
# index keys share the latent's row, so there is no separate cache at all).
_ARCH_INDEXER_SIDE_CACHE = {
    "deepseek32",
    "glm-dsa",
    "qwen4exp",
    # Hy4-preview. Two spellings, two different allocations: the GGUFs of
    # AngelSlim/Hy4-preview-GGUF carry `general.architecture = hyv4` (their own
    # patched llama.cpp, which is the only build that loads them -- "Neither file
    # runs on stock llama.cpp"), while upstream's loader name is `hy_v4`.
    "hyv4",
    "hy_v4",
    # Hy4-Flash's k-pool indexer lives in `llama_memory_idx_iswa`. It shapes the
    # side cache the same way, but only on the sparse layers that own one and at
    # a width of `indexer_head_size * indexer_kpool_row` (see below).
    "hy_v4_flash",
}

# `llama_hparams::indexer_kpool_row` -- how many head-size slots one cached
# k-pool row holds. A k-pool indexer caches the raw per-token key *and* the side
# tensors of its pool in the same row, so `llama_memory_hybrid_idx` and
# `llama_memory_idx_iswa` both set `n_embd_head_k_full` to
# `indexer_head_size * indexer_kpool_row` whenever `indexer_kpool > 0` -- and, by
# also faking an MLA cache, allocate no V tensor beside it. `llama_hparams`
# defaults the row to 3 ("raw key | gate | pooled key", kept by glm5-next and
# hy_v4_flash) and `qwen4exp.cpp` narrows it to 2 ("raw key | pooled key"). An
# arch that never enables pooling -- every other indexer arch here, whose loaders
# do not read `indexer_kpool` at all -- stores the raw key alone.
_INDEXER_KPOOL_ROW_SLOTS = {"qwen4exp": 2, "hy_v4_flash": 3}
_INDEXER_KPOOL_ROW_DEFAULT = 3  # llama_hparams' own default, not 1

# Of the side-cache architectures, the ones whose `create_memory` builds a plain
# iSWA cache pair -- and no indexer cache at all -- when the checkpoint disables
# sparse attention (`attention.indexer.top_k == 0`): hy_v4's "DSA is absent on
# the all-full_attention checkpoints", and hy_v4_flash's. The others allocate
# their bespoke cache whatever top_k says, so a missing key must not zero them.
_ARCH_INDEXER_TOP_K_GATED = {"hy_v4", "hy_v4_flash"}

# Of those, the ones whose indexer key cache is filtered down to the layers that
# actually own an indexer -- `filter_lid = hparams.is_indexer_full(il)` in the
# `llama_kv_cache_dsa` call of llama-model.cpp. `hyv4` is deliberately absent:
# its patched `create_memory` branch passes `nullptr` for both filters, so its
# indexer cache is allocated on *every* cached layer even though only the
# `attention.indexer.is_full` ones (21 of 78 here) are ever written or read by the
# graph. Hy4-Flash filters on `!is_swa(il) && is_indexer_full(il)` (a layer is
# forbidden from being both), so only its 12 sparse layers get a row.
_ARCH_INDEXER_FULL_ONLY = {"glm-dsa", "hy_v4", "hy_v4_flash"}

# The GGUF key carrying that per-layer flag. Upstream reads
# `%s.attention.indexer.types`; the Hy4-preview converter writes
# `%s.attention.indexer.is_full`.
_INDEXER_FULL_KEYS = ("attention.indexer.is_full", "attention.indexer.types")

_INDEXER_FULL_TRUE = {"full", "1", "true", "yes"}

# Architectures whose bespoke cache never receives the KVarN params, so
# `-ctk kvarnN` silently stores the plain fallback type instead
# (`kv_cache_common.KVARN_FALLBACK`). llama-model.cpp branches to these caches
# before the `params.kvarn.type != DISABLED` test that everything else goes
# through: `llama_kv_cache_dsa` (deepseek32 / glm-dsa / hyv4 / hy_v4) has no KVarN
# parameter at all and builds both its children as plain `llama_kv_cache`,
# `llama_kv_cache_dsv4` passes `llama_kvarn_default_params()` (DISABLED) to its raw
# cache and nothing to its compressed ones, and `llama_memory_idx_iswa` (the two
# Hy4-Flash branches) takes only `type_k` / `type_v`. `deepseek41` shares that
# same `LLM_ARCH_DEEPSEEK4` case in `create_memory` (its loader is
# `src/models/deepseek41.cpp`), and -- unlike dsa -- its 512/128 head dims would
# pass the KVarN head-dim test, so without this entry the kvarn rows below would
# be sized as if they were real. `hy_v4_flash` is masked twice over: its 576-dim
# latent fails the head-dim test as well, and the arch does not exist in the
# KVarN fork at all (`-ctk kvarnN` and this model cannot be combined today).
# `ernie5_5` shares the DeepSeek-V4 cache class (see `_DSV4_HYBRID_FULL`), so it
# is absent from the KVarN fork for the same reason as `deepseek4`, and its 704-dim
# base row would fail the head-dim test even if it did not.
_ARCH_NO_KVARN = {
    "deepseek32",
    "deepseek4",
    "deepseek41",
    "ernie5_5",
    "glm-dsa",
    "hyv4",
    "hy_v4",
    "hy_v4_flash",
}

# Architectures that can only ever run an exact (f16 / bf16) KV cache: their graph
# asserts an unquantized K and aborts rather than falling back --
# `GGML_ASSERT(!ggml_is_quantized(k->type))` in
# `llama_model_ernie5_5::graph::build_mla_out`. It is hit while the `llama_context`
# ctor calls `sched_reserve()` to build its worst-case graph, i.e. before the first
# token, so a `-ctk qN_0 -ctv qN_0` run aborts at startup. A lone `-ctk qN_0` never
# gets that far: `-ctv` keeps its own f16 default and `llama_init_from_model`
# refuses the mismatch first ("does not support different K and V cache types").
# Sizing a quantized cache is sizing a run that cannot exist, and only the exact
# type is reported (`KV_EXACT_QUANTS`).
_ARCH_EXACT_KV = {"ernie5_5"}

# DeepSeek-V4 hybrids that keep their `compress_ratios == 0` blocks in a
# *full-context* cache. ERNIE 5.5 (`src/models/ernie5-5.cpp`, PR #31925) builds a
# `llama_kv_cache_dsv4` whose raw half is an iSWA pair: the base half holds the
# ratio-0 MLA layers at full context, the SWA half the ratio-128 HCA layers at a
# 128-token window, and `is_swa_impl[il]` comes straight from the ratio. Its
# loader accepts no ratio but 0 and 128.
#
# Two consequences ModelKV cannot express with one key/value dim pair, so the
# hybrid gets both halves sized separately:
#
#   * the base row is NOT `attention.key_length`. That key here is only the MQA
#     projection's output (`kv_lora_rank + n_rot` = 576); the loader overwrites
#     `n_embd_head_k_full` with `kv_lora_rank + n_rot + indexer.key_length` (704)
#     because the DSA indexer key is appended to the same row and read back as a
#     tail view. V is a view of the row's latent prefix, so `value_length` stays 0.
#   * the HCA layers cache 512-dim rows (`n_embd_head_k_swa`), not 704. Pricing
#     them at the base width -- what one shared `key_dim` forces -- is wrong twice
#     over, so they are reported entirely as compressed groups instead of as
#     ModelKV's sliding-window group.
_DSV4_HYBRID_FULL = {"ernie5_5"}

# llama.cpp's default `-ub`, which the raw cache adds to its window when it sizes
# the SWA half: `GGML_PAD(min(n_ctx, n_swa + n_ubatch), 256)` rows per sequence.
_DSV4_RAW_WINDOW_UBATCH = 512

# DeepSeek-V4 compressed caches, mirroring llama-kv-cache-dsv4.cpp: the only two
# `attention.compress_ratios` values the loader accepts (0 = no compressed cache
# on that layer), the 256-cell padding every compressed cache gets, and each
# cache's compressor ring state (`state_size` rows of two f32 tensors, kv+score,
# of `n_embd_state` each, per layer). CSA layers additionally drive the
# lightning-indexer (LID) cache, which shares their ratio at the indexer head dim.
_DSV4_CSA_RATIO = 4
_DSV4_HCA_RATIO = 128
_DSV4_COMP_PAD = 256
_DSV4_STATE_BPW = 32.0  # compressor state is f32 regardless of the cache quant


# KV-cache configurations reported on: (symmetric K/V cache quant, beellama
# --kv-tail-tokens). Bits-per-element come from kv_cache_common.BPW, which folds
# in each format's block/tile overhead (so kvarn4 is 4.375 bpw, not a flat 4)
# and is shared with the KLD sweep tooling. The tails pair each quant with the
# exact-tail size that makes it usable in practice: the lossier the body, the
# longer the f16 tail needed to hold recent tokens exactly. The plain ggml
# quants carry no tail: they are the tail-less reference each kvarn body is
# measured against.
#
# Read through `_kv_quants`, never directly: a model whose head dims KVarN cannot
# quantize gets the plain fallback types instead.
KV_QUANTS = (
    ("f16", 0),
    ("q8_0", 0),
    ("q5_0", 0),
    ("kvarn5", 128),
    ("kvarn4", 1024),
    ("kvarn3", 2048),
)

# What `_ARCH_EXACT_KV` architectures are reported at: the row a run can actually
# start with (see `_kv_quants`).
KV_EXACT_QUANTS = (("f16", 0),)

# One sequence: the estimate is for a single llama-cli / llama-server slot. The
# f16 exact-tail overlay ModelKV adds is per-sequence, so raise this to size a
# multi-slot deployment.
KV_N_PARALLEL = 1


def _kv_quants(spec, arch=None):
    """The (quant, tail) pairs to report on for `spec`.

    `KV_QUANTS` verbatim for a model KVarN can quantize. Otherwise -- head dims
    outside `kv_cache_common.KVARN_HEAD_DIMS`, e.g. every 64-dim-head LFM2 --
    each `kvarnN` is *replaced* by the plain `qN_0` type the CLI pairs it with.
    Not merely relabelled as `_effective_quant` does: there the run starts and
    silently stores the fallback, whereas here llama-server refuses to start at
    all (`fail_if_unsupported`), so a kvarn row would size a run that cannot
    exist. The tails are unaffected -- `--kv-tail-tokens` is independent of KVarN.

    `KV_EXACT_QUANTS` alone for `_ARCH_EXACT_KV`: such a model asserts an
    unquantized K in its graph, so every quantized row would size a run that
    aborts while the context is created (`sched_reserve`), before the first token.

    Deduplicated, because a fallback `kvarn5 -> q5_0` then sizes the same
    allocation as the plain `q5_0` row: two rows for one allocation read as two
    measurements.
    """
    if arch in _ARCH_EXACT_KV:
        return KV_EXACT_QUANTS
    if spec.support_kvarn:
        return KV_QUANTS
    fallback = ((KVARN_FALLBACK.get(q, q), t) for q, t in KV_QUANTS)
    return tuple(dict.fromkeys(fallback))


def _kv_label(quant, tail):
    """Display label for a (quant, tail) pair: ``q8_0``, ``kvarn4 t1024``."""
    return f"{quant} t{tail}" if tail else quant


def _kv_display_label(quant, tail, arch):
    """Headline label for a (quant, tail) pair, naming the type actually stored
    when it differs from the one asked for: ``kvarn5 -> q5_0 t128``."""
    effective = _effective_quant(quant, arch)
    name = quant if effective == quant else f"{quant} -> {effective}"
    return f"{name} t{tail}" if tail else name


def _effective_quant(quant, arch):
    """The quant `arch` actually stores when the run asks for `quant`.

    Identity everywhere except the `_ARCH_NO_KVARN` architectures, whose caches
    never see the KVarN params: there `-ctk kvarnN` falls through to the plain
    `qN_0` type the CLI pairs it with, which is a slightly *wider* body.
    """
    if arch in _ARCH_NO_KVARN:
        return KVARN_FALLBACK.get(quant, quant)
    return quant


def _kv_label_width(quants):
    """Width of the widest label in `quants`, so the byte columns line up."""
    return max(len(_kv_label(q, t)) for q, t in quants)


def _group_kv_heads(head_kv, layers):
    """KV heads per layer for a group of layer indices.

    Returns the shared count when the group is uniform (the usual case) and the
    group average otherwise -- exact either way, because only ``layers *
    kv_heads`` enters ModelKV's arithmetic.
    """
    if not layers:
        return 0
    counts = {head_kv[il] for il in layers}
    if len(counts) == 1:
        return counts.pop()
    return sum(head_kv[il] for il in layers) / len(layers)


# GLM-5.2's per-layer indexer flags, `glm-dsa.cpp`'s own
# `GLM_5_2_DEFAULT_INDEXER_TYPES`: layers 0, 1 and every fourth after own an
# indexer, 21 of the 78 trunk blocks. The loader substitutes this table when the
# GGUF carries no `attention.indexer.types`, which GLM-5.2's does not, and fills
# every layer before that when `context_length` is below 1M (GLM-5 / 5.1, whose
# indexers are all full).
_GLM_5_2_DEFAULT_INDEXER_TYPES = (1, 1) + (1, 0, 0, 0) * 19
_GLM_FULL_INDEXER_CTX = 1048576


def _indexer_kpool(md, arch, n_layer):
    """The k-pool size `llama_hparams::indexer_kpool` ends up with, 0 if none.

    Most k-pool loaders read `attention.indexer.kpool` from the GGUF. `qwen4exp`
    derives it instead: QSA pools the indexer keys of blocks of `compress_ratio`
    cells, so `qwen4exp.cpp` sets `indexer_kpool` to its one shared
    `attention.compress_ratios` value -- and refuses a checkpoint whose QSA
    layers disagree -- leaving 0 when no layer is compressed at all.
    """
    if arch == "qwen4exp":
        ratios = _norm_per_layer(md.get(f"{arch}.attention.compress_ratios"), n_layer)
        ratios = {r for r in (ratios or ()) if r}
        return max(ratios) if ratios else 0
    return int(md.get(f"{arch}.attention.indexer.kpool") or 0)


def _indexer_full_flags(md, arch, n_layer):
    """Per-layer "this block owns an indexer" bool list, or None if absent.

    Two spellings in the wild: the Hy4-preview converter writes
    `attention.indexer.is_full` (0/1 ints), upstream's loader reads
    `attention.indexer.types`. A GGUF may carry neither -- GLM-5.2 does not --
    and then the architecture's own default table applies, exactly as in
    `glm-dsa.cpp`; without it the indexer cache is sized on every cached layer
    instead of the 21 that own one.
    """
    for key in _INDEXER_FULL_KEYS:
        vals = _norm_per_layer(md.get(f"{arch}.{key}"), n_layer)
        if vals:
            return [
                v in _INDEXER_FULL_TRUE if isinstance(v, str) else bool(v) for v in vals
            ]
    if arch != "glm-dsa":
        return None
    if (md.get(f"{arch}.context_length") or 0) < _GLM_FULL_INDEXER_CTX:
        return [True] * n_layer
    pattern = _GLM_5_2_DEFAULT_INDEXER_TYPES
    return [bool(pattern[il]) if il < len(pattern) else False for il in range(n_layer)]


class _Dsv4Hybrid(NamedTuple):
    """Layout of a `compress_ratios`-driven DeepSeek-V4 hybrid (`_DSV4_HYBRID_FULL`).

    ``full_dim`` is the row of the raw cache's base half, which holds every
    ``ratios == 0`` block at full context; ``swa_dim`` is the row of the
    ``ratios != 0`` blocks, at both their window and their compressed cache;
    ``window`` is that window in tokens. Widths in elements, K-only.
    """

    ratios: list
    full_dim: int
    swa_dim: int
    window: int


def _dsv4_hybrid_layout(md, arch, n_layer, key_length):
    """The `_Dsv4Hybrid` the arch's loader ends up with, or None when the GGUF
    does not describe one -- the caller then falls back to the ordinary
    sliding-window path, which warns.

    Ratios the loader refuses are reported and carried anyway: the figures below
    then describe a build that will not start, and saying so beats sizing nothing.
    """
    ratios = _norm_per_layer(md.get(f"{arch}.attention.compress_ratios"), n_layer)
    if not ratios:
        sys.stderr.write(
            f"WARNING: '{arch}' carries no per-layer attention.compress_ratios, so "
            "which layers hold a full-context cache and which a compressed one is "
            "unknown -- the KV-cache figures below size every layer at the full "
            "context.\n"
        )
        return None
    bad = sorted({r for r in ratios if r and r != _DSV4_HCA_RATIO})
    if bad:
        sys.stderr.write(
            f"WARNING: '{arch}' declares compression ratios {bad}; its loader "
            f"supports 0 and {_DSV4_HCA_RATIO} only, so the KV-cache figures below "
            "describe a build that refuses to load.\n"
        )
    # `n_embd_head_k_full` is overwritten by the loader, not read from the GGUF:
    # `kv_lora_rank + n_rot + indexer_head_size`. `attention.key_length` already
    # is `kv_lora_rank + n_rot` on this layout (the MQA projection's width), so it
    # stands in when the GGUF names the rank without the rope dims, or neither.
    n_rot = int(md.get(f"{arch}.rope.dimension_count") or 0)
    kv_lora = md.get(f"{arch}.attention.kv_lora_rank")
    full_dim = int(kv_lora) + n_rot if kv_lora else key_length
    indexer_dim = md.get(f"{arch}.attention.indexer.key_length")
    if indexer_dim:
        # the DSA indexer key is appended to the same row and read back as a tail
        # view, so it is part of the allocation
        full_dim += int(indexer_dim)
    return _Dsv4Hybrid(
        ratios=ratios,
        full_dim=full_dim,
        # `n_embd_head_k(il)` answers with `n_embd_head_k_swa` on those layers
        swa_dim=int(md.get(f"{arch}.attention.key_length_swa") or key_length),
        window=int(md.get(f"{arch}.attention.sliding_window") or 0),
    )


def _dsv4_hybrid_groups(md, arch, head_kv, hybrid):
    """What the hybrid's ratio-128 layers cache, as `CompressedKV` groups.

    Three allocations, and deliberately none of them ModelKV's sliding-window
    group -- that group carries one head dim for the whole model and would price
    these layers at the ratio-0 layers' wider row:

      * `hca` -- `GGML_PAD(ceil(n_ctx / 128), 256)` compressed rows per sequence;
      * `hca raw` -- the window half of the iSWA pair, `GGML_PAD(n_swa + n_ubatch,
        256)` rows, so context-independent at every context worth sizing (below
        that row count the raw cache really does shrink; not modelled);
      * `hca state` -- the compressor ring, `ratio` rows of two f32 tensors of
        `n_embd_state` per layer, and `n_embd_state` is `n_embd_head_k()` -- block
        0's width, which on this layout is the HCA width.

    There is no CSA cache and no separate lightning-indexer cache here: the index
    key rides in the ratio-0 layers' row, already inside `hybrid.full_dim`.
    """
    hca = [il for il, r in enumerate(hybrid.ratios) if r]
    if not hca:
        return ()
    return (
        CompressedKV(
            "hca",
            len(hca),
            _group_kv_heads(head_kv, hca),
            hybrid.swa_dim,
            0,  # K-only: dsv4_make_k_only()
            ratio=_DSV4_HCA_RATIO,
            pad=_DSV4_COMP_PAD,
        ),
        CompressedKV(
            "hca raw",
            len(hca),
            _group_kv_heads(head_kv, hca),
            hybrid.swa_dim,
            0,
            fixed_rows=hybrid.window + _DSV4_RAW_WINDOW_UBATCH,
            pad=_DSV4_COMP_PAD,
        ),
        CompressedKV(
            "hca state",
            len(hca),
            1,
            hybrid.swa_dim,
            hybrid.swa_dim,  # two f32 tensors per layer: kv + score
            fixed_rows=_DSV4_HCA_RATIO,
            elem_bpw=_DSV4_STATE_BPW,
        ),
    )


def _compressed_groups(
    md,
    arch,
    head_kv,
    key_length,
    value_length,
    cached,
    n_layer,
    n_main,
    tensors,
    hybrid=None,
):
    """Cache groups an architecture allocates *besides* its token KV cache.

    ``n_layer`` is `block_count` (all blocks, MTP included); ``n_main`` is
    `n_layer()` (the trunk blocks). Per-layer arrays such as the indexer's
    ``attention.indexer.types`` are sized against `n_layer()` by the loader, so
    that is the length they must be read with here too.

    Empty for all but the sparse-attention architectures, which cache their
    lightning-indexer keys in a side cache of their own instead of in the main one
    (`_ARCH_INDEXER_KV`):

      * `_ARCH_INDEXER_SIDE_CACHE` (`deepseek32`, `glm-dsa`, `qwen4exp`, `hyv4`,
        `hy_v4`, `hy_v4_flash`) -- one extra full-context cache of one row per
        token, `head_count_kv` forced to 1 and the key head dim replaced by
        `attention.indexer.key_length`, at the run's K/V quant and with no exact
        tail. K-only on the MLA architectures; on `qwen4exp` a V of
        `value_length` rides along, see `_ARCH_INDEXER_SIDE_CACHE`. The layer
        count is every cached layer except on `_ARCH_INDEXER_FULL_ONLY`, where
        only the indexer-owning ones are cached. A k-pool row is
        `_INDEXER_KPOOL_ROW_SLOTS` head-size slots wide, not one.
        `_ARCH_INDEXER_TOP_K_GATED` allocates none of it on a checkpoint that
        disables the indexer outright.
      * `deepseek4` -- three *compressed* caches plus compressor state, see
        `_dsv4_compressed_groups`, and the raw token cache holds only a
        128-token window.
      * `deepseek41` -- shared compressed caches keyed by source layer, each one
        row holding `[kv | index K]`, see `_dsv41_compressed_groups`; the raw
        token cache is likewise a 128-token window, and the separate
        lightning-indexer cache allocates nothing on this arch.
      * `_DSV4_HYBRID_FULL` (`ernie5_5`) -- the compressed half only, see
        `_dsv4_hybrid_groups`; its ratio-0 layers are ModelKV's full-attention
        group, at the row width `hybrid.full_dim` supplies.
    """
    if arch in _DSV4_HYBRID_FULL:
        # `hybrid` is None when the GGUF carries no ratios to read; the layout is
        # then unknown and `_model_kv_from_metadata` has already warned, so size
        # nothing here rather than guess which layers are compressed.
        return _dsv4_hybrid_groups(md, arch, head_kv, hybrid) if hybrid else ()
    if arch == "deepseek4":
        return _dsv4_compressed_groups(md, arch, head_kv, key_length, n_layer)
    if arch == "deepseek41":
        return _dsv41_compressed_groups(md, arch, tensors, head_kv, key_length, n_layer)
    if arch not in _ARCH_INDEXER_SIDE_CACHE:
        return ()

    # `create_memory` builds the side cache only where the checkpoint keeps an
    # indexer at all: `indexer_top_k == 0` means no sparse attention, and the two
    # gated architectures then get a plain iSWA pair with nothing beside it. The
    # key is optional in their loaders and defaults to 0, so its absence means 0.
    if arch in _ARCH_INDEXER_TOP_K_GATED and not md.get(
        f"{arch}.attention.indexer.top_k"
    ):
        return ()

    indexer_dim = md.get(f"{arch}.attention.indexer.key_length")
    if not indexer_dim:
        sys.stderr.write(
            f"WARNING: '{arch}' carries no attention.indexer.key_length; its "
            "lightning-indexer key cache is not counted below.\n"
        )
        return ()
    # `_ARCH_INDEXER_FULL_ONLY` filters the indexer cache down to the layers
    # that own one; the rest allocate it on every cached layer whether or not
    # the graph ever touches it (hyv4, whose patched build passes no filter).
    n_idx = len(cached)
    if arch in _ARCH_INDEXER_FULL_ONLY:
        full = _indexer_full_flags(md, arch, n_main)
        if full:
            # `full` covers `n_layer()`, so an architecture that keeps its MTP
            # block in the main cache can index one past its end; the loader's
            # flag array is zeroed there, i.e. that block owns no indexer.
            n_idx = sum(1 for il in cached if il < len(full) and full[il])

    # A k-pool row holds the raw key plus the side tensors of the pool, folded by
    # `indexer_kpool_row` (see `_INDEXER_KPOOL_ROW_SLOTS`); every other side cache
    # here holds one head-size slot.
    row_slots = (
        _INDEXER_KPOOL_ROW_SLOTS.get(arch, _INDEXER_KPOOL_ROW_DEFAULT)
        if _indexer_kpool(md, arch, n_layer)
        else 1
    )
    return (
        CompressedKV(
            # Named after llama.cpp's own tensor tag for the cache, so a reader
            # can grep the right file: `cache_idx_k_l*` out of
            # llama_memory_hybrid_idx, `cache_k_l*` of kv_lid out of
            # llama_kv_cache_dsa (whose upstream name for it is the "lightning
            # indexer", LID), and `cache_idx_k_l*` of llama_memory_idx_iswa.
            "idx (k-pool)"
            if arch == "hy_v4_flash"
            else "idx (indexer)"
            if arch == "qwen4exp"
            else "lid (indexer)",
            n_idx,
            1,  # the doctored hparams fill n_head_kv_arr with 1
            indexer_dim * row_slots,
            # `has_v = !is_mla()` on the doctored hparams: zero for the MLA
            # architectures, `attention.value_length x 1` for qwen4exp.
            value_length,
            ratio=1,
            per_seq=False,  # follows the main cache's kv_unified
        ),
    )


def _dsv4_compressed_groups(md, arch, head_kv, key_length, n_layer):
    """DeepSeek-V4's compressed cache groups, as a tuple of CompressedKV.

    DSV4's raw token cache is a 128-token sliding window -- by itself a rounding
    error. The history lives in three compressed caches that
    `llama_kv_cache_dsv4` allocates next to it, each a plain `llama_kv_cache` of
    `GGML_PAD(ceil(n_ctx / ratio), 256)` K-only cells per sequence:

      * CSA -- the `attention.compress_ratios == 4` layers, at the ordinary
        `n_embd_k_gqa` width (`attention.key_length` x `head_count_kv`);
      * HCA -- the `compress_ratios == 128` layers, same width;
      * LID -- the lightning indexer, on the *CSA* layers at the CSA ratio, but
        with `head_count_kv` forced to 1 and the head dim replaced by
        `attention.indexer.key_length`.

    Each also owns a fixed-size f32 compressor ring state, two tensors (kv and
    score) of `n_embd_state` per layer over `state_size` rows: CSA and LID use
    `2 x ratio` rows of `2 x head_dim`, HCA `ratio` rows of `head_dim`.

    Returns () when the metadata does not describe the compressed layout, after
    warning -- the caller then reports the raw sliding-window cache alone, which
    is a large *under*estimate.
    """
    ratios = _norm_per_layer(md.get(f"{arch}.attention.compress_ratios"), n_layer)
    indexer_dim = md.get(f"{arch}.attention.indexer.key_length")
    if ratios is None:
        sys.stderr.write(
            f"WARNING: '{arch}' carries no per-layer attention.compress_ratios; "
            "its compressed KV caches -- which hold the entire context -- cannot "
            "be sized. The KV-cache figures below cover only the "
            "sliding-window cache and are a drastic UNDERESTIMATE.\n"
        )
        return ()
    unknown = sorted({r for r in ratios} - {0, _DSV4_CSA_RATIO, _DSV4_HCA_RATIO})
    if unknown:
        # llama.cpp itself refuses to load these ("only supports compression
        # ratios 0, 4, and 128"), so they are sized but not trusted.
        sys.stderr.write(
            f"WARNING: '{arch}' declares compression ratios {unknown}, which "
            "llama.cpp does not support; sizing them as ordinary compressed "
            "caches.\n"
        )

    groups = []
    csa_layers = [il for il in range(n_layer) if ratios[il] == _DSV4_CSA_RATIO]
    other = sorted({r for r in ratios if r and r != _DSV4_CSA_RATIO})
    for ratio in [_DSV4_CSA_RATIO] + other:
        layers = [il for il in range(n_layer) if ratios[il] == ratio]
        if not layers:
            continue
        name = {_DSV4_CSA_RATIO: "csa", _DSV4_HCA_RATIO: "hca"}.get(
            ratio, f"comp/{ratio}"
        )
        groups.append(
            CompressedKV(
                name,
                len(layers),
                _group_kv_heads(head_kv, layers),
                key_length,
                0,  # K-only: dsv4_make_k_only()
                ratio=ratio,
                pad=_DSV4_COMP_PAD,
            )
        )
        # Compressor state: `2 x ratio` rows of `2 x head_dim` for CSA (and LID
        # below), `ratio` rows of `head_dim` for HCA.
        wide = ratio == _DSV4_CSA_RATIO
        state_dim = 2 * key_length if wide else key_length
        groups.append(
            CompressedKV(
                f"{name} state",
                len(layers),
                1,
                state_dim,
                state_dim,  # two f32 tensors per layer: kv + score
                fixed_rows=2 * ratio if wide else ratio,
                elem_bpw=_DSV4_STATE_BPW,
            )
        )

    if csa_layers and indexer_dim:
        groups.append(
            CompressedKV(
                "lid (indexer)",
                len(csa_layers),
                1,  # hparams_lid.n_head_kv_arr is filled with 1
                indexer_dim,
                0,
                ratio=_DSV4_CSA_RATIO,
                pad=_DSV4_COMP_PAD,
            )
        )
        groups.append(
            CompressedKV(
                "lid state",
                len(csa_layers),
                1,
                2 * indexer_dim,
                2 * indexer_dim,
                fixed_rows=2 * _DSV4_CSA_RATIO,
                elem_bpw=_DSV4_STATE_BPW,
            )
        )
    elif csa_layers:
        sys.stderr.write(
            f"WARNING: '{arch}' has compressed layers but no "
            "attention.indexer.key_length; its lightning-indexer cache is not "
            "counted below.\n"
        )
    return tuple(groups)


def _dsv41_compressed_groups(md, arch, tensors, head_kv, key_length, n_layer):
    """DeepSeek-V4.1-Flash's shared compressed caches, as a tuple of CompressedKV.

    CSA2 ("compressed sparse attention 2", the tech report's name) inverts
    DeepSeek-V4's layout: instead of every compressed layer keeping its own
    cache, exactly the layers named in `attention.kv_source_layers` (the 4
    blocks that carry an `attn_compressor_kv` tensor -- layers 2, 8, 14 at ratio
    2 and layer 20 at ratio 1 on DeepSeek-V4.1-Flash-1017; DeepSeek's config
    calls them `kv_source_layers`) pool their attention into latents that
    *every* ratio-carrying layer then attends -- "layers sharing a ratio also
    share one compressed KV, produced by their source layer"
    (`inference/model.py`). A non-source layer with `compress_ratios[il] = 2`
    allocates nothing; it reads its source's cache.

    The lightning-indexer keys are not a second cache: the V4.1 branch of
    `llama_kv_cache_dsv4` fills the compressed caches' `n_head_kv_arr` with 1 and
    replaces their head dim with `n_embd_head_k + indexer_head_size` (512 + 128
    = 640), so **one row holds `[kv | index K]`**, K-only like everything else
    here (`dsv4_make_k_only`). The separate lightning-indexer cache `kv_lid` and
    its `lid` ring are filtered out for V4.1 (`filter_lid` is V4-only), which
    matches the tensor table: `indexer.attn_k`/`indexer.k_norm` exist only on the
    KV-source layers, and the bare `indexer.proj`/`attn_q_b` layers -- including
    the extra `attention.indexer.source_layers` (24, 28, 32, 36) -- reuse those
    rows and allocate nothing of their own.

    So the compressed history is one 640-wide cache per source layer, at that
    layer's own ratio and tail-less, padded like every other DSV4 compressed
    cache (`GGML_PAD(ceil(n_ctx / ratio), 256)`):

        3 x pad(ceil(n_ctx/2), 256) + pad(n_ctx, 256) rows of 640

    which reproduces DeepSeek's published 890 bytes/token global KV at fp4
    (E2M1 payload + one E4M3 scale per 16 channels across the 512-wide latents =
    288 B, one E8M0 per 32 across the 128-wide index keys = 68 B) exactly:
    3 x (356/2) + 356 = 890.

    Each ratio additionally owns a context-independent compressor ring --
    `kv_state` + `score_state`, `ratio` rows of `key_length` f32 per layer per
    sequence: the V4.1 branch sets both `csa_state_size` and HCA's `state_size`
    to the ratio, so the ratio-1 source gets a 1-row ring rather than none.

    Returns () with a warning when neither the metadata nor the tensors name a
    source (a GGUF converted from metadata only) -- the caller then reports the
    raw sliding-window cache alone, a drastic underestimate.
    """
    ratios = _norm_per_layer(md.get(f"{arch}.attention.compress_ratios"), n_layer)
    if ratios is None:
        sys.stderr.write(
            f"WARNING: '{arch}' carries no per-layer attention.compress_ratios; "
            "its compressed KV caches -- which hold the entire context -- cannot "
            "be sized. The KV-cache figures below cover only the "
            "sliding-window cache and are a drastic UNDERESTIMATE.\n"
        )
        return ()

    # Which layers own a cache: `attention.kv_source_layers`, the array
    # llama.cpp's own loader reads into `hparams.dsv41_kv_src` -- a list of layer
    # ids, not a per-layer array, so deliberately not `_norm_per_layer`. A GGUF
    # that leaves it out is located from the tensor table instead, which marks
    # the same layers with `attn_compressor_kv`.
    kv_src = md.get(f"{arch}.attention.kv_source_layers")
    if isinstance(kv_src, list) and kv_src:
        owners = [int(il) for il in kv_src]
    else:
        owners = []
        for name, _, _ in tensors:
            m = _BLK.match(name)
            if m and m.group(2) == "attn_compressor_kv.weight":
                owners.append(int(m.group(1)))
    # Only backbone blocks count; a draft block carries ratio 0 anyway.
    sources = {}
    for il in sorted(set(owners)):
        if il >= n_layer or il >= len(ratios) or not ratios[il]:
            continue
        sources.setdefault(ratios[il], []).append(il)
    if not sources:
        sys.stderr.write(
            f"WARNING: '{arch}' names no compressed-KV source layer, in "
            "attention.kv_source_layers or in its tensor table, so its shared "
            "compressed caches cannot be located. The KV-cache figures below "
            "cover only the sliding-window cache and are a drastic "
            "UNDERESTIMATE.\n"
        )
        return ()

    indexer_dim = md.get(f"{arch}.attention.indexer.key_length")
    if not indexer_dim:
        sys.stderr.write(
            f"WARNING: '{arch}' carries no attention.indexer.key_length; the "
            "index keys share each compressed row with the latents, so the "
            "caches below are sized at the latent width alone.\n"
        )
    # The fused row: `n_embd_head_k + indexer_head_size`, one kv head per layer.
    row_width = key_length + (indexer_dim or 0)

    groups = []
    for ratio in sorted(sources):
        layers = sources[ratio]
        groups.append(
            CompressedKV(
                f"comp kv r{ratio}",
                len(layers),
                _group_kv_heads(head_kv, layers),
                row_width,
                # K-only: one fused [kv | index K] row, see _ARCH_K_ONLY_CACHE
                0,
                ratio=ratio,
                pad=_DSV4_COMP_PAD,
            )
        )
        groups.append(
            CompressedKV(
                f"comp state r{ratio}",
                len(layers),
                1,
                key_length,
                key_length,  # two f32 tensors per layer: kv + score
                fixed_rows=ratio,
                elem_bpw=_DSV4_STATE_BPW,
            )
        )
    return tuple(groups)


def _model_kv_from_metadata(md, tensors=None):
    """KV-cache geometry derived from GGUF hparams, as a ModelKV.

    Handles fused QKV (no separate attn_k/attn_v tensors), per-layer GQA
    (`head_count_kv` as an array), distinct key/value head dims, and
    sliding-window attention. Layers whose `head_count_kv` is 0 -- the conv /
    recurrent blocks of a hybrid model -- hold no KV cache and are counted in
    neither group, per the ModelKV contract. Layer counts stay *physical*: a
    looped / recursive architecture is expanded by ModelKV via `n_loops` (see
    `_n_loops`), never here. `tensors` feeds the source-layer detection of
    `_dsv41_compressed_groups`.

    MLA models are handled here too: `attention.key_length` is already the
    cached latent width (kv_lora_rank + rope), and llama.cpp allocates no V
    cache for them at all, so the V side is zeroed. See the `is_mla` block
    below.

    Returns (spec, info) or None if the metadata is insufficient.
    """
    arch = md.get("general.architecture")
    if not arch:
        return None

    def g(key):
        return md.get(f"{arch}.{key}")

    n_layer = g("block_count")
    if not n_layer:
        return None
    # The last `nextn_predict_layers` blocks are NextN/MTP heads, which sit past
    # `hparams.n_layer() = n_layer_all - n_layer_nextn` (llama-hparams.cpp).
    # That boundary does NOT keep them out of the attention cache in general:
    # `llama_kv_cache` loops over `n_layer_all` and only `_ARCH_MTP_NO_CACHE`
    # filters them out (llama-model.cpp). It does bound the *recurrent* state,
    # which `llama_memory_recurrent` allocates over `n_layer()`, and `is_recr` /
    # `set_swa_pattern` are both false past it. (gemma4-assistant is an MTP-only
    # draft model with `n_layer_nextn == n_layer_all`; the guard keeps `n_main`
    # at the block count rather than zero.)
    n_nextn = int(g("nextn_predict_layers") or 0)
    n_main = n_layer - n_nextn if 0 < n_nextn < n_layer else n_layer
    n_blocks = n_layer  # physical blocks, before any loop expansion
    n_loops = _n_loops(md)
    n_head = g("attention.head_count")
    n_embd = g("embedding_length")
    key_length = g("attention.key_length")
    value_length = g("attention.value_length")
    head_kv = g("attention.head_count_kv")

    if key_length is None and n_head and n_embd:
        key_length = n_embd // n_head  # default head dim
    if value_length is None:
        value_length = key_length
    if head_kv is None:
        head_kv = n_head  # MHA: kv heads == attention heads
    if key_length is None or value_length is None or head_kv is None:
        return None

    # MLA (DeepSeek-V2+, Kimi, GLM-DSA): only the compressed latent is cached.
    # `llama_hparams::is_mla()` is "both MLA head dims present and non-zero",
    # and llama-kv-cache.cpp then allocates K only (`has_v = !is_mla`). The K
    # width is the ordinary `n_embd_head_k * n_head_kv` -- for these GGUFs
    # `attention.key_length` is already kv_lora_rank + rope, and
    # `key_length_mla` / `value_length_mla` are the inner per-head dims used by
    # the attention math, never by the cache. `attention.value_length` is dead
    # weight here (Kimi-K3 ships a nonsensical 74) and must NOT be counted.
    is_mla = bool(g("attention.key_length_mla")) and bool(
        g("attention.value_length_mla")
    )
    # `_ARCH_K_ONLY_CACHE` archs get the same K-only storage without declaring
    # MLA head dims, so their `attention.value_length` must be dropped too.
    k_only = arch in _ARCH_K_ONLY_CACHE
    if is_mla or k_only:
        value_length = 0

    # A DeepSeek-V4 hybrid driven by `attention.compress_ratios` overrules both
    # numbers above: its full-context layers keep a wider row than the GGUF's
    # `attention.key_length` (the index key rides in it) and the rest of its
    # layers are sized separately, as compressed groups.
    hybrid = (
        _dsv4_hybrid_layout(md, arch, n_layer, key_length)
        if arch in _DSV4_HYBRID_FULL
        else None
    )
    if hybrid is not None:
        key_length, value_length = hybrid.full_dim, 0

    head_kv = _norm_per_layer(head_kv, n_layer)
    if head_kv is None:
        return None

    # A hybrid's recurrent blocks cache nothing. Most GGUFs say so by zeroing
    # `head_count_kv` on them, which needs no help; the Qwen3.5/3.6 family
    # instead ships a scalar `head_count_kv` plus a stride, so fold that back
    # into the same per-layer form and let one rule ("kv heads == 0 => no
    # cache") drive everything downstream. NextN/MTP blocks are dense attention
    # and never recurrent, matching `is_recr_impl[il] = il < n_layer() && ...`.
    recr_flags = _recurrent_flags(md, arch, n_layer)
    if recr_flags:
        recr_flags = [f and il < n_main for il, f in enumerate(recr_flags)]
        head_kv = [0 if recr_flags[il] else head_kv[il] for il in range(n_layer)]
    # Architectures that additionally keep their MTP blocks out of the main
    # attention cache (`mtp_on_hybrid_qwen35` / the STEP35+HY_V3 branch in
    # llama-model.cpp); everywhere else the cache loop runs to `n_layer_all` with
    # no filter, so the MTP block does get a cache layer.
    if n_nextn and arch in _ARCH_MTP_NO_CACHE:
        head_kv = [0 if il >= n_main else head_kv[il] for il in range(n_layer)]

    swa = g("attention.sliding_window")
    swa_flags = None
    if hybrid is not None:
        # The ratio says which layers are the sliding-window half of the raw
        # cache, and those layers get no token-rate group at all (see
        # `_dsv4_hybrid_groups`), so neither the pattern table nor the head-dim
        # mismatch warning below applies to them.
        swa_flags = [bool(r) for r in hybrid.ratios]
    elif swa and arch not in _DSV4_HYBRID_FULL:
        # A hybrid of that family whose ratios could not be read is left out on
        # purpose: `_dsv4_hybrid_layout` has just said so in terms of what this
        # model really caches, and "add it to _ARCH_SWA_PATTERN" is advice no
        # pattern could follow for a layout driven by per-layer ratios.
        # The GGUF pattern key overrides only the period; the phase, and the
        # period itself when the key is absent, come from the arch's loader.
        period, dense_first = _ARCH_SWA_PATTERN.get(arch, (None, False))
        pattern = g("attention.sliding_window_pattern")
        swa_flags = _swa_flags(
            period if pattern is None else pattern, n_layer, dense_first
        )
        if swa_flags is not None:
            # `set_swa_pattern` walks `n_layer()` and clears the rest, so an MTP
            # block is full-attention however the stride would land on it.
            swa_flags = [f and il < n_main for il, f in enumerate(swa_flags)]
        if swa_flags is None:
            sys.stderr.write(
                f"WARNING: '{arch}' declares attention.sliding_window={swa} but "
                "carries no sliding-window pattern, and none is known for this "
                "architecture (add it to _ARCH_SWA_PATTERN). Sizing every layer "
                "at the full context -- the KV-cache figures below are an UPPER "
                "BOUND, potentially several times the real allocation.\n"
            )
        elif (g("attention.key_length_swa") or key_length) != key_length or (
            g("attention.value_length_swa") or value_length
        ) != value_length:
            # ModelKV carries one key/value head dim for both layer groups.
            sys.stderr.write(
                f"WARNING: '{arch}' gives its sliding-window layers different "
                "key/value head dims than its full-attention layers; the "
                "KV-cache figures below use the full-attention dims for both "
                "groups and are therefore wrong.\n"
            )

    # Groups are split over the *physical* blocks; the loop expansion is
    # ModelKV's job (`n_loops`). Tiling the per-layer arrays here as the arch
    # loader does would be equivalent -- tiling preserves both the per-group
    # layer ratio and the `_group_kv_heads` average -- but it would put the
    # multiplication in this script instead of in the shared model.
    cached = [il for il in range(n_layer) if head_kv[il]]
    swa_layers = [il for il in cached if swa_flags and swa_flags[il]]
    swa_set = set(swa_layers)
    full_layers = [il for il in cached if il not in swa_set]
    if hybrid is not None:
        # The hybrid's window half is one of its compressed groups; leaving it
        # here would charge it the full-context row width a second time.
        swa_layers = []

    # Side caches allocated *in addition* to the token cache above; () for all
    # but the sparse-attention architectures. `tensors` is the fallback source
    # locator for a deepseek41 whose GGUF omits attention.kv_source_layers.
    compressed = _compressed_groups(
        md,
        arch,
        head_kv,
        key_length,
        value_length,
        cached,
        n_layer,
        n_main,
        tensors or (),
        hybrid=hybrid,
    )

    # A hybrid's recurrent blocks are not free: each holds a per-sequence f32
    # state buffer, allocated out of the same "context" pool as the KV cache and
    # reported in llama.cpp's memory breakdown alongside it. `n_layer - cached`
    # would not do: on an `_ARCH_MTP_NO_CACHE` arch an MTP block is neither.
    if recr_flags:
        recr_layers = [il for il in range(n_layer) if recr_flags[il]]
    else:  # recurrence marked by zeroing head_count_kv, within `n_layer()`
        recr_layers = [il for il in range(n_main) if not head_kv[il]]
    n_recr = len(recr_layers)
    recr_state = _recurrent_state_group(md, arch, n_head, n_embd, n_recr)
    if recr_state is not None:
        compressed = (*compressed, recr_state)
    shortconv_state = _shortconv_state_group(
        md, arch, head_kv, n_embd, key_length, n_main
    )
    if shortconv_state is not None:
        compressed = (*compressed, shortconv_state)
    ple_state = _ple_conv_state_group(md, arch, n_embd, recr_layers)
    if ple_state is not None:
        compressed = (*compressed, ple_state)

    spec = ModelKV(
        full_attn_layers=len(full_layers),
        full_attn_kv_heads=_group_kv_heads(head_kv, full_layers),
        sliding_window_layers=len(swa_layers),
        sliding_window_kv_heads=_group_kv_heads(head_kv, swa_layers),
        sliding_window_size=swa if swa_layers else 0,
        key_dim=key_length,
        value_dim=value_length,
        n_loops=n_loops,
        compressed=compressed,
    )

    gqa = isinstance(n_head, int) and any(head_kv[il] < n_head for il in cached)
    attn_kind = "MLA" if is_mla else ("GQA" if gqa else "MHA")
    if swa_layers:
        attn_kind += "+SWA"
    if k_only and not is_mla:
        attn_kind += " (K-only)"
    # Name the side caches rather than counting them; their fixed-size compressor
    # state buffers (ratio 0) are an implementation detail of the named ones.
    side_caches = [grp.name for grp in compressed if grp.ratio]
    if side_caches:
        attn_kind += " + " + ", ".join(side_caches)
    if n_recr:
        # Hybrid: the remaining layers are conv / recurrent / linear-attention
        # blocks that keep a fixed-size state instead of a KV cache.
        attn_kind += f" ({n_recr} recurrent)"
    # What the layer counts below deliberately do not add up to: on the
    # `compress_ratios` hybrid the rest of the model's layers are in the
    # compressed groups, not in `n_attn_layers`, and the layout line has to say
    # where they went.
    layout_extra = None
    if hybrid is not None:
        n_hca = sum(1 for r in hybrid.ratios if r)
        layout_extra = (
            f"{n_hca}x HCA at 1 compressed row per {_DSV4_HCA_RATIO} tok "
            f"({hybrid.swa_dim} dims) + a {hybrid.window}-token raw window"
        )
    # Layer counts for display come back out of the spec, so they carry the loop
    # expansion without this script ever multiplying anything. The *physical*
    # count and the schedule are only for display: a `sensenova_loop` GGUF already
    # counts one block per visit, so nothing here is multiplied.
    info = {
        "attn_kind": attn_kind,
        "loop": _loop_schedule(md),
        # How many blocks one forward pass executes. `block_count` is already
        # expanded for an aliased plan (`sensenova_loop`, where the visit count is
        # the layer count) and has to be multiplied for a repeated-pass one
        # (`nanbeige`); the MTP head is never part of the trunk's pass.
        "n_visits": n_blocks * n_loops - n_nextn,
        "n_attn_layers": spec.full_attn_layers_all + spec.sliding_window_layers_all,
        "n_full_layers": spec.full_attn_layers_all,
        "n_swa_layers": spec.sliding_window_layers_all,
        "swa_window": swa if swa_layers else None,
        "layout_extra": layout_extra,
        "n_blocks": n_blocks,
        "n_recr_layers": n_recr,
        # Only the MTP blocks actually kept out of the main cache are worth
        # calling out; elsewhere they are already inside `n_attn_layers`.
        "n_nextn_excluded": n_nextn if arch in _ARCH_MTP_NO_CACHE else 0,
        "n_loops": n_loops,
        "source": "metadata",
        "n_head": n_head,
        "head_kv_counts": [head_kv[il] for il in cached],
        "key_length": key_length,
        "value_length": value_length,
    }
    return spec, info


def _model_kv_from_tensors(tensors, n_loops=1):
    """Fallback: derive the KV geometry from per-layer tensor shapes when the
    hparams are missing. Handles separate attn_k/attn_v tensors and MLA
    (attn_kv_a_mqa); no SWA awareness. `n_loops` > 1 scales the result for a
    looped transformer, whose tensors describe only one pass (see `_n_loops`).
    Returns (spec, info); the geometry is empty (zero bytes at any context) if
    no KV tensors are found.

    * MLA (attn_kv_a_mqa present) -- one compressed latent is cached per layer
      and llama.cpp allocates no V cache (`has_v = !is_mla`):
          k_width += dims[1] of blk.N.attn_kv_a_mqa.weight  (kv_lora_rank + rope)
      MLA is checked FIRST: a hybrid MLA model (e.g. Kimi-K3) also carries
      attn_k/attn_v, but on its linear-attention layers, which cache nothing.
    * Standard attention -- K and V are separate tensors; sum their output
      widths over all layers (no extra x2):
          k_width += dims[1] of blk.N.attn_k.weight   (n_embd_k_gqa)
          v_width += dims[1] of blk.N.attn_v.weight   (n_embd_v_gqa)
    """
    mla = [d for n, d, _ in tensors if len(d) >= 2 and _RE_MLA.match(n)]
    if mla:
        attn_kind = "MLA"
        k_width, v_width = sum(d[1] for d in mla), 0
        n_attn_layers = len(mla)
    else:
        attn_kind = "GQA/MHA"
        k_width = sum(
            d[1] for n, d, _ in tensors if len(d) >= 2 and _RE_ATTN_K.match(n)
        )
        v_width = sum(
            d[1] for n, d, _ in tensors if len(d) >= 2 and _RE_ATTN_V.match(n)
        )
        n_attn_layers = sum(
            1 for n, d, _ in tensors if len(d) >= 2 and _RE_ATTN_K.match(n)
        )

    # Tensor shapes only recover the per-model totals, not the per-layer
    # `layers x heads x dim` factorisation, so fold both into the dims of a
    # single notional one-KV-head layer: ModelKV only ever uses the product.
    # `n_loops` then scales that one notional layer, which is exactly right --
    # the tensors describe a single pass over the blocks.
    spec = ModelKV(
        full_attn_layers=1,
        full_attn_kv_heads=1,
        sliding_window_layers=0,
        sliding_window_kv_heads=0,
        sliding_window_size=0,
        key_dim=k_width,
        value_dim=v_width,
        n_loops=n_loops,
    )
    info = {
        "attn_kind": attn_kind,
        # Display only, and the one count the spec cannot supply: its layer field
        # is the notional 1 above, so `full_attn_layers_all` is just `n_loops`.
        "n_attn_layers": n_attn_layers * n_loops,
        "n_blocks": n_attn_layers,
        "n_loops": n_loops,
        "kv_width": spec.elems_per_token,
        "source": "tensors",
    }
    return spec, info


def estimate_context_vram(tensors, metadata, n_ctx=262144):
    """Educated guess of the non-weight VRAM llama.cpp needs.

    Returns (kv_by_quant, overhead_bytes, info_dict).

    kv_by_quant is a dict {label: bytes}, keyed by `_kv_label`, with one entry
    per `_kv_quants` (quant, tail) pair. The cache geometry is derived from GGUF
    hparams when available (`_model_kv_from_metadata`), which reflects fused
    QKV, per-layer GQA, distinct K/V head dims, and sliding-window attention.
    For MLA models, or when the hparams are missing, it falls back to per-layer
    tensor shapes (`_model_kv_from_tensors`). Either way the bytes are computed
    by kv_cache_common.ModelKV -- the same model the KLD report's
    "Context (MiB)" column uses -- for KV_N_PARALLEL sequences.

    Overhead is the fixed CUDA context plus the logits/output buffer
    (n_vocab * 4 bytes for one decoded token) -- neither scales with context
    length or KV quantization.
    """
    n_vocab = 0
    for name, dims, _ in tensors:
        if name == "output.weight" and len(dims) >= 2:
            n_vocab = dims[1]
            break
    if not n_vocab:
        for name, dims, _ in tensors:
            if name == "token_embd.weight" and len(dims) >= 2:
                n_vocab = dims[1]
                break

    # hparams first -- `n_embd_k_gqa(il) = key_length * head_count_kv(il)` is
    # llama.cpp's own formula, and it is the only source that knows which layers
    # of a hybrid hold a KV cache at all (head_count_kv == 0 marks the conv /
    # recurrent / linear-attention blocks). Tensor shapes are the fallback for
    # GGUFs whose hparams are missing.
    arch = metadata.get("general.architecture")
    result = _model_kv_from_metadata(metadata, tensors)
    if result is None:
        result = _model_kv_from_tensors(tensors, _n_loops(metadata))
    spec, info = result
    kv_quants = _kv_quants(spec, arch)
    info["kv_exact_only"] = arch in _ARCH_EXACT_KV
    quant_bpw = {q: resolve_bpw(_effective_quant(q, arch)) for q, _ in kv_quants}
    # A KVarN cache also allocates an f16 staging ring, which bpw cannot express;
    # `_effective_quant` is what decides, since an `_ARCH_NO_KVARN` run stores the
    # plain fallback type and allocates no ring.
    quant_kvarn = {
        q: _effective_quant(q, arch).startswith("kvarn") for q, _ in kv_quants
    }
    kv_by_quant = {
        _kv_label(q, tail): int(
            spec.get_total_kv_cache_size(
                n_ctx, quant_bpw[q], quant_bpw[q], tail, KV_N_PARALLEL, quant_kvarn[q]
            )
        )
        for q, tail in kv_quants
    }

    # Lightning-indexer key cache (MiniMax-M3 MSA, llama.cpp PR #24908).
    # Block-sparse attention stores one extra key per token per indexer layer -- a
    # single MQA head of `indexer.key_length` dims, kept in f32 *alongside* the
    # full K/V cache (`n_embd_k_idx` in llama-kv-cache.cpp). Sparsity cuts
    # attention compute (a constant top-k blocks per query), not cache size, so
    # this is purely additive. Only the `_ARCH_INDEXER_KV` architectures store
    # their indexer keys this way; DeepSeek-V4 puts them in a compressed cache of
    # their own, already counted as a `spec.compressed` group above.
    idx_layers = set()
    if arch in _ARCH_INDEXER_KV:
        for name, _, _ in tensors:
            if ".indexer." in name:
                m = _BLK.match(name)
                if m:
                    idx_layers.add(int(m.group(1)))
    idx_head = (
        metadata.get(f"{arch}.attention.indexer.key_length") if arch else 0
    ) or 0
    if idx_layers and not idx_head:  # fall back to the indexer k_norm width
        for name, dims, _ in tensors:
            if name.endswith(".indexer.k_norm.weight") and dims:
                idx_head = dims[0]
                break
    index_cache_bytes = len(idx_layers) * idx_head * 4 * n_ctx  # f32, single head

    logits_bytes = n_vocab * 4
    overhead_bytes = CUDA_CTX_OVERHEAD + logits_bytes
    info["spec"] = spec
    info["n_ctx"] = n_ctx
    info["n_vocab"] = n_vocab
    info["logits_bytes"] = logits_bytes
    info["index_cache_bytes"] = index_cache_bytes
    info["n_idx_layers"] = len(idx_layers)
    info["idx_head"] = idx_head
    info["kv_by_quant"] = kv_by_quant
    info["arch"] = arch
    info["quant_bpw"] = quant_bpw
    info["kv_quants"] = kv_quants
    return kv_by_quant, overhead_bytes, info


def _recurrent_state_caveat(spec):
    """Note for the one runtime flag that multiplies a figure below several-fold.

    `llama_memory_recurrent` allocates `mem_size * (1 + n_rs_seq)` rows, not one:
    a recurrent state cannot be rewound by replaying tokens, so rolling back a
    rejected draft needs a snapshot per draftable token. `n_rs_seq` is
    `--spec-draft-n-max` whenever `--spec-type` includes an MTP / EAGLE3 / DFlash
    draft (`common_params_speculative::need_n_rs_seq`) and 0 otherwise, so the
    KV rows are the no-speculation figure -- with this project's own `models.ini`
    (`spec-type = draft-mtp`, `spec-draft-n-max = 4`) the real allocation is 5x
    them.
    """
    grp = next((g for g in spec.compressed if g.name == "recurrent state"), None)
    if grp is None:
        return []
    return [
        (
            "  note: the KV figures assume no speculative decoding. An MTP / "
            "EAGLE3 / DFlash\n"
            "        draft sets n_rs_seq = --spec-draft-n-max and llama.cpp then "
            "allocates (1 + n_rs_seq)\n"
            "        snapshots of the recurrent state, to roll back rejected draft "
            "tokens."
        )
    ]


def _kv_tail_caveats(spec, n_ctx):
    """One line for the `tN` column of the headline table.

    `llama-context.cpp` clamps the sliding-window tail to the window itself
    (`kv_tail_tokens_swa = min(N, n_swa)`), so a tail above it buys exact rows on
    the full-attention layers alone -- and every tail at or above it is the same
    allocation on a model with no full-attention layers at all. The clamp is
    already in the byte figures (`ModelKV._swa_tail`); what it costs is the
    meaning of the `tN` label, which is why it is said out loud here. Skipped when
    no reported tail reaches the clamp.
    """
    tails = [t for _, t in _kv_quants(spec) if t]
    window = min(n_ctx, spec.sliding_window_size) if spec.sliding_window_layers else 0
    if not tails or not window or max(tails) <= window:
        return []
    return [f"  note: the tail is clamped to {window} tokens on SWA layers"]


def _kv_cache_breakdown(info, kv_by_quant):
    """Human-readable, line-by-line derivation of the KV-cache figure from
    `info` (set by `_model_kv_from_metadata` / `_model_kv_from_tensors`) and the
    `kv_by_quant` dict. Returned as a list of indented lines for stderr.
    Shows the elems (quant-independent) derivation once, then a per-quant table
    of bytes for the types in `info["kv_quants"]`, split per layer group when the model
    has more than one."""
    spec = info["spec"]
    n_ctx = info["n_ctx"]
    # Straight from the spec, so it carries the loop expansion and cannot drift
    # from the byte figures below.
    total_width = spec.elems_per_token
    full_ctx_elems = total_width * n_ctx  # every layer at full n_ctx (no SWA)
    lines = ["    KV cache size derivation:"]
    gib = 1 << 30
    gb = 10**9
    if info.get("source") == "metadata":
        n_layer = info["n_attn_layers"]
        head_kv = info["head_kv_counts"]
        klen = info["key_length"]
        vlen = info["value_length"]
        uniform = len(set(head_kv)) == 1
        if info.get("loop") and info["loop"][3] != info["n_visits"]:
            # Either shape gives every visit a cache layer of its own -- the
            # weights are shared, the per-layer state is not -- so the cache is
            # sized on the visits, not on the blocks the file stores.
            start, end, count, n_phys = info["loop"]
            lines.append(
                f"      looped transformer: {n_phys} physical layers executed as "
                f"{info['n_visits']} block visits\n"
                f"      (layers {start}..{end} run {count}x, each visit with its "
                "own KV / recurrent state)"
            )
        if info.get("n_nextn_excluded"):
            lines.append(
                f"      {info['n_nextn_excluded']} NextN/MTP block(s) are in none "
                "of the counts below: this\n"
                "      architecture caches them in a separate MTP context, "
                "allocated only when\n"
                "      speculative decoding is on."
            )
        if uniform and not info.get("n_swa_layers"):
            per_layer = head_kv[0] * (klen + vlen)
            lines.append(
                f"      {n_layer} layers x {head_kv[0]} kv-heads x "
                f"({klen} key + {vlen} value) dims/layer x {n_ctx} tok"
            )
            lines.append(
                f"      = {n_layer} x {per_layer} elems/layer = "
                f"{total_width} elems/token x {n_ctx} tok "
                f"= {full_ctx_elems} elems"
            )
        else:
            head_kv_desc = f"{head_kv[0]}" if uniform else f"{head_kv} (per-layer)"
            lines.append(
                f"      {n_layer} layers; head_count_kv={head_kv_desc}, "
                f"key_length={klen}, value_length={vlen}, {n_ctx} tok"
            )
            lines.append(
                f"      = sum_layers(head_kv * ({klen}+{vlen})) * n_ctx = "
                f"{total_width} elems/token x {n_ctx} tok = "
                f"{full_ctx_elems} elems (no-SWA baseline)"
            )
            if info.get("n_swa_layers"):
                window = min(n_ctx, spec.sliding_window_size)
                swa_width = (
                    spec.sliding_window_layers_all
                    * spec.sliding_window_kv_heads
                    * (spec.key_dim + spec.value_dim)
                )
                saved = int(swa_width * (n_ctx - window))
                lines.append(
                    f"      SWA: {info['n_swa_layers']} layers cache "
                    f"{info['swa_window']} tok not {n_ctx} tok -- saves "
                    f"{saved} elems -> actual {full_ctx_elems - saved} elems"
                )
        for grp in spec.compressed:
            # Side caches, which for DeepSeek-V4 hold the history the 128-token
            # window above does not. The row derivation comes out of ModelKV so
            # it cannot drift from the bytes below.
            lines.append(
                f"      + {grp.name}: {grp.layers * spec.n_loops} layers x"
                f"{grp.kv_heads:g} kv-heads x ({grp.key_dim} key + "
                f"{grp.value_dim} value) dims, "
                + spec.compressed_note(grp, n_ctx, KV_N_PARALLEL)
            )
    else:  # tensor-shape path (hparams missing)
        kv_width = info["kv_width"]
        n_layer = info["n_attn_layers"]
        if "MLA" in info["attn_kind"]:
            width_desc = (
                "sum over layers of compressed-latent width "
                "(kv_lora_rank + rope, from attn_kv_a_mqa)"
            )
        else:
            width_desc = "sum over layers of (attn_k.width + attn_v.width)"
        lines.append(
            f"      {width_desc} = {kv_width} elems/token "
            f"(across {n_layer} layers) x {n_ctx} tok"
        )
        lines.append(f"      = {kv_width} x {n_ctx} = {full_ctx_elems} elems")

    lines.append(
        f"      KV cache size by quantization and exact tail, n_parallel="
        f"{KV_N_PARALLEL} (bpw from kv_cache_common.BPW, bytes from ModelKV):"
    )
    arch = info.get("arch")
    label_w = _kv_label_width(info["kv_quants"])
    for qname, tail in info["kv_quants"]:
        # `_effective_quant` differs from `qname` only where the architecture
        # cannot use KVarN and the CLI's plain fallback type is stored instead.
        effective = _effective_quant(qname, arch)
        bpw = info["quant_bpw"][qname]
        label = _kv_label(qname, tail)
        nbytes = kv_by_quant[label]
        subst = f", {qname} unsupported -> {effective}" if effective != qname else ""
        lines.append(
            f"        {label:{label_w}s}  ({bpw:7.4f} bpw, {bpw / 8:6.4f} B/elem"
            f"{subst}): {nbytes:>14,d} B = {nbytes / gib:7.2f} GiB  "
            f"{nbytes / gb:7.2f} GB"
        )
        groups = spec.cache_breakdown(
            n_ctx, bpw, bpw, tail, KV_N_PARALLEL, effective.startswith("kvarn")
        )
        if len(groups) < 2 and not tail:  # nothing the headline doesn't say
            continue
        for grp in groups:
            if info.get("source") == "tensors":
                # The tensor path recovers no per-layer factorisation (see
                # _model_kv_from_tensors), so its notional 1 layer x 1 head
                # would only mislead -- report the real totals instead.
                geom = f"{info['n_attn_layers']} layers, {total_width} elems/token"
            else:
                geom = (
                    f"{grp.layers} layers x{grp.kv_heads:g} kv-heads x"
                    f"{grp.key_dim}/{grp.value_dim} dim"
                )
            lines.append(
                f"          {grp.name:15s} {geom}; {grp.note} "
                f"-> {grp.nbytes / gib:7.2f} GiB"
            )
    return lines


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(
        description="Dump GGUF tensor info to CSV via header-only downloads."
    )
    ap.add_argument(
        "url",
        help="HF repo/directory URL (e.g. .../GLM-5.2-GGUF/tree/main/UD-IQ1_S) "
        "or a single .gguf blob URL (e.g. .../repo/blob/main/model.gguf)",
    )
    ap.add_argument("-o", "--output", default="gguf_tensors.csv")
    ap.add_argument(
        "--token", default=None, help="HF token (else $HF_TOKEN / $HUGGINGFACE_TOKEN)"
    )
    ap.add_argument(
        "--start-bytes",
        type=int,
        default=HEADER_START,
        help="initial prefix size (default 8 MiB)",
    )
    ap.add_argument(
        "--max-bytes",
        type=int,
        default=HEADER_CAP,
        help="per-file download cap (default 512 MiB)",
    )
    ap.add_argument("-q", "--quiet", action="store_true")
    ap.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="print the KV-cache size derivation and the per-group breakdown",
    )
    args = ap.parse_args()

    import os

    token = (
        args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    )
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    repo_id, revision, subdir = parse_hf_url(args.url)
    if not args.quiet:
        sys.stderr.write(f"repo={repo_id} rev={revision} subdir={subdir or '(root)'}\n")

    api = HfApi(token=token)
    all_files = api.list_repo_files(repo_id, revision=revision)
    if any(c in subdir for c in "*?["):
        # Glob pattern in the filename part of a blob/resolve URL.
        # Expand against the repo file list using Python fnmatch.
        ggufs = sorted(fnmatch.filter(all_files, subdir))
        if not ggufs:
            sys.exit(f"No files matched glob pattern: '{subdir}'")
    elif subdir.endswith(".gguf"):
        # URL points directly at a single .gguf file (a blob/resolve URL).
        # Needed when several variant single-file GGUFs share one folder and we
        # want just one, not the whole directory.
        if subdir not in all_files:
            sys.exit(f"File not found in repo: '{subdir}'")
        ggufs = [subdir]
    else:
        pfx = (subdir.rstrip("/") + "/") if subdir else ""
        ggufs = sorted(
            f for f in all_files if f.endswith(".gguf") and f.startswith(pfx)
        )
        if not ggufs:
            sys.exit(f"No .gguf files under '{pfx or repo_id}'")
    if not args.quiet:
        sys.stderr.write(f"found {len(ggufs)} GGUF file(s)\n")

    rows = []
    all_tensors = []  # gguf_common.TensorSize, in file order
    gguf_headers = []
    metadata = {}
    for f in ggufs:
        if not args.quiet:
            sys.stderr.write(f"  {f}\n")
        url = hf_hub_url(repo_id, f, revision=revision)
        hdr = read_gguf_tensors(
            url, headers, start=args.start_bytes, cap=args.max_bytes, quiet=args.quiet
        )
        # Split 0 carries the full hparams; later splits repeat only a subset.
        # First file wins so we keep the complete set.
        for k, v in hdr.metadata.items():
            metadata.setdefault(k, v)
        gguf_headers.append(hdr)

    # Sizes are settled per file (its own offsets and total size), and the lazy
    # tensors by the *merged* architecture -- which split 0 supplies while the
    # table itself may sit in any shard.
    lazy_names = lazy_tensor_names(metadata)
    lazy = {}
    unverified = []
    for hdr in gguf_headers:
        if not hdr.offsets_ordered:
            unverified.append("tensor table not in offset order")
        elif hdr.file_size is None:
            unverified.append("no Content-Range, so the last tensor is unverified")
        for ts in hdr.sizes():
            rows.append(build_row(ts))
            all_tensors.append(ts)
        for base, nbytes in hdr.lazy_bytes(lazy_names).items():
            lazy[base] = lazy.get(base, 0) + nbytes

    # Stable ordering: by layer number (blanks last), then tensor name.
    def sort_key(r):
        return (int(r[0]) if r[0] != "" else 1 << 30, r[1])

    rows.sort(key=sort_key)

    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "layer",
                "tensor_name",
                "geometry",
                "n_points",
                "quant",
                "bytes_per_point",
                "total_bytes",
                "bits_per_weight",
                "size_source",
            ]
        )
        w.writerows(rows)

    # Bonus: weight-class byte summary to stderr (does not touch the CSV).
    # Bucketed on the base tensor name -- r[1] is the name with `blk.N.` already
    # stripped by build_row, so dropping everything from the first `.` leaves
    # e.g. `ffn_gate_exps`, and `.weight`/`.bias`/scale variants land together.
    # The three FFN classes are worth separating because they scale differently:
    # routed experts are the bulk that `--cpu-moe` can offload, shared experts
    # and dense FFN fire on every token and belong in VRAM.
    #
    # Lazily-read tensors get a fourth class of their own, ahead of the rest.
    # They are weights on disk that are never *resident* weights: llama.cpp
    # registers their byte range and gathers the handful of rows a token needs
    # straight out of the mmap (`gguf_common.ARCH_LAZY_TENSORS`). Leaving one in
    # "everything else" would put a quarter of Qwen3.8-Flash-Next's file -- its
    # 26.8 GiB n-gram PLE table at UD-Q4_K_XL -- into a figure the reader takes
    # for the memory the model needs to run.
    exps = vexps = shexp = ffn = other = 0
    lazy_total = 0
    # Points per bucket, alongside the bytes, because a byte total is only a
    # bits-per-weight figure when it is divided by the weights it covers. A row
    # with no settled size was skipped above, so it is in neither total, and a
    # tensor with an empty shape contributes bytes but no points.
    pts = {"exps": 0, "vexps": 0, "shexp": 0, "ffn": 0, "other": 0, "lazy": 0}
    # A looped transformer executes its looped layers more than once per token
    # (`_loop_schedule`), so the weights a token traverses are more than the set
    # that must be resident. The always-on part of the loop region is summed here
    # and multiplied by the extra passes below; routed experts are left out, as
    # they are charged their activated share in the `all_tensors` pass instead.
    loop = _loop_schedule(metadata)
    loop_bytes = loop_pts = 0
    for r in rows:
        if not isinstance(r[6], int):
            continue
        n_points = r[3]
        parts = r[1].split(".")
        base = parts[0]
        # `blk.N.` is stripped from r[1], and the lazy names are stripped too
        # (`lazy_tensor_names`), so the bare names match directly.
        if r[1] in lazy:
            lazy_total += r[6]
            pts["lazy"] += n_points
            continue
        # `ffn_gate.<i>.weight` is the pre-merge per-expert spelling (grok and
        # early Mixtral conversions); it is a routed expert, not a dense FFN.
        legacy_exp = base in _DENSE_FFN and len(parts) > 1 and parts[1].isdigit()
        routed = legacy_exp or base.endswith("_exps") or base == _VALUE_EXPERTS
        if loop and not routed and loop[0] <= (int(r[0]) if r[0] else -1) < loop[1]:
            loop_bytes += r[6]
            loop_pts += n_points
        if base == _VALUE_EXPERTS:
            vexps += r[6]
            pts["vexps"] += n_points
        elif base.endswith("_exps") or legacy_exp:
            exps += r[6]
            pts["exps"] += n_points
        elif "_shexp" in base:
            shexp += r[6]
            pts["shexp"] += n_points
        elif base in _DENSE_FFN:
            ffn += r[6]
            pts["ffn"] += n_points
        else:
            other += r[6]
            pts["other"] += n_points
    resident_pts = pts["exps"] + pts["vexps"] + pts["shexp"] + pts["ffn"] + pts["other"]
    gib = 1 << 30  # binary gibibyte (2^30); HF web UI reports decimal GB (10^9)
    gb = 10**9

    def weight_line(label, nbytes, note="", points=None):
        """Weight-class line: bytes in GiB and GB, then the bits per weight those
        bytes imply over `points`, then any note.

        The bpw column is this class's own `bytes * 8 / points`, which is what a
        quant name is quoted at and what includes ik-llama's per-row scale
        overhead (it is part of the payload, not of the block). It is a property
        of the class, so the activated-per-token line shows its bucket's bpw too,
        and the lazy line's is the n-gram table's own quant -- which a publisher
        picks independently of the model's.
        """
        bpw = f"{nbytes * 8 / points:.2f} bpw" if points else ""
        line = (
            f"  {label:<32}: {nbytes / gib:8.2f} GiB  {nbytes / gb:8.2f} GB  {bpw:>10}"
        )
        return f"{line}  {note}\n" if note else f"{line}".rstrip() + "\n"

    # Size of the routed experts actually activated per token: top-k of the
    # routed experts fire (expert_used_count of expert_count), so only that
    # fraction of each *_exps tensor is touched. This is NOT "active parameters"
    # (the usual marketing figure), which also counts dense/shared/attn weights.
    arch = metadata.get("general.architecture")
    used = metadata.get(f"{arch}.expert_used_count") if arch else None
    n_experts = metadata.get(f"{arch}.expert_count") if arch else None
    # MoVA routes the V projection over its own expert pool with its own top-k;
    # see _VALUE_EXPERTS. Charging it the FFN router's k overstates it (8/64
    # instead of 4/64 on K2-Horizon-MoVA-36B-A4B: 1.69 GiB instead of 1.44).
    v_used = metadata.get(f"{arch}.attention.value_expert_used_count") if arch else None
    v_experts = metadata.get(f"{arch}.attention.value_expert_count") if arch else None
    activated_exps = activated_vexps = 0
    activated_pts = activated_vpts = 0
    loop_act = loop_act_pts = 0  # activated share of the looped block
    for ts in all_tensors:
        name, dims, nb = ts.name, ts.dims, ts.nbytes
        if "_exps." not in name or not dims:
            continue
        is_value = name.split(".")[-2] == _VALUE_EXPERTS
        used_k = v_used if is_value else used
        if used_k is None:
            continue
        n_expert = dims[-1]  # routed experts are the last (slowest) axis
        if not nb or not n_expert:
            continue
        u = used_k
        if isinstance(used_k, list):  # per-layer top-k
            m = _BLK.match(name)
            if not m or int(m.group(1)) >= len(used_k):
                continue
            u = used_k[int(m.group(1))]
        n_points = math.prod(dims)
        # A routed-expert tensor inside the looped block is fired once per pass,
        # so its activated share joins the loop extra as well.
        m = _BLK.match(name)
        in_loop = loop is not None and (
            loop[0] <= (int(m.group(1)) if m else -1) < loop[1]
        )
        if is_value:
            activated_vexps += nb // n_expert * u
            activated_vpts += n_points // n_expert * u
            if in_loop:
                loop_act += nb // n_expert * u
                loop_act_pts += n_points // n_expert * u
        else:
            activated_exps += nb // n_expert * u
            activated_pts += n_points // n_expert * u
            if in_loop:
                loop_act += nb // n_expert * u
                loop_act_pts += n_points // n_expert * u

    # Empty buckets are omitted: a dense model has no expert lines to show, and
    # an MoE without dense-FFN or shared-expert layers has none of those.
    summary = f"\nwrote {len(rows)} rows -> {args.output}\n"
    summary += _size_source_note(gguf_headers, unverified, metadata, gib)
    if exps:
        summary += weight_line(
            "routed-expert tensors (*_exps.*)", exps, points=pts["exps"]
        )
    if activated_exps:
        k_desc = (
            f"top-{used} of {n_experts}"
            if not isinstance(used, list) and n_experts
            else "per-layer top-k"
        )
        summary += weight_line(
            "of which activated per token",
            activated_exps,
            f"({k_desc} routed experts/token; excludes dense/shared/attn weights)",
            points=activated_pts,
        )
    if vexps:
        k_desc = (
            f"top-{v_used} of {v_experts}"
            if not isinstance(v_used, list) and v_experts
            else "per-layer top-k"
        )
        summary += weight_line(
            "value-expert tensors (MoVA)",
            vexps,
            "(replaces attn_v; NOT offloadable by --cpu-moe)",
            points=pts["vexps"],
        )
        summary += weight_line(
            "of which activated per token",
            activated_vexps,
            f"({k_desc} value experts/token)",
            points=activated_vpts,
        )
    if shexp:
        summary += weight_line(
            "shared-expert tensors (*_shexp*)",
            shexp,
            "(activated on every token)",
            points=pts["shexp"],
        )
    if ffn:
        summary += weight_line("dense FFN (ffn_{gate,up,down})", ffn, points=pts["ffn"])
    summary += weight_line(
        "everything else (attn/embd/norm)", other, points=pts["other"]
    )
    resident = exps + vexps + shexp + ffn + other
    # The second and later passes of a looped block traverse the same bytes again
    # (`_loop_schedule`), so they add to the per-token figure without adding a
    # single byte to the resident one. `loop` is (start, end, count, n_physical),
    # and the note says which layers carry the repetition.
    loop_note = ""
    loop_extra = loop_extra_pts = 0
    if loop:
        loop_extra = (loop_bytes + loop_act) * (loop[2] - 1)
        loop_extra_pts = (loop_pts + loop_act_pts) * (loop[2] - 1)
        loop_note = f"({loop[1] - loop[0]}/{loop[3]} layers loop {loop[2]}x)"
    # What a token actually touches: the routed experts its routers fire (both
    # the FFN pool and, on a MoVA model, the value-expert pool) plus every tensor
    # that fires on every token -- shared experts, dense FFN, attention,
    # embeddings, norms -- plus the extra passes of a looped block, which a dense
    # model has nothing else to show. Only known when the GGUF carries the
    # router's top-k, or when the file declares a loop.
    # The lazily-read n-gram table is in neither figure: it is not resident, and
    # its per-token cost is a handful of gathered rows, not a share of its bytes.
    if activated_exps or activated_vexps or loop_extra:
        summary += weight_line(
            "total (activated weights)",
            activated_exps + activated_vexps + shexp + ffn + other + loop_extra,
            loop_note,
            points=(
                activated_pts
                + activated_vpts
                + pts["shexp"]
                + pts["ffn"]
                + pts["other"]
                + loop_extra_pts
            ),
        )
    if lazy_total:
        summary += weight_line(
            "total (resident weights)", resident, points=resident_pts
        )
        summary += weight_line(
            "ngrams (can be read from disk)", lazy_total, points=pts["lazy"]
        )
        summary += weight_line(
            "total (all weights, on disk)",
            resident + lazy_total,
            points=resident_pts + pts["lazy"],
        )
    else:
        summary += weight_line("total (model weights)", resident, points=resident_pts)
    sys.stderr.write(summary)

    # Educated guess of non-weight VRAM (KV cache + fixed scratch/overhead).
    # It needs shapes and type ids only -- never byte sizes.
    kv_by_quant, overhead_bytes, info = estimate_context_vram(
        [(ts.name, ts.dims, ts.ttype) for ts in all_tensors], metadata
    )
    if all(v == 0 for v in kv_by_quant.values()):
        sys.stderr.write(
            "\ncontext/scratch VRAM estimate: SKIPPED -- could not derive KV "
            "width from metadata or tensor shapes (no head_count_kv / "
            "attn_k/attn_v / attn_kv_a_mqa)\n"
        )
    else:
        n_ctx = info["n_ctx"]
        if info.get("n_swa_layers"):
            layout = (
                f"{info['n_full_layers']}x full @ {n_ctx // 1024}k tok, "
                f"{info['n_swa_layers']}x SWA @ {info['swa_window']} tok"
            )
        else:
            layout = f"{info['n_attn_layers']}x full @ {n_ctx // 1024}k tok"
        # A looped plan caches one layer per *visit*, so its layer counts exceed
        # the number of weight blocks the file stores. Say so here, where the
        # counts are read, rather than leaving the reader to reconcile them with
        # the model's "N physical layers" figure.
        if info.get("loop") and info["loop"][3] != info["n_visits"]:
            layout += (
                f" (looped: {info['loop'][3]} physical layers -> "
                f"{info['n_visits']} block visits)"
            )
        # `6x full` alone would leave 37 of the 43 blocks unaccounted for: on the
        # `compress_ratios` hybrid they cache compressed rows, not token rows.
        if info.get("layout_extra"):
            layout += ", " + info["layout_extra"]
        sys.stderr.write(
            f"\ncontext/scratch VRAM estimate (rough, KV cache by quant type):\n"
            f"  attention layout: {layout}\n"
            f"  KV cache @ {n_ctx // 1024}k tokens:\n"
        )
        # Per-quant headline, padded so the GiB/GB columns line up. `tN` is the
        # beellama --kv-tail-tokens the quant is paired with (see `_kv_quants`).
        # Where a run cannot get the KVarN cache it asked for, the row labels say
        # so: plain qN_0 types for a model whose head dims KVarN cannot quantize
        # (plus the note), and `kvarnN -> qN_0` for an architecture whose bespoke
        # cache never sees the KVarN params.
        arch = info.get("arch")
        kv_quants = info["kv_quants"]
        labels = {(q, t): _kv_display_label(q, t, arch) for q, t in kv_quants}
        width = max(len(lbl) for lbl in labels.values())
        if info.get("kv_exact_only"):
            sys.stderr.write(
                f"  note: '{arch}' asserts an unquantized K cache in its graph "
                "(build_mla_out), so a\n        quantized -ctk aborts while the context "
                "is created -- sched_reserve builds\n        the graph before the first "
                "token -- instead of falling back, and a lone -ctk\n        with the "
                "default f16 -ctv is refused earlier still. Only an unquantized\n"
                "        (f16 / bf16) cache can run.\n"
            )
        elif not info["spec"].support_kvarn:
            sys.stderr.write("  note: KVarN is not usable for this model\n")
        if any(_effective_quant(q, arch) != q for q, _ in kv_quants):
            sys.stderr.write(
                f"  note: '{arch}' builds its own KV cache and is never handed the "
                "KVarN params (llama-model.cpp\n"
                "        branches before the KVarN test), so -ctk kvarnN silently "
                "stores the plain qN_0\n"
                "        fallback it is paired with -- the kvarn rows below are "
                "sized at that fallback.\n"
            )
        for line in _kv_tail_caveats(info["spec"], n_ctx) + _recurrent_state_caveat(
            info["spec"]
        ):
            sys.stderr.write(line + "\n")
        for qname, tail in kv_quants:
            nbytes = kv_by_quant[_kv_label(qname, tail)]
            sys.stderr.write(
                f"    {labels[qname, tail]:{width}s}  {nbytes / gib:7.2f} GiB  "
                f"{nbytes / gb:7.2f} GB\n"
            )
        sys.stderr.write(
            f"  fixed overhead (CUDA ctx {CUDA_CTX_OVERHEAD / gib:.2f} GiB + "
            f"logits {info['logits_bytes'] / gib:.2f} GiB, n_vocab="
            f"{info['n_vocab']}): {overhead_bytes / gib:8.2f} GiB  "
            f"{overhead_bytes / gb:8.2f} GB\n"
        )
        if args.verbose:
            sys.stderr.write("\n".join(_kv_cache_breakdown(info, kv_by_quant)) + "\n")

    # Lightning-indexer key cache (MSA/DSA) -- additive to the KV cache above.
    if info.get("index_cache_bytes"):
        ic = info["index_cache_bytes"]
        sys.stderr.write(
            f"  + lightning-indexer key cache (MSA/DSA sparse attn, "
            f"{info['n_idx_layers']} indexer layers x {info['idx_head']} dims, "
            f"f32): {ic / gib:8.2f} GiB  {ic / gb:8.2f} GB\n"
            "  (additive to the KV cache above -- sparse attention cuts compute, "
            "not cache size; only present when the GGUF carries indexer tensors)\n"
        )


if __name__ == "__main__":
    main()
