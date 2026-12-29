#!/usr/bin/env python

"""
Point this at a Hugging Face repo directory (or whole repo), or at a single
.gguf file (a blob/resolve URL), containing split/single GGUF files. It finds
every .gguf file (or just the one named), downloads ONLY the header of each
(via HTTP Range requests -- a few MB, never the multi-GB tensor payload), plus
tiny side tensors when a file uses a custom code stream, parses the tensor-info
table, and writes a CSV with one row per tensor:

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
settled the size, and the one a quant name is quoted at. For a trellis-coded GGUF
whose code streams are stored under a stock integer type, `n_points` is the
number of weights represented by the stream and the quant name is the coded
rate, both read from the file's side-band descriptors.

Usage
-----
    pip install huggingface_hub requests        # gguf is optional (nicer names)

    # whole directory, a single file (blob URL), or a glob over the filename:
    python gguf-meta-extract.py <url> -o out.csv

    # private/gated repos:
    HF_TOKEN=hf_xxx python gguf-meta-extract.py <url> -o out.csv

    # -v/--verbose prints the KV-cache size derivation and the per-layer-group
    # breakdown behind every KV row (where the excluded NextN/MTP blocks are
    # named too)

The header parser, the ggml type table and the lazy-read rules live in
gguf_common.py, which perplexity.py shares so that a run's `# model:` provenance
records the same lazily-read byte count this script reports.
"""

import argparse
import csv
import fnmatch
import math
import re
import struct
import sys
import textwrap
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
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
    tensor's size be read off its offset; None when the response carried none.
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
    """Fetch increasing prefixes until the header parses; `file_size` is set when
    the server reported the total (see `fetch_prefix`)."""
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
# block's plain `attn_v`. It is a routed expert tensor by name, but:
#   * its top-k is `attention.value_expert_used_count`, NOT the FFN router's
#     `expert_used_count`, so activated bytes must not use the FFN's k;
#   * `--cpu-moe` cannot offload it: llama.cpp's override regex is
#     `\.ffn_(up|down|gate|gate_up)_(ch|)exps` (LLM_FFN_EXPS_REGEX in
#     common/common.h), which `attn_v_exps` does not match.
#
# It changes nothing about the KV cache: build_routed_value() sums the selected
# experts into one `n_embd_v_gqa`-wide V row before build_attn().
_VALUE_EXPERTS = "attn_v_exps"


def build_row(ts, codec=None):
    """One CSV row for a `gguf_common.TensorSize`.

    `bytes_per_point` keeps the block-payload meaning when the type table settled
    the size (the ik-llama per-row scale overhead is folded into `total_bytes` and
    is not expressible per point), and becomes the measured payload/point when
    the offsets settled it -- the only number that means anything for a type id
    this table does not describe.

    *codec* replaces the geometry, point count and quant name for a custom code
    stream. Its byte total still comes from the header; only the denominator and
    the name change.
    """
    m = _BLK.match(ts.name)
    if m:
        layer, tname = m.group(1), m.group(2)
    else:
        layer, tname = "", ts.name

    qname, block, tsize, _row_meta = quant_info(ts.ttype)
    if codec:
        geometry = codec["geometry"]
        n_points = codec["n_points"]
        qname = codec["quant"]
        if ts.nbytes is None:  # unknown type and no usable offset: no size info
            bpp, total = "", ""
        else:
            bpp = f"{ts.nbytes / n_points:.6g}" if n_points else ""
            total = ts.nbytes
        bpw = f"{codec['bits_per_weight']:.6g}"
        return [layer, tname, geometry, n_points, qname, bpp, total, bpw, ts.source]

    geometry = "x".join(str(d) for d in ts.dims)
    n_points = math.prod(ts.dims)
    if ts.nbytes is None:  # unknown type and no usable offset: no size info
        bpp, total = "", ""
    elif ts.source == "table" and block:
        bpp = f"{tsize / block:.6g}"
        total = ts.nbytes
    else:
        bpp = f"{ts.nbytes / n_points:.6g}" if n_points else ""
        total = ts.nbytes
    # Both operands come from the settled size and the header's own dims, so a
    # re-numbered type id still yields a real bpw.
    bpw = f"{ts.nbytes * 8 / n_points:.6g}" if ts.nbytes and n_points else ""
    return [layer, tname, geometry, n_points, qname, bpp, total, bpw, ts.source]


# A fork can pack weights into a custom code stream while storing the code words
# under a stock ggml type. Majorana/Inkling-2 does that with I16 code words: the
# header's 2 bytes/point describe the stream, not a 16-bit weight. The code rate
# and matrix shape live in the I32 `<prefix>.trellis_desc` side tensor, one 8-int
# record per coded matrix:
#   (kind, tbits, ...); kind 0 stores `tbits` bits/weight, kind 3 stores four
#   weights per code tuple, so its rate is `tbits / 4`. The packed tensor's I16
#   element count times 16 is the stream's bit count; dividing by the rate gives
#   the weight count. `<prefix>.trellis_gamma` gives (rows + cols) / 16, which
#   resolves that product into a shape.
_TRELLIS_CODE = re.compile(r"(?P<base>.+)\.trellis_codes(?P<band>_\d+)?$")
_TRELLIS_DESC_WIDTH = {0: 1, 3: 4}


def _read_i32_tensor(url, headers, hdr, ts, session=None):
    """Range-fetch one small I32 tensor's payload from a remote GGUF."""
    if ts.nbytes is None or ts.nbytes <= 0 or ts.nbytes % 4:
        raise ValueError("no settled I32 payload size")
    # Offsets are relative to the data section, which begins at the first
    # alignment boundary after the parsed header.
    data_start = (hdr.header_len + hdr.alignment - 1) // hdr.alignment * hdr.alignment
    start = data_start + ts.offset
    req_headers = dict(headers)
    req_headers["Range"] = f"bytes={start}-{start + ts.nbytes - 1}"
    get = session.get if session is not None else requests.get
    with get(url, headers=req_headers, timeout=30) as r:
        if r.status_code != 206:
            raise ValueError(f"HTTP {r.status_code} for byte range")
        data = r.content
    if len(data) != ts.nbytes:
        raise ValueError(f"got {len(data)} of {ts.nbytes} bytes")
    return struct.unpack(f"<{len(data) // 4}i", data)


def _reshape_from_sum(total_side, product):
    """(rows, cols) from rows+cols and rows*cols, or None if not integral."""
    disc = round(total_side * total_side - 4 * product)
    if disc < 0:
        return None
    root = math.isqrt(disc)
    if root * root != disc or (total_side + root) % 2:
        return None
    return int((total_side - root) // 2), int((total_side + root) // 2)


def trellis_codec_rows(tensor_sources, headers, quiet=False):
    """Reinterpret trellis code streams as weights.

    `tensor_sources` maps every full GGUF tensor name to `(url, header, size)`.
    Returns full-name -> row fields that `build_row` should replace. A code
    tensor whose descriptor cannot be read keeps its stock I16 row and a warning.
    """
    pending = []
    for name, (url, hdr, ts) in tensor_sources.items():
        m = _TRELLIS_CODE.match(name)
        if not m:
            continue
        base, band = m.group("base"), m.group("band") or ""
        desc = tensor_sources.get(base + ".trellis_desc" + band)
        if desc is not None:
            pending.append((name, url, ts, base, band, desc))
    if not pending:
        return {}

    thread_local = threading.local()
    sessions = []
    sessions_lock = threading.Lock()

    def session():
        current = getattr(thread_local, "session", None)
        if current is None:
            current = requests.Session()
            thread_local.session = current
            with sessions_lock:
                sessions.append(current)
        return current

    def fetch(item):
        _, url, _, _, _, desc = item
        try:
            return _read_i32_tensor(url, headers, desc[1], desc[2], session()), None
        except (requests.RequestException, ValueError) as exc:
            return None, exc

    # One tiny Range request per descriptor; sequential fetches dominated the
    # runtime on a 200-tensor model. Reuse one connection per worker and keep a
    # modest cap so a CDN does not see a burst of hundreds of connections.
    if not quiet:
        sys.stderr.write(f"    reading {len(pending)} trellis descriptors\n")
    fetched = []
    try:
        with ThreadPoolExecutor(max_workers=12) as pool:
            for done, result in enumerate(pool.map(fetch, pending), 1):
                fetched.append(result)
                if not quiet and done % 64 == 0:
                    sys.stderr.write(f"    {done}/{len(pending)} descriptors\n")
    finally:
        for current in sessions:
            current.close()

    found = {}
    for (name, url, ts, base, band, desc), (values, error) in zip(pending, fetched):
        if error is not None:
            if not quiet:
                sys.stderr.write(f"    warning: {base}.trellis_desc: {error}\n")
            continue
        n_matrices = desc[2].dims[-1]  # dims are [8 fields, N descriptors]
        if len(values) != 8 * n_matrices:
            if not quiet:
                sys.stderr.write(
                    f"    warning: {base}.trellis_desc has {len(values)} ints, "
                    f"expected {8 * n_matrices}\n"
                )
            continue

        rates = []
        for i in range(n_matrices):
            kind, tbits = values[8 * i : 8 * i + 2]
            width = _TRELLIS_DESC_WIDTH.get(kind)
            rates.append(tbits / width if width else None)
        code_points = math.prod(ts.dims)
        if not code_points:
            continue

        gamma = tensor_sources.get(base + ".trellis_gamma" + band)
        total_side = None
        if gamma is not None:
            total_side = math.prod(gamma[2].dims) * 16 / n_matrices
        direct_weights = None
        embedded = None
        if gamma is None:
            # The embedding has bands with different row counts, so one rate
            # cannot describe the whole stream. Its scale and sign side tensors
            # give (rows, cols) directly.
            scale = tensor_sources.get(base + ".trellis_scale")
            signs = tensor_sources.get(base + ".trellis_signs")
            if scale and signs:
                embedded = (
                    math.prod(scale[2].dims),
                    math.prod(signs[2].dims) * 8,
                )
                direct_weights = embedded[0] * embedded[1]
        known_rates = [rate for rate in rates if rate is not None]
        per_matrix = (
            code_points * 16 / sum(known_rates)
            if len(known_rates) == n_matrices and total_side is not None
            else None
        )
        bare_base = re.sub(r"^blk\.\d+\.", "", base)
        found[name] = {
            "ts": ts,
            "group": (bare_base, band),
            "n_matrices": n_matrices,
            "rates": rates,
            "total_side": total_side,
            "per_matrix": per_matrix,
            "direct_weights": direct_weights,
            "embedded": embedded,
            "packed_geometry": "x".join(str(d) for d in ts.dims),
        }

    # A few experts use a descriptor kind whose rate is not in the two known
    # widths. One shape per tensor name across all layers, so the other layers
    # settle it; this also removes the skew those few slices add to per_matrix.
    groups = {}
    for entry in found.values():
        if entry["per_matrix"] is not None:
            groups.setdefault(entry["group"], []).append(round(entry["per_matrix"]))
    modes = {
        key: Counter(values).most_common(1)[0][0] for key, values in groups.items()
    }

    for name, entry in found.items():
        n_matrices = entry["n_matrices"]
        if entry["direct_weights"] is not None:
            weights = entry["direct_weights"]
        elif entry["group"] in modes:
            weights = modes[entry["group"]] * n_matrices
        elif entry["per_matrix"] is not None:
            weights = entry["per_matrix"] * n_matrices
        else:
            if not quiet:
                sys.stderr.write(f"    warning: {name}: no coded rate is known\n")
            continue
        weights = round(weights)
        if not weights:
            continue
        code_bits = math.prod(entry["ts"].dims) * 16
        rates = entry["rates"]
        uniform = None
        if (
            len(rates) == n_matrices
            and all(rate is not None for rate in rates)
            and all(abs(rate - rates[0]) < 1e-9 for rate in rates)
        ):
            uniform = rates[0]
        quant = f"TRELLIS-{uniform:g}" if uniform is not None else "TRELLIS-mix"
        geometry = entry["packed_geometry"]
        if entry["embedded"]:
            rows, cols = entry["embedded"]
            geometry = f"{rows}x{cols}"
        elif entry["total_side"] is not None:
            shape = _reshape_from_sum(entry["total_side"], weights / n_matrices)
            if shape:
                geometry = "x".join(str(d) for d in shape)
                if n_matrices > 1:
                    geometry += f"x{n_matrices}"
        entry["row"] = {
            "geometry": geometry,
            "n_points": weights,
            "quant": quant,
            "bits_per_weight": code_bits / weights,
        }
    return {name: entry["row"] for name, entry in found.items() if "row" in entry}


def _size_source_note(gguf_headers, unverified, metadata, gib):
    """stderr note about where each tensor's byte size came from.

    A ggml type id is an integer with no registry behind it, so a fork that
    re-numbered its enum makes `GGML_SIZES` -- and with it the CSV's `quant`
    column -- describe a format the file does not hold. The offsets cannot be
    wrong about their own file, so sizes come from there and this note names the
    ids where the two sources disagreed.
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
# Fixed CUDA context + driver/handle overhead per device: the part of VRAM usage
# that does NOT scale with context length, batch size or KV-cache quantization.
CUDA_CTX_OVERHEAD = 400 << 20


# Match the per-layer KV-cache-defining tensors by their exact (blk.N-stripped)
# name: a substring test would wrongly catch `indexer.attn_k.weight` (the
# sparse-attention lightning indexer in DeepSeek/GLM-style models), which is NOT
# part of the KV cache.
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

    An arch carrying `{arch}.num_loops` (nanbeige) runs its `block_count`
    physical blocks that many times, each pass with its own KV-cache layer:
    `n_layer_all = block_count * num_loops` (`src/models/nanbeige.cpp`).
    `inkling2_loop` repeats only its `[loop.start, loop.end)` core but allocates
    a cache slot per extra visit: `n_slot = n_layer + (count - 1) * (end - start)`
    (`src/models/inkling2-loop.cpp`); when that is an integer multiple of
    `n_layer`, ModelKV's uniform `n_loops` reproduces the slot count exactly.

    The expansion itself is ModelKV's `n_loops` field, so it applies to the
    hand-curated `MODEL_KV` table too. Not every looped architecture expands
    here: `sensenova_loop` counts one block per *visit* in `block_count` already,
    and `glm-loop` (GLM-5.4) adds SWA-only slots for its repeated core rather
    than a second copy of every layer, so both have `n_loops == 1`
    (`_loop_schedule` and `_glm_loop_layout` know those two).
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

    Returns ``(start, end, count, n_physical)``: plan layers ``[start, end)`` run
    ``count`` times, and `n_physical` is how many distinct blocks the file stores
    weights for. Two shapes, which is why this is not folded into `_n_loops`:

    * **Aliased visits** (`sensenova_loop`): `block_count` counts one block *per
      visit*, so the plan is already expanded and `n_layer_all = block_count`.
      The second and later visits own no tensors, and ``n_physical = n_layer -
      (count - 1) * (end - start)``. The weights are shared but every visit gets
      its own KV / recurrent state, so the cache is sized on `block_count`.
    * **Repeated passes** (`nanbeige`): `num_loops` runs every physical block
      again (`_n_loops`); nothing to alias, so both counts coincide.
    * **Partial repeated pass** (`glm-loop`): `block_count` is the physical
      block count and the loader runs the core `[loop.start, loop.end)` a second
      time using appended cache slots (`n_layer_all = n_layer + loop_end -
      loop_start`). The extra slots own only an SWA cache, not a second
      full-attention cache; `_glm_loop_layout` sizes that group.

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
        if arch == "glm-loop":
            # glm-dsa.cpp requires count == 2 and loop_end < n_phys; the file
            # stores all n_layer physical blocks and the loader appends one
            # SWA-only cache slot per core layer for the second pass.
            if count != 2 or end >= n_layer:
                return None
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


class _GlmLoop(NamedTuple):
    """Extra cache slots a `glm-loop` second pass adds beyond its physical blocks.

    `glm-dsa.cpp` appends one slot per core layer (`loop_end - loop_start`) and
    marks every appended slot SWA (`is_swa_impl = true`), leaving all physical
    blocks full-attention. Those slots are what the second pass caches: its own
    `attention.sliding_window` (128 tokens) beside the first pass's DSA-selected
    MLA rows.
    """

    extra_swa_layers: int
    swa_window: int
    core_layers: tuple[int, ...]


def _glm_loop_layout(md, arch, n_layer, n_main):
    """`_GlmLoop` for a valid GLM-5.4 GGUF, else None (after a warning)."""
    if arch != "glm-loop":
        return None

    def g(key):
        return md.get(f"{arch}.{key}")

    start, end, count = g("loop.start"), g("loop.end"), g("loop.count")
    swa = g("attention.sliding_window")
    valid = (
        all(isinstance(v, (int, float)) for v in (start, end, count, swa))
        and int(count) == 2
        and 0 <= int(start) < int(end) < n_layer
        and n_main == n_layer
        and int(swa) > 0
    )
    if not valid:
        sys.stderr.write(
            f"WARNING: '{arch}' carries an invalid loop configuration "
            f"(start={start}, end={end}, count={count}, "
            f"sliding_window={swa}, block_count={n_layer}); sizing the physical "
            "layers as full-attention and ignoring the second pass.\n"
        )
        return None
    return _GlmLoop(
        extra_swa_layers=int(end) - int(start),
        swa_window=int(swa),
        core_layers=tuple(range(int(start), int(end))),
    )


def _swa_flags(pattern, n_layer, dense_first=False):
    """Per-layer SWA bool list, mirroring `llama_hparams::set_swa_pattern`.

    * Array form (gemma4, lfm2, mimo2): one bool per layer, True => SWA.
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
# `hparams.set_swa_pattern(period, dense_first)` call in each arch's loader
# (`src/models/<arch>.cpp`). arch name -> (default period, dense_first);
# period 0 => every layer is SWA, period 1 => none is.
#
# Not redundant with the GGUF: `attention.sliding_window_pattern` is optional
# and, when present, only overrides the *period*. The dense-first phase lives
# exclusively in the arch code, as does the period itself for the many GGUFs
# that omit the key. Without it, a model declaring `attention.sliding_window`
# but no pattern (Laguna, Gemma-3) is sized as all full-attention.
#
# Architectures that read the pattern as a per-layer bool array (gemma4, lfm2,
# mimo2, step35, nanbeige, dflash) need no entry. cohere2moe and mellum are
# deliberately absent: their loaders apply a period only when the key is present.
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
# Every *other* hybrid (nemotron-h, falcon-h1, jamba, granite-hybrid, lfm2,
# plamo2, kimi-linear) zeroes `head_count_kv` on its recurrent blocks, which the
# generic path already picks up; a Qwen3.5/3.6 GGUF carries a plain scalar
# `attention.head_count_kv` covering every block, so without this table three
# quarters of a Qwen3.6 stack is sized as full attention. `sensenova_loop` is the
# same trunk (`llama_model_sensenova_loop` derives from `llama_model_qwen35`): it
# requires `attention.recurrent_layers`, but the stride is the parent's fallback.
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
# cached by default like any other dense block; only these pass a filter that
# drops it, giving it a separate context allocated only for speculative decoding:
#   * `mtp_on_hybrid_qwen35` (qwen35, qwen35moe) and the STEP35/HY_V3 branch;
#   * hy_v4_flash's `il < n_layer()` pair of filters in llama-model.cpp;
#   * the shared GLM_DSA / DEEPSEEK32 case, whose `filter_mla = il < n_layer()`
#     covers the trunk alone. GLM-5.2: 79 blocks, 1 MTP block, 78 cached.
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
    # allocates it only for speculative decoding. Qwen4-35B-A3B's 41 blocks
    # (40 trunk + 1 MTP) cache 10 layers, not the 11 its `attn_k` tensors suggest.
    "qwen4exp",
    # `sensenova_loop`'s MTP head is a `qwen35`-style dense block in
    # `mtp_on_hybrid_qwen`, and its hybrid filters are `il < n_layer() && ...`,
    # so the block is in neither the attention cache nor the recurrent state.
    "sensenova_loop",
    # NemoChonk's hybrid filters (`filter_attn` / `filter_idx` / `filter_recr`,
    # PR #35025) all require `il < n_layer()`, and an MTP draft context holds
    # the MTP block alone. Flash's `mistral5` GGUF shares the same layout.
    "nemochonk",
    "mistral5",
}


def _recurrent_flags(md, arch, n_layer):
    """Per-layer "this block is recurrent" bool list, or None if not a hybrid.

    A recurrent (conv / linear-attention / SSM) block keeps a fixed-size state
    instead of a KV cache, so it is excluded from the token cache and charged the
    state buffer of `_recurrent_state_group` instead. The explicit
    `{arch}.attention.recurrent_layers` array wins wherever present;
    `_ARCH_FULL_ATTN_INTERVAL` is the stride fallback. Architectures marking
    recurrence by zeroing `head_count_kv` return None here, for the caller's
    generic `head_kv[il] == 0` test.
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
    KV cache: every layer convolves K and V plus the attention and FFN outputs,
    so the state is `n_sconv_channels * (l_cache - 1)` f32 elements
    (llama-hparams.cpp), with `n_sconv_channels` the widest layer's
    `2*n_embd_k_gqa + 2*n_embd`. It does not scale with the context, and
    `ModelKV.n_loops` expands the layer count as it does the KV slots.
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


# `nemochonk.cpp` hardcodes `ssm_householder_count = 3` (a GDP layer update
# count); `mistral5` carries it in the GGUF as `gdp.householder_count`. When set,
# llama-hparams.cpp replaces the Mamba state formula with the Gated Delta Product
# one, so the plain default would halve the recurrent state.
_ARCH_SSM_HOUSEHOLDER = {"nemochonk": 3}


def _recurrent_state_group(md, arch, n_head, n_embd, layers):
    """The recurrent blocks' state buffer, as a context-independent CompressedKV.

    `llama_memory_recurrent` allocates, per recurrent layer and per sequence, two
    f32 tensors: a rolling/conv state of `n_embd_r()` and a recurrent state of
    `n_embd_s()` (llama-hparams.cpp). Neither scales with the context --
    `CompressedKV`'s `ratio == 0` shape. Both widths mirror llama.cpp's branch
    order: RWKV, then LFM2's short conv, then Kimi's KDA, then GDP's householder
    state, then the Mamba default. Returns None when the model carries none of
    those hparams.
    """
    if not layers:
        return None

    def g(key):
        return md.get(f"{arch}.{key}") or 0

    wkv_head_size = g("wkv.head_size")
    l_cache = g("shortconv.l_cache")
    kda_head_dim = g("kda.head_dim")
    householder = (
        g("gdp.householder_count")
        or g("ssm.householder_count")
        or _ARCH_SSM_HOUSEHOLDER.get(arch, 0)
    )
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
    elif householder and d_conv:
        q = n_group * d_state
        n_embd_r = (d_conv - 1) * (q + householder * (q + d_inner))
        n_embd_s = d_state * d_state * n_group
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
    across tokens. It cannot share the delta-net conv state next door, so
    `llama_memory_recurrent` gives it a third tensor, `cache_ple_r_l`, of

        ple_conv_state() = (ple.conv_kernel - 1) * ple.ngram_size
                           * hyper_connection.count * n_embd

    f32 elements (llama-hparams.cpp), on the same rows as `r`/`s`. Only PLE
    layers that are also *recurrent* get one: the tensor is allocated inside
    `llama_memory_recurrent`'s loop, after `filter_recr` rejected the
    dense-attention layers.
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
# (`dsv4_make_k_only` in llama-kv-cache-dsv4.cpp) to get `has_v = false` storage,
# so `attention.value_length` is never allocated -- as for a real MLA model, but
# without the MLA head dims in the header. deepseek41 fuses K and V the same way:
# the compressor and the raw `attn_kv` row both emit ONE 512-wide latent per
# token (`head_count_kv` = 1 covers all 64 attention heads).
_ARCH_K_ONLY_CACHE = {"deepseek4", "deepseek41"}

# Architectures that keep their lightning-indexer keys in the *main* KV cache, as
# an extra f32 stream of `n_embd_k_idx(il)` next to K/V (`hparams.indexer_kv =
# true`, allocated in llama-kv-cache.cpp). MiniMax-M3's MSA is the only one; the
# other architectures that ship `.indexer.` tensors put those keys in a side cache
# of their own, modelled by `_compressed_groups`, so charging them a full-context
# f32 stream as well would double-count.
_ARCH_INDEXER_KV = {"minimax-m3"}

# Architectures that put their indexer keys in a **full-context side cache** of
# one row per token, built by fooling a plain `llama_kv_cache` with a doctored
# copy of the hparams: `n_head_kv_arr` filled with 1 and `n_embd_head_k_full`
# replaced by `attention.indexer.key_length` (`llama_kv_cache_dsa`'s `hparams_lid`
# for deepseek32 / glm-dsa / glm-loop, `llama_memory_hybrid_idx`'s `hparams_idx`
# for qwen4exp). It takes the run's K/V quant and, being a separate cache, is
# passed no `--kv-tail-tokens` at all.
#
# Only the *K* width is doctored, so the V side follows `has_v = !is_mla()` on
# that same copy: deepseek32 and glm-dsa are MLA and get no V cache, while
# qwen4exp declares no MLA head dims and does allocate a V of
# `attention.value_length` next to its indexer K, which the graph never reads.
# Transcribed as allocated, not as intended. On the k-pool archs the K width is
# not a bare `indexer.key_length` (`_INDEXER_KPOOL_ROW_SLOTS`). Both DeepSeek-V4
# architectures are absent: their index keys live in compressed rows.
_ARCH_INDEXER_SIDE_CACHE = {
    "deepseek32",
    "glm-dsa",
    # GLM-5.4's `glm-loop` shares `llama_model_glm_dsa`'s `create_memory` and
    # `kv_lid` cache; only the SWA second-pass slots are new.
    "glm-loop",
    "qwen4exp",
    # Mistral 5 NemoChonk (Nano, and Flash's `mistral5` GGUF): the eight /
    # twelve GDP-hybrid attention layers carry a lightning indexer whose keys
    # live in `llama_memory_hybrid_idx`'s side cache, one row per token, one
    # kv-head of `indexer.key_length` (128) dims.
    "nemochonk",
    "mistral5",
    # Hy4-preview. Two spellings, two different allocations: the GGUFs of
    # AngelSlim/Hy4-preview-GGUF carry `general.architecture = hyv4` (their own
    # patched llama.cpp, the only build that loads them), while upstream's loader
    # name is `hy_v4`.
    "hyv4",
    "hy_v4",
    # Hy4.1-Flash's k-pool indexer lives in `llama_memory_idx_iswa`: same shape,
    # but only on the sparse layers that own one, at a width of
    # `indexer_head_size * indexer_kpool_row`.
    "hy_v4_flash",
}

# Non-MLA architectures whose indexer side cache is still K-only: their cache
# constructor (`llama_memory_hybrid_idx`) stamps the doctored hparams with
# `n_embd_head_k_mla_impl` / `n_embd_head_v_mla_impl` = `indexer_head_size`, so
# `has_v = !is_mla()` is false and no V tensor is allocated.
_ARCH_INDEXER_K_ONLY = {"nemochonk", "mistral5"}

# `llama_hparams::indexer_kpool_row` -- how many head-size slots one cached
# k-pool row holds. A k-pool indexer caches the raw per-token key *and* the side
# tensors of its pool in the same row, so `llama_memory_hybrid_idx` and
# `llama_memory_idx_iswa` both set `n_embd_head_k_full` to
# `indexer_head_size * indexer_kpool_row` whenever `indexer_kpool > 0`, and by
# also faking an MLA cache allocate no V tensor beside it. `llama_hparams`
# defaults the row to 3 ("raw key | gate | pooled key", kept by glm5-next and
# hy_v4_flash); `qwen4exp.cpp` narrows it to 2 ("raw key | pooled key"). An arch
# that never enables pooling stores the raw key alone.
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
# `attention.indexer.is_full` ones are ever written or read. Hy4.1-Flash filters on
# `!is_swa(il) && is_indexer_full(il)` (a layer cannot be both), so only its
# sparse layers get a row.
_ARCH_INDEXER_FULL_ONLY = {"glm-dsa", "glm-loop", "hy_v4", "hy_v4_flash"}

# The GGUF key carrying that per-layer flag. Upstream reads
# `%s.attention.indexer.types`; the Hy4-preview converter writes
# `%s.attention.indexer.is_full`.
_INDEXER_FULL_KEYS = ("attention.indexer.is_full", "attention.indexer.types")

_INDEXER_FULL_TRUE = {"full", "1", "true", "yes"}

# Architectures whose bespoke cache never receives the KVarN params, so
# `-ctk kvarnN` silently stores the plain fallback type instead
# (`kv_cache_common.KVARN_FALLBACK`). llama-model.cpp branches to these caches
# before the `params.kvarn.type != DISABLED` test everything else goes through:
# `llama_kv_cache_dsa` (deepseek32 / glm-dsa / hyv4 / hy_v4) has no KVarN
# parameter at all, as does `glm-loop`'s `llama_kv_cache_dsa_iswa`,
# `llama_kv_cache_dsv4` passes `llama_kvarn_default_params()`
# (DISABLED) to its raw cache and nothing to its compressed ones, and
# `llama_memory_idx_iswa` takes only `type_k` / `type_v`. `deepseek41` shares the
# `LLM_ARCH_DEEPSEEK4` case in `create_memory`, and unlike dsa its 512/128 head
# dims would pass the KVarN head-dim test. `hy_v4_flash` is masked twice: its
# 576-dim latent fails the head-dim test too, and the arch does not exist in the
# KVarN fork at all. `ernie5_5` shares the DSV4 cache class (`_DSV4_HYBRID_FULL`).
_ARCH_NO_KVARN = {
    "deepseek32",
    "deepseek4",
    "deepseek41",
    "ernie5_5",
    "glm-dsa",
    "glm-loop",
    "hyv4",
    "hy_v4",
    "hy_v4_flash",
}

# Architectures that can only ever run an exact (f16 / bf16) KV cache: their graph
# asserts an unquantized K and aborts rather than falling back --
# `GGML_ASSERT(!ggml_is_quantized(k->type))` in
# `llama_model_ernie5_5::graph::build_mla_out`, hit while `sched_reserve()` builds
# the worst-case graph, before the first token. A lone `-ctk qN_0` never gets that
# far: `-ctv` keeps its own f16 default and `llama_init_from_model` refuses the
# mismatch first. Only the exact type is reported (`KV_EXACT_QUANTS`).
_ARCH_EXACT_KV = {"ernie5_5"}

# DeepSeek-V4 hybrids that keep their `compress_ratios == 0` blocks in a
# *full-context* cache. ERNIE 5.5 (`src/models/ernie5-5.cpp`, PR #31925) builds a
# `llama_kv_cache_dsv4` whose raw half is an iSWA pair: the base half holds the
# ratio-0 MLA layers at full context, the SWA half the ratio-128 HCA layers at a
# 128-token window, and `is_swa_impl[il]` comes straight from the ratio. Its
# loader accepts no ratio but 0 and 128.
#
# ModelKV cannot express both halves with one key/value dim pair, so each is sized
# separately:
#   * the base row is NOT `attention.key_length`, which here is only the MQA
#     projection's output (`kv_lora_rank + n_rot` = 576). The loader overwrites
#     `n_embd_head_k_full` with `kv_lora_rank + n_rot + indexer.key_length` (704):
#     the DSA indexer key is appended to the same row and read back as a tail
#     view. V is a view of the row's latent prefix, so `value_length` stays 0.
#   * the HCA layers cache 512-dim rows (`n_embd_head_k_swa`), not 704, so they
#     are reported entirely as compressed groups.
_DSV4_HYBRID_FULL = {"ernie5_5"}

# llama.cpp's default `-ub`, which the raw cache adds to its window when it sizes
# the SWA half: `GGML_PAD(min(n_ctx, n_swa + n_ubatch), 256)` rows per sequence.
_DSV4_RAW_WINDOW_UBATCH = 512

# DeepSeek-V4 compressed caches, mirroring llama-kv-cache-dsv4.cpp: the only two
# `attention.compress_ratios` values the loader accepts (0 = no compressed cache
# on that layer), the 256-cell padding every compressed cache gets, and each
# cache's compressor ring state. CSA layers additionally drive the
# lightning-indexer (LID) cache, at the indexer head dim.
_DSV4_CSA_RATIO = 4
_DSV4_HCA_RATIO = 128
_DSV4_COMP_PAD = 256
_DSV4_STATE_BPW = 32.0  # compressor state is f32 regardless of the cache quant


# KV-cache configurations reported on: (symmetric K/V cache quant, beellama
# --kv-tail-tokens). Bits-per-element come from kv_cache_common.BPW, which folds
# in each format's block/tile overhead. The tails pair each quant with the
# exact-tail size that makes it usable in practice: the lossier the body, the
# longer the f16 tail needed to hold recent tokens exactly. The plain ggml quants
# carry no tail; they are the tail-less reference each kvarn body is measured
# against.
#
# Read through `_kv_quants`, never directly: a model whose head dims KVarN cannot
# quantize gets the plain fallback types instead.
KV_QUANTS = (
    ("f16", 0),
    ("q8_0", 0),
    ("q5_0", 0),
    ("q4_0", 0),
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
    outside `kv_cache_common.KVARN_HEAD_DIMS` -- each `kvarnN` is *replaced* by
    the plain `qN_0` type the CLI pairs it with. Not merely relabelled as
    `_effective_quant` does: there the run starts and silently stores the
    fallback, whereas here llama-server refuses to start at all
    (`fail_if_unsupported`), so a kvarn row would size a run that cannot exist.
    The tails are unaffected -- `--kv-tail-tokens` is independent of KVarN.

    `KV_EXACT_QUANTS` alone for `_ARCH_EXACT_KV`, whose graph asserts an
    unquantized K. Deduplicated, because a fallback `kvarn5 -> q5_0` sizes the
    same allocation as the plain `q5_0` row.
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
    `qN_0` type the CLI pairs it with.
    """
    if arch in _ARCH_NO_KVARN:
        return KVARN_FALLBACK.get(quant, quant)
    return quant


def _kv_label_width(quants):
    """Width of the widest label in `quants`, so the byte columns line up."""
    return max(len(_kv_label(q, t)) for q, t in quants)


def _group_kv_heads(head_kv, layers):
    """KV heads per layer for a group of layer indices: the shared count when the
    group is uniform, else the group average -- exact either way, because only
    ``layers * kv_heads`` enters ModelKV's arithmetic."""
    if not layers:
        return 0
    counts = {head_kv[il] for il in layers}
    if len(counts) == 1:
        return counts.pop()
    return sum(head_kv[il] for il in layers) / len(layers)


# GLM-5.2's per-layer indexer flags, `glm-dsa.cpp`'s own
# `GLM_5_2_DEFAULT_INDEXER_TYPES`: layers 0, 1 and every fourth after own an
# indexer. The loader substitutes this table when the GGUF carries no
# `attention.indexer.types` (GLM-5.2's does not), and fills every layer before
# that when `context_length` is below 1M (GLM-5 / 5.1, all indexers full).
_GLM_5_2_DEFAULT_INDEXER_TYPES = (1, 1) + (1, 0, 0, 0) * 19
_GLM_FULL_INDEXER_CTX = 1048576


def _indexer_kpool(md, arch, n_layer):
    """The k-pool size `llama_hparams::indexer_kpool` ends up with, 0 if none.

    Most k-pool loaders read `attention.indexer.kpool` from the GGUF. `qwen4exp`
    derives it instead: QSA pools the indexer keys of blocks of `compress_ratio`
    cells, so `qwen4exp.cpp` sets `indexer_kpool` to its one shared
    `attention.compress_ratios` value, leaving 0 when no layer is compressed.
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
    and then the architecture's own default table applies, as in `glm-dsa.cpp`.
    """
    for key in _INDEXER_FULL_KEYS:
        vals = _norm_per_layer(md.get(f"{arch}.{key}"), n_layer)
        if vals:
            return [
                v in _INDEXER_FULL_TRUE if isinstance(v, str) else bool(v) for v in vals
            ]
    if arch not in ("glm-dsa", "glm-loop"):
        return None
    if (md.get(f"{arch}.context_length") or 0) < _GLM_FULL_INDEXER_CTX:
        return [True] * n_layer
    pattern = _GLM_5_2_DEFAULT_INDEXER_TYPES
    return [bool(pattern[il]) if il < len(pattern) else False for il in range(n_layer)]


class _Dsv4Hybrid(NamedTuple):
    """Layout of a `compress_ratios`-driven DeepSeek-V4 hybrid (`_DSV4_HYBRID_FULL`).

    ``full_dim`` is the row of the raw cache's base half, which holds every
    ``ratios == 0`` block at full context; ``swa_dim`` is the row of the
    ``ratios != 0`` blocks, at both their window and their compressed cache.
    Widths in elements, K-only.
    """

    ratios: list
    full_dim: int
    swa_dim: int
    window: int


def _dsv4_hybrid_layout(md, arch, n_layer, key_length):
    """The `_Dsv4Hybrid` the arch's loader ends up with, or None when the GGUF
    does not describe one -- the caller then falls back to the ordinary
    sliding-window path, which warns. Ratios the loader refuses are reported and
    carried anyway: saying so beats sizing nothing."""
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
        256)` rows, so context-independent at every context worth sizing;
      * `hca state` -- the compressor ring, `ratio` rows of two f32 tensors of
        `n_embd_state` per layer, which on this layout is the HCA width.

    There is no CSA cache and no separate lightning-indexer cache: the index key
    rides in the ratio-0 layers' row, already inside `hybrid.full_dim`.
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

      * `_ARCH_INDEXER_SIDE_CACHE` -- one extra full-context cache of one row per
        token, `head_count_kv` forced to 1 and the key head dim replaced by
        `attention.indexer.key_length`, at the run's K/V quant, no exact tail.
        K-only on the MLA architectures; on `qwen4exp` a V of `value_length` rides
        along. The layer count is every cached layer except on
        `_ARCH_INDEXER_FULL_ONLY`. A k-pool row is `_INDEXER_KPOOL_ROW_SLOTS`
        head-size slots wide, not one. `_ARCH_INDEXER_TOP_K_GATED` allocates none
        of it on a checkpoint that disables the indexer outright.
      * `deepseek4` -- three *compressed* caches plus compressor state
        (`_dsv4_compressed_groups`); the raw token cache is a 128-token window.
      * `deepseek41` -- shared compressed caches keyed by source layer, each row
        holding `[kv | index K]` (`_dsv41_compressed_groups`); the raw token cache
        is likewise a 128-token window.
      * `_DSV4_HYBRID_FULL` (`ernie5_5`) -- the compressed half only
        (`_dsv4_hybrid_groups`); its ratio-0 layers are ModelKV's full-attention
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
    # indexer at all: `indexer_top_k == 0` means no sparse attention. The key is
    # optional in those loaders and defaults to 0, so its absence means 0.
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
    # `_ARCH_INDEXER_FULL_ONLY` filters the indexer cache down to the layers that
    # own one; the rest allocate it on every cached layer whether or not the
    # graph ever touches it (hyv4, whose patched build passes no filter).
    n_idx = len(cached)
    if arch in _ARCH_INDEXER_FULL_ONLY:
        full = _indexer_full_flags(md, arch, n_main)
        if full:
            # `full` covers `n_layer()`, so an architecture that keeps its MTP
            # block in the main cache can index one past its end; the loader's
            # flag array is zeroed there, i.e. that block owns no indexer.
            n_idx = sum(1 for il in cached if il < len(full) and full[il])

    # A k-pool row holds the raw key plus the side tensors of the pool, folded by
    # `indexer_kpool_row`; every other side cache holds one head-size slot.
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
            # llama_kv_cache_dsa, `cache_idx_k_l*` of llama_memory_idx_iswa.
            "idx (k-pool)"
            if arch == "hy_v4_flash"
            else "idx (indexer)"
            if arch in ("qwen4exp", "nemochonk", "mistral5")
            else "lid (indexer)",
            n_idx,
            1,  # the doctored hparams fill n_head_kv_arr with 1
            indexer_dim * row_slots,
            # `has_v = !is_mla()` on the doctored hparams: zero for the MLA
            # architectures, for the K-only non-MLA hybrids above, and
            # `attention.value_length x 1` for qwen4exp.
            0 if arch in _ARCH_INDEXER_K_ONLY else value_length,
            ratio=1,
            per_seq=False,  # follows the main cache's kv_unified
        ),
    )


def _dsv4_compressed_groups(md, arch, head_kv, key_length, n_layer):
    """DeepSeek-V4's compressed cache groups, as a tuple of CompressedKV.

    DSV4's raw token cache is a 128-token sliding window. The history lives in
    three compressed caches that `llama_kv_cache_dsv4` allocates next to it, each
    a plain `llama_kv_cache` of `GGML_PAD(ceil(n_ctx / ratio), 256)` K-only cells
    per sequence:

      * CSA -- the `attention.compress_ratios == 4` layers, at the ordinary
        `n_embd_k_gqa` width (`attention.key_length` x `head_count_kv`);
      * HCA -- the `compress_ratios == 128` layers, same width;
      * LID -- the lightning indexer, on the *CSA* layers at the CSA ratio, but
        with `head_count_kv` forced to 1 and the head dim replaced by
        `attention.indexer.key_length`.

    Each also owns a fixed-size f32 compressor ring state, two tensors (kv and
    score) per layer: CSA and LID use `2 x ratio` rows of `2 x head_dim`, HCA
    `ratio` rows of `head_dim`.

    Returns () when the metadata does not describe the compressed layout, after
    warning -- the caller then reports the raw sliding-window cache alone, a
    drastic underestimate.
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
        # llama.cpp refuses to load these ("only supports compression ratios 0,
        # 4, and 128"), so they are sized but not trusted.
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

    CSA2 ("compressed sparse attention 2") inverts DeepSeek-V4's layout: instead
    of every compressed layer keeping its own cache, exactly the layers named in
    `attention.kv_source_layers` (the blocks that carry an `attn_compressor_kv`
    tensor) pool their attention into latents that *every* ratio-carrying layer
    then attends -- "layers sharing a ratio also share one compressed KV,
    produced by their source layer" (`inference/model.py`). A non-source layer
    with `compress_ratios[il] = 2` allocates nothing; it reads its source's cache.

    The lightning-indexer keys are not a second cache: the V4.1 branch of
    `llama_kv_cache_dsv4` fills the compressed caches' `n_head_kv_arr` with 1 and
    replaces their head dim with `n_embd_head_k + indexer_head_size` (512 + 128
    = 640), so **one row holds `[kv | index K]`**, K-only like everything else
    here (`dsv4_make_k_only`). The separate `kv_lid` cache and its `lid` ring are
    filtered out for V4.1 (`filter_lid` is V4-only), which matches the tensor
    table: `indexer.attn_k`/`indexer.k_norm` exist only on the KV-source layers.

    So the compressed history is one 640-wide cache per source layer, at that
    layer's own ratio and tail-less, padded like every other DSV4 compressed
    cache. Each ratio additionally owns a context-independent compressor ring --
    `kv_state` + `score_state`, `ratio` rows of `key_length` f32 per layer per
    sequence: the V4.1 branch sets both `csa_state_size` and HCA's `state_size`
    to the ratio, so the ratio-1 source gets a 1-row ring rather than none.

    Returns () with a warning when neither the metadata nor the tensors name a
    source -- the caller then reports the raw sliding-window cache alone, a
    drastic underestimate.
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

    # Which layers own a cache: `attention.kv_source_layers`, the list of layer
    # ids llama.cpp's loader reads into `hparams.dsv41_kv_src` -- not a per-layer
    # array, so deliberately not `_norm_per_layer`. A GGUF that leaves it out is
    # located from the tensor table, which marks the same layers with
    # `attn_compressor_kv`.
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
    (`head_count_kv` as an array), distinct key/value head dims, sliding-window
    attention and MLA. Layers whose `head_count_kv` is 0 -- the conv / recurrent
    blocks of a hybrid -- hold no KV cache and are counted in neither group.
    Layer counts stay physical except `glm-loop`, whose loader appends SWA-only
    cache slots for the repeated core: a uniform loop is expanded by ModelKV via
    `n_loops` (`_n_loops`), while GLM-5.4's different second-pass cache is not
    expressible as `n_loops` and its final slots are passed explicitly with
    `n_loops=1`. `tensors` feeds the source-layer detection of
    `_dsv41_compressed_groups`.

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
    # The last `nextn_predict_layers` blocks are NextN/MTP heads, past
    # `hparams.n_layer() = n_layer_all - n_layer_nextn` (llama-hparams.cpp). That
    # boundary does NOT keep them out of the attention cache in general:
    # `llama_kv_cache` loops over `n_layer_all` and only `_ARCH_MTP_NO_CACHE`
    # filters them out. It does bound the *recurrent* state, and `is_recr` /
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
    # and llama-kv-cache.cpp then allocates K only (`has_v = !is_mla`). For these
    # GGUFs `attention.key_length` is already kv_lora_rank + rope, and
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

    # GLM-5.4 (`glm-loop`): the second pass over the loop core gets its own SWA
    # cache slots appended past the physical blocks; the rest of the model's
    # cache (full MLA + LID) is not duplicated.
    glm_loop = _glm_loop_layout(md, arch, n_layer, n_main)

    # A hybrid's recurrent blocks cache nothing. Most GGUFs say so by zeroing
    # `head_count_kv`; the Qwen3.5/3.6 family ships a scalar `head_count_kv` plus
    # a stride, so fold that into the same per-layer form and let one rule ("kv
    # heads == 0 => no cache") drive everything downstream.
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
    if glm_loop is not None:
        # `glm-dsa.cpp` never calls `set_swa_pattern` for `glm-loop`: the
        # physical blocks stay full-attention and only the appended slots are
        # marked SWA.
        swa_flags = [False] * n_layer
    elif hybrid is not None:
        # The ratio says which layers are the sliding-window half of the raw
        # cache, and those get no token-rate group at all
        # (`_dsv4_hybrid_groups`), so neither the pattern table nor the head-dim
        # mismatch warning below applies to them.
        swa_flags = [bool(r) for r in hybrid.ratios]
    elif swa and arch not in _DSV4_HYBRID_FULL:
        # A hybrid of that family whose ratios could not be read is left out on
        # purpose: `_dsv4_hybrid_layout` has already warned in terms of what this
        # model really caches, and no `_ARCH_SWA_PATTERN` entry could follow a
        # layout driven by per-layer ratios. The GGUF pattern key overrides only
        # the period; the phase, and the period itself when the key is absent,
        # come from the arch's loader.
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
    # ModelKV's job (`n_loops`).
    cached = [il for il in range(n_layer) if head_kv[il]]
    swa_layers = [il for il in cached if swa_flags and swa_flags[il]]
    swa_set = set(swa_layers)
    full_layers = [il for il in cached if il not in swa_set]
    if hybrid is not None:
        # The hybrid's window half is one of its compressed groups; leaving it
        # here would charge it the full-context row width a second time.
        swa_layers = []
    # GLM-5.4's extra SWA cache layers are not physical blocks, but ModelKV's
    # sliding-window group is where they belong. Keep `n_loops` 1: the second
    # pass does not duplicate this model's full-attention or LID caches.
    if glm_loop is not None:
        n_swa_geo = glm_loop.extra_swa_layers
        swa_heads_geo = _group_kv_heads(head_kv, list(glm_loop.core_layers))
        swa_size_geo = glm_loop.swa_window
    else:
        n_swa_geo = len(swa_layers)
        swa_heads_geo = _group_kv_heads(head_kv, swa_layers)
        swa_size_geo = swa if swa_layers else 0

    # Side caches allocated *in addition* to the token cache above; `tensors` is
    # the fallback source locator for a deepseek41 whose GGUF omits
    # attention.kv_source_layers.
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
    # state buffer, allocated out of the same "context" pool as the KV cache.
    # `n_layer - cached` would not do: on an `_ARCH_MTP_NO_CACHE` arch an MTP
    # block is neither.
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
        sliding_window_layers=n_swa_geo,
        sliding_window_kv_heads=swa_heads_geo,
        sliding_window_size=swa_size_geo,
        key_dim=key_length,
        value_dim=value_length,
        n_loops=n_loops,
        compressed=compressed,
    )

    gqa = isinstance(n_head, int) and any(head_kv[il] < n_head for il in cached)
    attn_kind = "MLA" if is_mla else ("GQA" if gqa else "MHA")
    if n_swa_geo:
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
    # On the `compress_ratios` hybrid the rest of the model's layers are in the
    # compressed groups, not in `n_attn_layers`; the layout line says where.
    layout_extra = None
    if hybrid is not None:
        n_hca = sum(1 for r in hybrid.ratios if r)
        layout_extra = (
            f"{n_hca}x HCA at 1 compressed row per {_DSV4_HCA_RATIO} tok "
            f"({hybrid.swa_dim} dims) + a {hybrid.window}-token raw window"
        )
    # Layer counts for display come back out of the spec, so they carry the loop
    # expansion without this script ever multiplying anything.
    n_visits = n_blocks * n_loops - n_nextn
    if glm_loop is not None:
        n_visits += glm_loop.extra_swa_layers
    info = {
        "attn_kind": attn_kind,
        "loop": _loop_schedule(md),
        # `block_count` is already expanded for an aliased plan (`sensenova_loop`)
        # and has to be multiplied for a repeated-pass one (`nanbeige`); the MTP
        # head is never part of the trunk's pass. GLM-5.4's second pass adds the
        # extra SWA slots too.
        "n_visits": n_visits,
        "n_attn_layers": spec.full_attn_layers_all + spec.sliding_window_layers_all,
        "n_full_layers": spec.full_attn_layers_all,
        "n_swa_layers": spec.sliding_window_layers_all,
        "swa_window": swa_size_geo if n_swa_geo else None,
        "layout_extra": layout_extra,
        "n_blocks": n_blocks,
        "n_recr_layers": n_recr,
        # Only the MTP blocks kept out of the main cache are worth calling out.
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
    hparams are missing; no SWA awareness. `n_loops` > 1 scales the result for a
    looped transformer, whose tensors describe only one pass (`_n_loops`).
    Returns (spec, info); the geometry is empty if no KV tensors are found.

    MLA (`attn_kv_a_mqa` present) is checked FIRST: one compressed latent is
    cached per layer and llama.cpp allocates no V cache (`has_v = !is_mla`), and
    a hybrid MLA model (Kimi-K3) also carries attn_k/attn_v -- but on its
    linear-attention layers, which cache nothing.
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

    # Tensor shapes recover the per-model totals, not the `layers x heads x dim`
    # factorisation, so fold both into the dims of a single notional one-KV-head
    # layer: ModelKV only ever uses the product.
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
        # The one count the spec cannot supply: its layer field is the notional
        # 1 above, so `full_attn_layers_all` is just `n_loops`.
        "n_attn_layers": n_attn_layers * n_loops,
        "n_blocks": n_attn_layers,
        "n_loops": n_loops,
        "kv_width": spec.elems_per_token,
        "source": "tensors",
    }
    return spec, info


def estimate_context_vram(tensors, metadata, n_ctx=262144):
    """Educated guess of the non-weight VRAM llama.cpp needs.

    Returns (kv_by_quant, overhead_bytes, info_dict). `kv_by_quant` is
    {label: bytes}, keyed by `_kv_label`, one entry per `_kv_quants` pair; the
    bytes come from kv_cache_common.ModelKV for KV_N_PARALLEL sequences -- the
    same model the KLD report's "Context (MiB)" column uses. Overhead is the
    fixed CUDA context plus the logits/output buffer (n_vocab * 4 bytes for one
    decoded token); neither scales with context length or KV quantization.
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
    # llama.cpp's own formula, and the only source that knows which layers of a
    # hybrid hold a KV cache at all. Tensor shapes are the fallback.
    arch = metadata.get("general.architecture")
    result = _model_kv_from_metadata(metadata, tensors)
    if result is None:
        result = _model_kv_from_tensors(tensors, _n_loops(metadata))
    spec, info = result
    kv_quants = _kv_quants(spec, arch)
    info["kv_exact_only"] = arch in _ARCH_EXACT_KV
    quant_bpw = {q: resolve_bpw(_effective_quant(q, arch)) for q, _ in kv_quants}
    # A KVarN cache also allocates an f16 staging ring, which bpw cannot express;
    # `_effective_quant` decides, since an `_ARCH_NO_KVARN` run stores the plain
    # fallback type and allocates no ring.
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

    # Lightning-indexer key cache (MiniMax-M3 MSA, llama.cpp PR #24908):
    # block-sparse attention stores one extra key per token per indexer layer, a
    # single MQA head of `indexer.key_length` dims kept in f32 *alongside* the
    # full K/V cache (`n_embd_k_idx` in llama-kv-cache.cpp). Sparsity cuts compute,
    # not cache size, so this is purely additive. Only `_ARCH_INDEXER_KV`
    # architectures store their indexer keys this way.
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

    `llama_memory_recurrent` allocates `mem_size * (1 + n_rs_seq)` rows: a
    recurrent state cannot be rewound by replaying tokens, so rolling back a
    rejected draft needs a snapshot per draftable token. `n_rs_seq` is
    `--spec-draft-n-max` whenever `--spec-type` includes an MTP / EAGLE3 / DFlash
    draft, and 0 otherwise -- the rows below are the no-speculation figure.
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
    the full-attention layers alone. The clamp is already in the byte figures
    (`ModelKV._swa_tail`); what it costs is the meaning of the `tN` label.
    """
    tails = [t for _, t in _kv_quants(spec) if t]
    window = min(n_ctx, spec.sliding_window_size) if spec.sliding_window_layers else 0
    if not tails or not window or max(tails) <= window:
        return []
    return [f"  note: the tail is clamped to {window} tokens on SWA layers"]


def _kv_cache_breakdown(info, kv_by_quant):
    """Human-readable, line-by-line derivation of the KV-cache figure from `info`
    and `kv_by_quant`, as a list of indented lines for stderr: the elems
    (quant-independent) derivation once, then bytes per quant, split per layer
    group when the model has more than one."""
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
            # Either shape gives every visit a cache layer of its own, so the
            # cache is sized on the visits, not on the blocks the file stores.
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
            # window above does not. The row derivation comes out of ModelKV.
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
                # The tensor path recovers no per-layer factorisation, so its
                # notional 1 layer x 1 head would only mislead.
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
    points_by_name = {}  # full GGUF name -> CSV n_points, for the summary
    gguf_headers = []
    gguf_sources = []  # (file URL, header) for side-tensor Range reads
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
        gguf_sources.append((url, hdr))

    tensor_sources = {}
    for url, hdr in gguf_sources:
        for ts in hdr.sizes():
            tensor_sources.setdefault(ts.name, (url, hdr, ts))
    codecs = trellis_codec_rows(tensor_sources, headers, quiet=args.quiet)
    if codecs and not args.quiet:
        sys.stderr.write(
            textwrap.fill(
                "note: trellis code streams are stored under stock integer types; "
                "their `quant`, `geometry`, `bytes_per_point` and `bits_per_weight` "
                "come from the file's side-band descriptors, not the ggml type id.",
                width=88,
                initial_indent="  ",
                subsequent_indent=" " * 8,
            )
            + "\n"
        )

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
            row = build_row(ts, codecs.get(ts.name))
            rows.append(row)
            points_by_name[ts.name] = row[3]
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
    # and dense FFN fire on every token and belong in VRAM. Lazily-read tensors
    # get a fourth class, since they are on disk but never *resident* weights
    # (`gguf_common.ARCH_LAZY_TENSORS`).
    exps = vexps = shexp = ffn = other = 0
    lazy_total = 0
    # Points per bucket, alongside the bytes: a byte total is only a
    # bits-per-weight figure when divided by the weights it covers. A row with no
    # settled size is in neither total; a tensor with an empty shape contributes
    # bytes but no points.
    pts = {"exps": 0, "vexps": 0, "shexp": 0, "ffn": 0, "other": 0, "lazy": 0}
    # A looped transformer executes its looped layers more than once per token
    # (`_loop_schedule`), so the weights a token traverses are more than the set
    # that must be resident. The always-on part of the loop region is summed here
    # and multiplied by the extra passes below; routed experts are charged their
    # activated share in the `all_tensors` pass instead.
    loop = _loop_schedule(metadata)
    loop_bytes = loop_pts = 0
    for r in rows:
        if not isinstance(r[6], int):
            continue
        n_points = r[3]
        parts = r[1].split(".")
        base = parts[0]
        # `blk.N.` is stripped from r[1], and the lazy names too, so the bare
        # names match directly.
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
        """Weight-class line: bytes in GiB and GB, the billions of parameters
        those bytes cover, then the bits per weight they imply over `points`,
        then any note. The bpw is the class's own `bytes * 8 / points`, which is
        what a quant name is quoted at and what includes ik-llama's per-row
        scale overhead. On a looped model the parameters of the extra passes
        are counted with the bytes they re-traverse, not as resident weights."""
        bpw = f"{nbytes * 8 / points:.2f} bpw" if points else ""
        params = f"{points / 1e9:8.1f} B" if points else ""
        line = (
            f"  {label:<32}: {nbytes / gib:8.2f} GiB  {nbytes / gb:8.2f} GB  "
            f"{params:>10}  {bpw:>10}"
        )
        return f"{line}  {note}\n" if note else f"{line}".rstrip() + "\n"

    # Size of the routed experts actually activated per token: top-k of the
    # routed experts fire (expert_used_count of expert_count), so only that
    # fraction of each *_exps tensor is touched. This is NOT "active parameters",
    # which also counts dense/shared/attn weights.
    arch = metadata.get("general.architecture")
    used = metadata.get(f"{arch}.expert_used_count") if arch else None
    n_experts = metadata.get(f"{arch}.expert_count") if arch else None
    # MoVA routes the V projection over its own expert pool with its own top-k;
    # charging it the FFN router's k overstates it.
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
        # Routed experts are the last axis of a normal tensor; a coded stream is
        # flat, so use the architecture's own count there.
        n_expert = (v_experts if is_value else n_experts) or dims[-1]
        if not nb or not n_expert:
            continue
        u = used_k
        if isinstance(used_k, list):  # per-layer top-k
            m = _BLK.match(name)
            if not m or int(m.group(1)) >= len(used_k):
                continue
            u = used_k[int(m.group(1))]
        n_points = points_by_name.get(name, math.prod(dims))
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
    # The second and later passes of a looped block traverse the same bytes
    # again, so they add to the per-token figure without adding a byte to the
    # resident one. `loop` is (start, end, count, n_physical).
    loop_note = ""
    loop_extra = loop_extra_pts = 0
    if loop:
        loop_extra = (loop_bytes + loop_act) * (loop[2] - 1)
        loop_extra_pts = (loop_pts + loop_act_pts) * (loop[2] - 1)
        loop_note = f"({loop[1] - loop[0]}/{loop[3]} layers loop {loop[2]}x)"
    # What a token actually touches: the routed experts its routers fire (the FFN
    # pool and, on a MoVA model, the value-expert pool), every tensor that fires
    # on every token, and the extra passes of a looped block. Known only when the
    # GGUF carries the router's top-k, or declares a loop. The lazily-read n-gram
    # table is in neither figure: it is not resident, and its per-token cost is a
    # handful of gathered rows, not a share of its bytes.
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

    # Educated guess of non-weight VRAM (KV cache + fixed scratch/overhead). It
    # needs shapes and type ids only -- never byte sizes.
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
        # the number of weight blocks the file stores.
        if info.get("loop") and info["loop"][3] != info["n_visits"]:
            layout += (
                f" (looped: {info['loop'][3]} physical layers -> "
                f"{info['n_visits']} block visits)"
            )
        # `6x full` alone would leave the rest of the blocks unaccounted for: on
        # the `compress_ratios` hybrid they cache compressed rows, not token rows.
        if info.get("layout_extra"):
            layout += ", " + info["layout_extra"]
        sys.stderr.write(
            f"\ncontext/scratch VRAM estimate (rough, KV cache by quant type):\n"
            f"  attention layout: {layout}\n"
            f"  KV cache @ {n_ctx // 1024}k tokens:\n"
        )
        # Per-quant headline, padded so the GiB/GB columns line up. `tN` is the
        # beellama --kv-tail-tokens the quant is paired with (`_kv_quants`). Where
        # a run cannot get the KVarN cache it asked for, the row labels say so.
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
