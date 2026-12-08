"""Shared llama-perplexity command-line and log handling.

Used by ``perplexity.py`` (the sweeper, in the ``llamacpp-*`` environments) and
``perplexity-report.py`` (the report, in ``pytools``); the two share no
third-party dependency, so this is stdlib only.

The sweeper writes the log and the report reads it back, so both must agree on
which run is which.  A command line is compared after canonicalisation: the
sweeper emits the long spelling of every flag, but ``common:`` and older logs
carry short ones (``-ctk`` / ``--cache-type-k``, ``-hf`` / ``-hfr`` /
``--hf-repo``).  Canonicalising here is what lets a sweep resume against such a
log instead of starting over.
"""

from __future__ import annotations

import pathlib
import re
import shlex
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

# Canonical (long, dash-free) name -> the short spellings llama.cpp also accepts
# for it.  Only the flags this project passes are listed; an unlisted flag
# canonicalises to itself.  The dash count is not derivable from the name
# (`-cmoe` is single-dash, `--ppl` is double), hence the table.
_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "hf-repo": ("hf", "hfr"),
    "hf-file": ("hff",),
    "model": ("m",),
    "cache-type-k": ("ctk",),
    "cache-type-v": ("ctv",),
    "ctx-size": ("c",),
    "file": ("f",),
    "flash-attn": ("fa",),
    "n-gpu-layers": ("ngl", "gpu-layers"),
    "batch-size": ("b",),
    "ubatch-size": ("ub",),
    "threads": ("t",),
    "parallel": ("np",),
    "cpu-moe": ("cmoe",),
    "n-cpu-moe": ("ncmoe",),
    "override-tensor": ("ot",),
    "split-mode": ("sm",),
    "main-gpu": ("mg",),
    "tensor-split": ("ts",),
    "device": ("dev",),
    "seed": ("s",),
    "prompt": ("p",),
    "threads-batch": ("tb",),
    "cpu-mask": ("C",),
    "cpu-range": ("Cr",),
    "cpu-mask-batch": ("Cb",),
    "cpu-range-batch": ("Crb",),
    "kv-offload": ("kvo",),
    "no-kv-offload": ("nkvo",),
    "no-repack": ("nr",),
    "direct-io": ("dio",),
    "no-direct-io": ("ndio",),
    "load-mode": ("lm",),
    "lazy-mode": ("lzm",),
    "prefetch-weights": ("pw",),
    # `-fit` and `--fit` strip to the same bare name.
    "fit-target": ("fitt",),
    "fit-ctx": ("fitc",),
    "hf-token": ("hft",),
    "verbose": ("v", "log-verbose"),
    "verbosity": ("lv", "log-verbosity"),
}
ALIASES: dict[str, str] = {
    short: long for long, shorts in _ALIAS_GROUPS.items() for short in (long, *shorts)
}

#: Flags that identify the model to load, in precedence order.  ``--hf-file``
#: comes last: it names the file inside the repo, the only way to reach a quant
#: whose tag llama.cpp resolves to a sibling, but it modifies ``--hf-repo``
#: rather than replacing it.
MODEL_KEYS = ("hf-repo", "model", "hf-file")
#: Flags that describe the KV cache.
KV_KEYS = ("cache-type-k", "cache-type-v", "kv-tail-tokens")
#: KLD plumbing, absent from the logits-dump run by construction, so never part
#: of a run's identity nor of its label.
KLD_KEYS = ("kl-divergence", "kl-divergence-base")
#: Options that touch neither the logits nor the clock, and so take no part in a
#: run's identity, its label, or the report's "Common Parameters" block:
#: ``--offline`` only forbids a download, ``--hf-token`` only authenticates one
#: (and has no business being echoed into a report), and the rest is logging.
NEUTRAL_KEYS = frozenset(
    {
        "offline",
        "hf-token",
        "log-disable",
        "log-file",
        "log-colors",
        "log-prefix",
        "no-log-prefix",
        "log-timestamps",
        "no-log-timestamps",
        "verbose",
        "verbosity",
        "perf",
        "no-perf",
    }
)

#: Options that steer *where* and *how* the work runs -- device placement,
#: offload, threading, model loading, and beellama's ``--fit`` autotuner.  They
#: change how fast a run is, never the distribution it measures, so they take no
#: part in a run's identity or label: a sweep resumed after the offload policy
#: changed skips the runs it already has.  Delete a run's block from the log to
#: force it to run again.  Unlike :data:`NEUTRAL_KEYS` they do survive into the
#: report's "Common Parameters" block, where a shared ``-ngl 99`` makes the
#: speed chart interpretable.  Both polarities of a ``--x`` / ``--no-x`` pair are
#: listed, since :func:`canon` keeps them apart.
PLACEMENT_KEYS = frozenset(
    {
        # Threading and CPU affinity
        "threads",
        "threads-batch",
        "cpu-mask",
        "cpu-mask-batch",
        "cpu-range",
        "cpu-range-batch",
        "cpu-strict",
        "cpu-strict-batch",
        "poll",
        "poll-batch",
        "prio",
        "prio-batch",
        "numa",
        # Device placement and offload
        "n-gpu-layers",
        "device",
        "split-mode",
        "tensor-split",
        "main-gpu",
        "override-tensor",
        "cpu-moe",
        "n-cpu-moe",
        "kv-offload",
        "no-kv-offload",
        "op-offload",
        "no-op-offload",
        "no-host",
        "rpc",
        "prefetch-weights",
        "repack",
        "no-repack",
        # Model loading
        "load-mode",
        "lazy-mode",
        "mlock",
        "mmap",
        "no-mmap",
        "direct-io",
        "no-direct-io",
        "check-tensors",
        "warmup",
        "no-warmup",
        # beellama's fit autotuner: everything a KLD sweep compares against the
        # dump is pinned in `common:`, so all it can move is the offload split.
        "fit",
        "fit-target",
        "fit-ctx",
    }
)

#: Every key excluded from a run's identity and from its label.
IGNORED_KEYS = frozenset(KLD_KEYS) | NEUTRAL_KEYS | PLACEMENT_KEYS

# A token is a flag if it starts with a dash followed by a letter, so negative
# numbers (``--seed -1``) are values and no per-flag arity table is needed.
_FLAG_RE = re.compile(r"^--?[A-Za-z]")


def canon(flag: str) -> str:
    """Canonical dash-free name of a CLI flag: ``-ctk`` -> ``cache-type-k``."""
    bare = flag.lstrip("-")
    return ALIASES.get(bare, bare)


# A port of `find_best_model` / `get_split_files` / `gguf_filename_is_model` in
# llama.cpp's `common/download.cpp`.  A tag is not matched on token boundaries
# and does not select every file it appears in; for a repo publishing mixed
# quants (`Qwen3.8-27B-AD-Q5_K_M-Q4_K_M.gguf` next to `-Q5_K_M.gguf`) a boundary
# test claims two models for one run and the report sums them into a model twice
# its real size.

#: What llama.cpp never treats as a model file, whatever the tag says:
#: sidecars and metadata shipped in the same repo (`gguf_filename_is_model`).
_NOT_A_MODEL = ("mmproj", "imatrix", "mtp-", "eagle3-", "dflash-", "dspark-")

#: Split-GGUF suffix on the stem, e.g. `model-00002-of-00003` (`re_split`).
_SPLIT_RE = re.compile(r"^(.+)-(\d{5})-of-(\d{5})$", re.IGNORECASE)

#: The tags llama.cpp tries, in order, for an `-hf <repo>` carrying none.
_DEFAULT_TAGS = ("Q4_K_M", "Q8_0")

#: `.../snapshots/<commit>` prefix of a Hugging Face cache path, if it has one.
_SNAPSHOT_RE = re.compile(r"^(.*[\\/]snapshots[\\/][^\\/]+)[\\/]")

#: Last path component, whatever separator the machine that wrote the log used.
_BASENAME_RE = re.compile(r"[^\\/]*$")


def _is_model_gguf(path: str) -> bool:
    """Whether llama.cpp would consider *path* a candidate model file."""
    name = _BASENAME_RE.search(path).group()
    return path.endswith(".gguf") and not any(s in name for s in _NOT_A_MODEL)


def _split_info(path: str) -> tuple[str, int, int]:
    """``(prefix, index, count)`` of a GGUF; ``(stem, 1, 1)`` when unsplit."""
    stem = path.removesuffix(".gguf")
    if m := _SPLIT_RE.match(stem):
        return m.group(1), int(m.group(2)), int(m.group(3))
    return stem, 1, 1


def _find_best_model(models: list[str], tag: str) -> str | None:
    """The first file of *models* that ``:tag`` resolves to, or None.

    No left boundary and no fallback: listing order decides between siblings, so
    ``:Q5_K_M`` lands on ``…-Q5_K_M-Q4_K_M.gguf`` before the ``…-Q5_K_M.gguf``
    next to it.
    """
    for candidate in (tag,) if tag else _DEFAULT_TAGS:
        pattern = re.compile(re.escape(candidate) + "[.-]", re.IGNORECASE)
        for path in models:
            if pattern.search(path) and _split_info(path)[1] == 1:
                return path
    # An unmatched tag is an error in llama.cpp, not a fallback: it would load
    # some other quant than the one the sweep asked for.
    if tag:
        return None
    return next((p for p in models if _split_info(p)[1] == 1), None)


def select_model_files(paths: Iterable[str], tag: str) -> list[str]:
    """The files ``-hf <repo>:<tag>`` loads, out of the GGUFs in *paths*.

    One model per Hugging Face cache snapshot -- a repo cached at two commits
    yields two answers -- never a sidecar, never every path the tag appears in.
    An empty *tag* takes llama.cpp's default (``Q4_K_M``, ``Q8_0``, first file).
    """
    groups: dict[str, list[str]] = {}
    for path in paths:
        m = _SNAPSHOT_RE.match(path)
        groups.setdefault(m.group(1) if m else "", []).append(path)

    out: list[str] = []
    for group in groups.values():
        models = [p for p in group if _is_model_gguf(p)]
        if (best := _find_best_model(models, tag)) is not None:
            out.extend(split_shards(models, best))
    return out


def split_shards(paths: Iterable[str], model: str) -> list[str]:
    """*model* plus the rest of its split, out of *paths* (``get_split_files``):
    a run that loads any shard loads them all, so ``--hf-file`` naming shard 1 is
    the same measurement as the tag that resolves to it."""
    prefix, _, count = _split_info(model)
    if count <= 1:
        return [model]
    return [
        p for p in paths if (info := _split_info(p))[0] == prefix and info[2] == count
    ]


def iter_cmd_options(cmd: str) -> Iterator[tuple[str, str | bool, list[str]]]:
    """Every option of a command line as ``(canonical key, value, raw tokens)``.

    A flag that takes no value yields ``True``; the raw tokens let a caller echo
    the command back in its original spelling.
    """
    tokens = shlex.split(cmd)
    i = 0
    while i < len(tokens):
        if not _FLAG_RE.match(tokens[i]):
            i += 1  # executable name or stray positional
            continue
        key = canon(tokens[i])
        if i + 1 < len(tokens) and not _FLAG_RE.match(tokens[i + 1]):
            yield key, tokens[i + 1], tokens[i : i + 2]
            i += 2
        else:
            yield key, True, tokens[i : i + 1]
            i += 1


def parse_cmd_args(cmd: str) -> dict[str, str | bool]:
    """Canonical ``{key: value}`` view of a llama-perplexity command line; a
    repeated flag keeps its last value, as in llama.cpp, so a combo's
    ``--hf-repo`` overrides an ``-hf`` left in ``common:``."""
    return {key: value for key, value, _ in iter_cmd_options(cmd)}


def cmd_signature(cmd: str) -> frozenset[tuple[str, str | bool]]:
    """Identity of a run: its canonical ``(key, value)`` pairs, order-insensitive,
    minus everything in :data:`IGNORED_KEYS` -- so the logits-dump run and its
    ``--kl-divergence`` rerun share a signature."""
    args = parse_cmd_args(cmd)
    return frozenset((k, v) for k, v in args.items() if k not in IGNORED_KEYS)


def has_kld(cmd: str) -> bool:
    """Whether *cmd* measures KL divergence (as opposed to writing the dump)."""
    return parse_cmd_args(cmd).get("kl-divergence") is True


# A completed run ends with a 30+ dash separator; an aborted one ends with an
# `--- ABORTED ... ---` marker and is followed, inside the same section, by the
# next run's provenance.  Hence the two-level split.
SEPARATOR = "-" * 30
"""Line closing off a run's block in the log; the section delimiter."""

_SECTION_RE = re.compile(r"^-{30,}", re.MULTILINE)
_ABORTED_RE = re.compile(r"^-{3} ABORTED .+ -{3}$", re.MULTILINE)
_CMD_RE = re.compile(r"^\s*(llama-perplexity\s+.*)$")
_LABEL_RE = re.compile(r"^#\s*LABEL:\s*(.*)$")
# The `#` comments a run's block opens with, which mark where the next block
# starts when two of them share a section (see `_run_spans`).
_BLOCK_HEAD_RE = re.compile(r"^#\s*(?:llama-perplexity|model|LABEL)\b")
# `# model: <path> size=<n> [lazy=<n>] mtime=... sha256/<n>B=...`, as written by
# perplexity.py's file_provenance().  Lines with no `size=` (unresolved model)
# are skipped; `lazy=` is absent from older logs, so it defaults to 0.
_MODEL_PROV_RE = re.compile(
    r"^#\s*model:\s*(?P<path>.+?)\s+size=(?P<size>\d+)\b"
    r"(?:\s+lazy=(?P<lazy>\d+)\b)?"
)


@dataclass(frozen=True)
class ModelFile:
    """One model shard as recorded in a ``# model:`` provenance line."""

    path: str
    size: int
    lazy: int = 0
    """Bytes of ``size`` that llama.cpp reads from disk on demand rather than
    keeping resident -- a tensor the arch marks ``TENSOR_READ_LAZY``
    (``gguf_common.ARCH_LAZY_TENSORS``). 0 when the shard holds none."""

    @property
    def resident(self) -> int:
        """Bytes of this shard that end up in the resident weights.

        Floored at 0, which is not a repair: a ``lazy=`` above its own ``size=``
        means the line is wrong, so a caller summing these must check
        :attr:`lazy_overflow`.
        """
        return max(0, self.size - self.lazy)

    @property
    def lazy_overflow(self) -> bool:
        """Whether ``lazy=`` exceeds ``size=``, i.e. the line cannot be trusted."""
        return self.lazy > self.size


@dataclass
class LogRun:
    """One llama-perplexity invocation as recorded in the log."""

    cmd: str
    """The full command line, verbatim."""
    lines: list[str]
    """Every line of the run's block: comments, the command, its output."""
    aborted: bool = False
    """True if the block ends in an ``--- ABORTED ... ---`` marker."""
    label: str = ""
    """Override from the ``# LABEL: ...`` comment; empty when absent."""
    weight_files: dict[str, ModelFile] = field(default_factory=dict)
    """The shards the run loaded, keyed by file name (see :func:`iter_runs`)."""

    @property
    def args(self) -> dict[str, str | bool]:
        return parse_cmd_args(self.cmd)

    @property
    def signature(self) -> frozenset[tuple[str, str | bool]]:
        return cmd_signature(self.cmd)

    @property
    def has_kld(self) -> bool:
        return has_kld(self.cmd)


def _is_run_cmd(line: str) -> str:
    """The command *line* records, or ``""`` if it is not a run's command; a bare
    ``llama-perplexity --version`` (how older logs record the binary version) is
    not a run."""
    if not (m := _CMD_RE.match(line)):
        return ""
    cmd = m.group(1).strip()
    return "" if set(parse_cmd_args(cmd)) == {"version"} else cmd


def _run_spans(lines: list[str]) -> list[tuple[int, int]]:
    """Index ranges of the runs recorded in one section's *lines*.

    `run_llama_perplexity` closes a block only after the child exits, so a sweep
    killed mid-run leaves its block open and the next invocation appends into the
    same section.  A second command line is therefore a second run: taking only
    the first loses a *completed* measurement and files it under the killed run's
    flags.

    A block opens with its `#` provenance comments, so the boundary is the start
    of the comment block heading the second command, or the command itself.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    seen_cmd = False
    # Start of the run of `#` comments ending at the current line, if any.
    comments: int | None = None
    for i, line in enumerate(lines):
        if _BLOCK_HEAD_RE.match(line):
            if comments is None:
                comments = i
            continue
        if _is_run_cmd(line):
            if seen_cmd:
                boundary = i if comments is None else comments
                spans.append((start, boundary))
                start = boundary
            seen_cmd = True
        comments = None
    spans.append((start, len(lines)))
    return spans


def _block_weights(lines: list[str]) -> dict[str, ModelFile]:
    """The shards named by the **last** ``# model:`` block of *lines*.

    A run that downloaded its model carries two blocks, and only the second
    describes what it loaded.  Shards are keyed by **file name**, so one shard
    reachable through two cache snapshots is counted once.
    """
    weights: dict[str, ModelFile] = {}
    block: dict[str, ModelFile] | None = None
    for line in lines:
        if m := _MODEL_PROV_RE.match(line):
            if block is None:
                block = weights = {}
            path = m.group("path")
            name = _BASENAME_RE.search(path).group()
            block[name] = ModelFile(
                path, int(m.group("size")), int(m.group("lazy") or 0)
            )
        else:
            block = None  # any other line ends the provenance block
    return weights


def iter_runs(text: str) -> Iterator[LogRun]:
    """Every llama-perplexity run recorded in *text*, in log order."""
    for section in _SECTION_RE.split(text):
        chunks = _ABORTED_RE.split(section)
        for i, chunk in enumerate(chunks):
            lines = chunk.strip().split("\n")
            spans = _run_spans(lines)
            for j, (start, stop) in enumerate(spans):
                block = lines[start:stop]
                cmd = next(filter(None, map(_is_run_cmd, block)), "")
                if not cmd:
                    continue
                labels = [
                    m.group(1).strip() for line in block if (m := _LABEL_RE.match(line))
                ]
                yield LogRun(
                    cmd=cmd,
                    lines=block,
                    # An ABORTED marker follows every chunk but the last and
                    # describes the run it directly follows -- the chunk's last.
                    # Any earlier run in the chunk was killed, not ETA-aborted.
                    aborted=i < len(chunks) - 1 and j == len(spans) - 1,
                    label=labels[-1] if labels else "",
                    weight_files=_block_weights(block),
                )


# Enough of the log's tail to find its last non-blank line.
_SEAL_TAIL_BYTES = 8192


def seal_log(logfile: pathlib.Path) -> None:
    """Close off a block in *logfile* left dangling by a sweep killed mid-run.

    `iter_runs` splits such a section back apart, but only the writer can keep
    the log's one-section-per-run invariant for every other reader (`grep`, an
    older checkout of this script).  Called before appending, so it also repairs
    a log a previous version left broken.
    """
    try:
        size = logfile.stat().st_size
    except OSError:
        return  # no log yet
    if not size:
        return
    with open(logfile, "rb") as f:
        f.seek(max(0, size - _SEAL_TAIL_BYTES))
        tail = f.read().decode("utf-8", "replace")
    last = next((ln for ln in reversed(tail.splitlines()) if ln.strip()), "")
    closed = _SECTION_RE.match(last) or _ABORTED_RE.match(last)
    if tail.endswith("\n") and closed:
        return
    with open(logfile, "a") as f:
        if not tail.endswith("\n"):
            # The child's last write had no trailing newline, so the caller's
            # first comment would be glued onto the end of it.
            f.write("\n")
        if not closed:
            f.write(SEPARATOR + "\n")
