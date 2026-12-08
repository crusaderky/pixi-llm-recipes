#!/usr/bin/env python3
"""Run llama-perplexity with KLD over a cross-product of arbitrary CLI options.

The YAML config holds a `common:` command prefix, a `baseline:` combo that
creates the logits dump, and a `cross-product:` of lists of option dicts
expanded into every union of one dict per list.  The dicts hold *arbitrary*
llama-perplexity options, so one sweep can vary the KV cache
(`cache-type-k`/`cache-type-v`/`kv-tail-tokens`), the model (`hf-repo`), or
both.

The baseline runs twice: without --kl-divergence to write the logits file, then
with it against its own logits to measure the KLD / top-1 noise floor and the
reference speed.  Output streams to the log in real time; non-baseline runs
whose ETA exceeds max_eta_factor * baseline ETA are aborted.  Each run is
preceded by `#` provenance -- the binary version and the size / mtime / header
hash of each shard -- because a rebuild or a re-uploaded quant under a multi-day
sweep shows up only as an unexplained KLD offset against the stale dump.

Usage:
    pixi r perplexity -c perplexity.yaml [-o perplexity.log] [--dry-run]

Config YAML example:
    common: >
        llama-perplexity --kl-divergence-base /tmp/logits.dat
        --ctx-size 512 -f sample-data/wiki.test.raw
        -fa on -ngl 99

    # Every union of one dict per list, i.e. 2 x 2 = 4 runs here.
    cross-product:
      - - {hf-repo: unsloth/gemma-4-E2B-it-GGUF:UD-Q4_K_XL}
        - {hf-repo: unsloth/gemma-4-E2B-it-GGUF:UD-Q8_K_XL}
      - - {cache-type-k: q8_0, cache-type-v: q8_0}
        - {cache-type-k: kvarn4, cache-type-v: kvarn4, kv-tail-tokens: 1024}

    # Baseline combo that creates the logits dump (no --kl-divergence). Mandatory.
    baseline: {cache-type-k: f16, cache-type-v: f16}

    # Optional: extra combos beyond the cross-product.
    include:
      - {cache-type-k: f16, cache-type-v: q8_0}

    # Optional: drop every combo that matches all the keys listed here.
    exclude:
      - {cache-type-k: q4_0}

    # Abort non-baseline runs whose ETA > baseline_eta * max_eta_factor.
    max_eta_factor: 4.0

Option keys are llama.cpp flag names without the leading dashes, emitted as
`--<key> <value>`; the short spellings are accepted and rewritten.  `label:` is
the exception: it is logged as a `# LABEL: ...` comment instead of passed to
llama-perplexity, and overrides the report's label for that run.

Keys must not collide across the lists of one cross-product (`label:` excepted:
those join with `|` in list order).  Dropped automatically: asymmetric KVarN, a
non-zero tail on an exact f16/f16 cache, a value cache finer than the key cache.
`include` entries are exempt from those three but not from `exclude`.

A run already in the log is skipped, ignoring every option in
`perplexity_common.PLACEMENT_KEYS` (`-ngl`, `--fit-target`, `--device`, ...),
which steers where the work runs rather than what it measures.  Delete a run's
block from the log to force it to run again.
"""

from __future__ import annotations

import argparse
import datetime
import functools
import hashlib
import itertools
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import urllib.request
from typing import Any

import yaml
from gguf_common import lazy_tensor_names, read_header
from kv_cache_common import BPW
from perplexity_common import (
    IGNORED_KEYS,
    KLD_KEYS,
    MODEL_KEYS,
    SEPARATOR,
    canon,
    cmd_signature,
    iter_runs,
    parse_cmd_args,
    seal_log,
    select_model_files,
    split_shards,
)
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# Bytes hashed from the head of each model shard for provenance.  The GGUF
# header and all metadata live at the start of shard 1, where a silently swapped
# model shows up; hashing tens of GiB of weights is not needed.
HASH_BYTES = 1 << 20

# ETA from a progress line.  Baseline runs emit "perplexity:", KLD runs
# "kl_divergence:".  Captures everything after "ETA ", e.g. "6 hours 17.00
# minutes".
ETA_RE = re.compile(
    r"(?:perplexity|kl_divergence):\s+[\d.]+\s+seconds per pass\s+-\s+ETA\s+(.+)"
)

# Individual duration components inside an ETA string.
_ETA_PART_RE = re.compile(r"([\d.]+)\s*(hours?|minutes?|seconds?)")

# The one option key that never reaches llama-perplexity.
LABEL_KEY = "label"

# Options every run of a sweep must agree on: they fix the contents of the single
# --kl-divergence-base dump every run is compared against.  They belong in
# `common:`.
INVARIANT_KEYS = frozenset({"file", "ctx-size", "chunks", "kl-divergence-base"})


# A llama.cpp option name, dashes stripped: no spaces, no `=`, no surprises.
_OPTION_NAME_RE = re.compile(r"^[A-Za-z0-9][\w.-]*$")


class ConfigError(ValueError):
    """The YAML config is wrong; reported as a message, not a traceback."""


def is_kvarn(quant: str) -> bool:
    return quant.startswith("kvarn")


# Cache types most to least precise, from the shared bpw table so the two cannot
# drift apart.  Used to drop combos whose value cache is finer than the key
# cache; types absent from BPW are never dropped.
QUANT_PRECISION = sorted(BPW, key=BPW.__getitem__, reverse=True)
_PRECISION_RANK = {q: i for i, q in enumerate(QUANT_PRECISION)}

# A combo option value: a string to pass after the flag, or True for a flag that
# takes none (False means "omit the flag entirely").
Value = str | bool


def _fmt_value(v: Any) -> Value:
    """Normalise a YAML option value: booleans stay booleans (a bare flag, or no
    flag at all), everything else becomes the string the CLI carries -- which is
    also what makes an `exclude:` entry of `1024` match a logged `1024`."""
    if isinstance(v, bool):
        return v
    if v is None:
        return True
    return str(v)


class Combo:
    """One sweep point: the CLI options that distinguish it from the others.

    ``label`` is held apart: it is logged as a comment rather than passed to
    llama-perplexity.  Two combos differing only by label, or only by an option
    in :data:`~perplexity_common.IGNORED_KEYS`, are the same run.
    """

    __slots__ = ("args", "label")

    def __init__(self, args: dict[str, Value], label: str = "") -> None:
        self.args = args
        self.label = label

    @classmethod
    def from_yaml(cls, d: dict[str, Any], where: str) -> Combo:
        args: dict[str, Value] = {}
        label = ""
        for key, value in d.items():
            if not _OPTION_NAME_RE.match(canon(str(key))):
                # `{a: 1, b = 2}` is a YAML flow mapping whose second entry is the
                # key "b = 2" with no value, which would reach llama-perplexity as
                # three tokens.
                raise ConfigError(
                    f"{where}: {key!r} is not an option name"
                    + (
                        " -- write `key: value`, not `key = value`"
                        if "=" in str(key)
                        else ""
                    )
                )
            if canon(key) == LABEL_KEY:
                label = str(value)
            elif canon(key) in KLD_KEYS:
                raise ConfigError(
                    f"{where}: --{canon(key)} is managed by this script and "
                    "must not appear in a combo"
                )
            else:
                args[canon(key)] = _fmt_value(value)
        return cls(args, label)

    @property
    def key(self) -> frozenset[tuple[str, Value]]:
        """Run identity: the options, order-insensitive, minus the ones that
        measure nothing.  The same notion of identity as
        :func:`~perplexity_common.cmd_signature`, which decides whether the log
        already holds this run."""
        return frozenset((k, v) for k, v in self.args.items() if k not in IGNORED_KEYS)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Combo) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def __str__(self) -> str:
        """How the run is named in progress, [SKIP] and [ABORT] messages: only
        the options that identify it.  The full command line is logged verbatim
        and printed by ``--dry-run``."""
        if self.label:
            return self.label
        shown = " ".join(
            k if v is True else f"{k}={v}"
            for k, v in self.args.items()
            if k not in IGNORED_KEYS
        )
        # A combo of nothing but placement options is `common:` and nothing else;
        # an empty name in `[RUN] ` would say less than "default" does.
        return shown or "default"

    def cli(self) -> str:
        """The ``--key value`` fragment this combo appends to ``common:``."""
        parts = []
        for key, value in self.args.items():
            if value is False:
                continue
            parts.append(f"--{key}")
            if value is not True:
                parts.append(shlex.quote(value))
        return " ".join(parts)

    def matches(self, pattern: Combo) -> bool:
        """Whether every option of *pattern* is present here with the same value:
        what makes `exclude: [{cache-type-k: q4_0}]` drop every combo with that
        key cache, whatever its value cache, tail or model."""
        return all(self.args.get(k) == v for k, v in pattern.args.items())

    def _cache_types(self, base: dict[str, Value]) -> tuple[str, str, int]:
        """Effective (K type, V type, tail): ``common:`` overlaid with the combo,
        llama.cpp's own defaults filling in the rest."""
        eff: dict[str, Value] = {**base, **self.args}
        k, v, tail = (
            eff.get("cache-type-k", "f16"),
            eff.get("cache-type-v", "f16"),
            eff.get("kv-tail-tokens", 0),
        )
        return (
            "f16" if k is True else str(k),
            "f16" if v is True else str(v),
            0 if tail is True else int(tail),
        )

    def nonsense(self, base: dict[str, Value]) -> str:
        """Why this combo is not worth running, or "" if it is: asymmetric
        KVarN, a non-zero tail on a fully-exact f16/f16 cache, or a value cache
        more precise than the key cache."""
        k, v, tail = self._cache_types(base)
        if (is_kvarn(k) or is_kvarn(v)) and k != v:
            return "asymmetric KVarN"
        if tail > 0 and k == "f16" and v == "f16":
            return "exact tail on an f16/f16 cache"
        rk, rv = _PRECISION_RANK.get(k), _PRECISION_RANK.get(v)
        if rk is not None and rv is not None and rv < rk:  # lower rank = finer
            return f"V cache ({v}) finer than K cache ({k})"
        return ""


class PerplexityConfig(BaseModel):
    """Config schema for the perplexity sweep."""

    # extra="forbid" rejects unknown top-level keys; the option dicts inside
    # baseline / cross-product / include / exclude stay free-form.
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    common: str = Field(description="llama-perplexity command prefix")
    baseline: dict[str, Any] = Field(
        description=(
            "Baseline combo that creates the logits dump (no --kl-divergence), "
            "then is rerun with --kl-divergence against its own logits"
        )
    )
    cross_product: list[list[dict[str, Any]]] = Field(
        default_factory=list,
        alias="cross-product",
        description=(
            "Lists of option dicts, expanded into every union of one dict per "
            "list. Keys must not collide across lists (label: excepted)."
        ),
    )
    include: list[dict[str, Any]] = Field(
        default_factory=list, description="Extra combos beyond the cross-product"
    )
    exclude: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Drop every combo matching all the keys of an entry",
    )
    max_eta_factor: float = Field(
        default=4.0,
        description=(
            "Abort non-baseline runs whose ETA > baseline_eta * max_eta_factor. "
            "Set to 0 to disable."
        ),
        ge=0,
    )

    @field_validator("common", mode="after")
    @classmethod
    def parse_common(cls, v: str) -> str:
        return v.strip()

    @field_validator("cross_product", "include", "exclude", mode="before")
    @classmethod
    def none_to_empty(cls, v: object) -> object:
        return v or []

    @property
    def common_args(self) -> dict[str, Value]:
        """Canonical options of the ``common:`` prefix."""
        return parse_cmd_args(self.common)

    @property
    def logits(self) -> pathlib.Path:
        """The ``--kl-divergence-base`` dump every run is measured against."""
        # Absent from `common:` (None), or passed with no file after it (True).
        path = self.common_args.get("kl-divergence-base")
        if not isinstance(path, str):
            raise ConfigError(
                "common: must pass --kl-divergence-base <file>; without it the "
                "baseline has nowhere to write the logits that every other run "
                "is compared against"
            )
        return pathlib.Path(path)

    @property
    def baseline_combo(self) -> Combo:
        return Combo.from_yaml(self.baseline, "baseline")

    def _cross_product(self) -> list[Combo]:
        """Expand ``cross-product:`` into one combo per union of its lists."""
        combos = []
        for groups in itertools.product(*self.cross_product):
            args: dict[str, Value] = {}
            labels = []
            for i, group in enumerate(groups):
                combo = Combo.from_yaml(group, f"cross-product list {i}")
                if combo.label:
                    labels.append(combo.label)
                for key, value in combo.args.items():
                    if key in args:
                        raise ConfigError(
                            f"cross-product: key collision on --{key} between "
                            f"lists of the same product ({args[key]!r} vs "
                            f"{value!r}); an option may only be varied by one "
                            "list"
                        )
                    args[key] = value
            combos.append(Combo(args, "|".join(labels)))
        return combos

    def combos(self) -> list[Combo]:
        """The ordered run list: baseline, then cross-product, then `include`;
        minus `exclude`, minus (cross-product only) combos that make no sense.
        The baseline is exempt from both filters: it creates the logits dump."""
        base = self.common_args
        exclude = [Combo.from_yaml(e, "exclude") for e in self.exclude]
        # Keyed by run identity: a combo reached twice is run once, keeping the
        # first spelling but adopting an explicit label from either.
        out: dict[frozenset[tuple[str, Value]], Combo] = {}

        def add(combo: Combo) -> None:
            if (prev := out.get(combo.key)) is None:
                out[combo.key] = combo
            elif combo.label and not prev.label:
                prev.label = combo.label

        def keep(combo: Combo, check_nonsense: bool) -> bool:
            for pattern in exclude:
                if combo.matches(pattern):
                    print(f"[DROP] {combo} (excluded by {pattern})")
                    return False
            if check_nonsense and (why := combo.nonsense(base)):
                print(f"[DROP] {combo} ({why})")
                return False
            return True

        add(self.baseline_combo)
        for combo in self._cross_product():
            if keep(combo, True):
                add(combo)
        for entry in self.include:
            combo = Combo.from_yaml(entry, "include")
            if keep(combo, False):
                add(combo)
        return list(out.values())

    def validate_invariants(self) -> None:
        """Reject options that must not vary between the runs of one sweep."""
        mentioned: dict[str, str] = {}
        for where, dicts in (
            ("baseline", [self.baseline]),
            ("cross-product", [d for group in self.cross_product for d in group]),
            ("include", self.include),
        ):
            for d in dicts:
                for key in d:
                    if canon(key) in INVARIANT_KEYS:
                        mentioned[canon(key)] = where
        if mentioned:
            listed = ", ".join(f"--{k} (in {v})" for k, v in sorted(mentioned.items()))
            raise ConfigError(
                "these options must be identical for every run and so belong in "
                f"`common:`, not in a combo: {listed}. Every run is compared "
                "against one --kl-divergence-base dump, whose contents are fixed "
                "by the corpus, the context size and the chunk count."
            )


def parse_eta_minutes(line: str) -> float | None:
    """ETA in minutes from a perplexity/kl_divergence progress line, or None."""
    m = ETA_RE.search(line)
    if not m:
        return None

    eta_str = m.group(1).rstrip(".")  # drop trailing period
    total = 0.0
    found = False
    for value_str, unit in _ETA_PART_RE.findall(eta_str):
        found = True
        v = float(value_str)
        if unit.startswith("hour"):
            total += v * 60
        elif unit.startswith("minute"):
            total += v
        elif unit.startswith("second"):
            total += v / 60
    return total if found else None


def find_logits_run(
    logfile: pathlib.Path, signature: frozenset[tuple[str, Value]]
) -> tuple[float | None, bool] | None:
    """``(ETA in minutes or None, completed)`` of the logits-dump run matching
    *signature*, or None when the log holds none -- which is how a dump left
    behind by a different sweep is caught."""
    if not logfile.exists():
        return None
    for run in iter_runs(logfile.read_text()):
        if run.has_kld or run.signature != signature:
            continue
        eta = next(
            (e for line in run.lines if (e := parse_eta_minutes(line)) is not None),
            None,
        )
        return eta, not run.aborted
    return None


def llama_cache_dir() -> pathlib.Path:
    """Hugging Face hub cache directory that llama.cpp downloads ``-hf`` into;
    mirrors ``get_cache_directory()`` in ``common/hf-cache.cpp``, env var
    precedence included."""
    for var, suffix in (
        ("LLAMA_CACHE", ""),
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", "hub"),
        ("XDG_CACHE_HOME", "huggingface/hub"),
    ):
        if base := os.environ.get(var):
            return pathlib.Path(base) / suffix
    return pathlib.Path.home() / ".cache" / "huggingface" / "hub"


# Split-GGUF shard suffix, e.g. model-00002-of-00003.gguf.
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$")


def shard_siblings(path: pathlib.Path) -> list[pathlib.Path]:
    """All shards of a split GGUF, or just *path* if it is not split."""
    m = _SHARD_RE.search(path.name)
    if not m:
        return [path]
    return sorted(path.parent.glob(f"{path.name[: m.start()]}-*-of-*.gguf"))


def hf_endpoint() -> str:
    """Hugging Face endpoint llama.cpp talks to (``common_get_model_endpoint``)."""
    base = os.environ.get("HF_ENDPOINT") or os.environ.get("MODEL_ENDPOINT")
    return (base or "https://huggingface.co").rstrip("/") + "/"


@functools.cache
def hf_repo_files(repo: str, token: str = "") -> tuple[str, ...]:
    """Every file of *repo* on the Hub, in the order llama.cpp sees them.

    The `:quant` tag resolves against the repository listing, not the local
    cache: ``find_best_model`` takes the first listing entry the tag matches, so
    a file this machine has not downloaded yet outranks one it has.  Returns ()
    on any failure and the caller falls back to the cache.
    """
    url = f"{hf_endpoint()}api/models/{repo}/tree/main?recursive=true"
    request = urllib.request.Request(url)
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            entries = json.load(response)
        return tuple(
            e["path"]
            for e in entries
            if isinstance(e, dict) and e.get("type") == "file"
        )
    except (OSError, ValueError, KeyError, TypeError) as e:
        # Memoised with the result, so a dead network costs one timeout per repo
        # rather than one per run.
        print(f"  WARNING: could not list {repo} on the Hub ({e})", file=sys.stderr)
        return ()


def hf_token(args: dict[str, Value]) -> str:
    """The token llama.cpp would authenticate the listing with, if any."""
    if isinstance(token := args.get("hf-token"), str):
        return token
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""


def resolve_model_files(cmd: str) -> list[pathlib.Path]:
    """Model files that *cmd* will load.

    ``--model`` is taken verbatim plus its sibling shards.  ``--hf-repo``
    resolves its ``:quant`` tag against the repository listing, then looks the
    winner up in the local cache; ``--offline`` drops the request, because
    llama.cpp is then resolving against the cache too.
    """
    args = parse_cmd_args(cmd)

    if isinstance(path := args.get("model"), str):
        return shard_siblings(pathlib.Path(path))

    spec = args.get("hf-repo")
    if not isinstance(spec, str):
        return []
    repo, _, quant = spec.partition(":")
    # HF hub layout: models--<org>--<repo>/snapshots/<commit>/[<quant>/]*.gguf,
    # symlinked into blobs/.
    repo_dir = llama_cache_dir() / f"models--{repo.replace('/', '--')}"
    # Sorted: listing order decides between two files a tag matches, and the Hub
    # lists a repo in name order.
    files = sorted(repo_dir.glob("snapshots/*/**/*.gguf"))
    # Nothing matched means this run is about to download the weights; falling
    # back to the unfiltered set would charge every other quant to this run.
    if isinstance(hf_file := args.get("hf-file"), str):
        # `--hf-file` names one shard; llama.cpp still loads the whole split.
        named = next((f for f in files if f.name == hf_file), None)
        return shard_siblings(named) if named else []

    listing = () if args.get("offline") else hf_repo_files(repo, hf_token(args))
    if not listing:
        return [pathlib.Path(p) for p in select_model_files(map(str, files), quant)]
    # Selected on the Hub's listing, reported from the cache: a name the tag wins
    # but this machine has not downloaded is absent on purpose.
    wanted = set(select_model_files(listing, quant))
    return [f for f in files if _repo_relative(f) in wanted]


def _repo_relative(path: pathlib.Path) -> str:
    """A cached file's path relative to its snapshot, i.e. its name in the repo."""
    parts = path.parts
    for i in range(len(parts) - 2, 0, -1):
        if parts[i - 1] == "snapshots":
            return "/".join(parts[i + 1 :])
    return path.name


def model_identity(args: dict[str, Value]) -> tuple[Any, ...]:
    """*Which weights* a run loads, as a comparable key.

    llama.cpp resolves a `:quant` tag by substring, so one file answers to
    several tags; two runs sharing this key are the same measurement.  Falls
    back to the tag when the repo cannot be listed.
    """
    if isinstance(path := args.get("model"), str):
        return ("model", path)
    if not isinstance(spec := args.get("hf-repo"), str):
        return ()
    repo, _, tag = spec.partition(":")
    listing = hf_repo_files(repo, hf_token(args))
    if isinstance(hf_file := args.get("hf-file"), str):
        # Expanded to the whole split, so pinning shard 1 and letting a tag
        # resolve to it come out equal.
        return (
            "hf",
            repo,
            tuple(split_shards(listing, hf_file) if listing else [hf_file]),
        )
    if not listing:
        return ("hf", repo, tag)
    return ("hf", repo, tuple(select_model_files(listing, tag)))


def tag_candidates(repo: str, tag: str, token: str = "") -> list[str]:
    """Every model file in *repo* that ``:tag`` matches, best first.

    Length is the tie-break for the "did you mean" hint: of the files ending in
    the tag, the shortest is the one named after it.
    """
    pattern = re.compile(re.escape(tag) + "[.-]", re.IGNORECASE)
    return [p for p in hf_repo_files(repo, token) if pattern.search(p)]


def _model_spelling(combo: Combo, base: dict[str, Value]) -> str:
    """How a combo names its model, for a message: ``:tag`` or ``hf-file: name``."""
    args = {**base, **combo.args}
    if isinstance(hf_file := args.get("hf-file"), str):
        return f"hf-file: {hf_file}"
    return ":" + str(args.get("hf-repo", "")).partition(":")[2]


def drop_model_collisions(combos: list[Combo], base: dict[str, Value]) -> list[Combo]:
    """Drop combos that differ from a kept one only by a tag naming the same file.

    Running both reports one model as two.  The survivor is the combo whose tag
    is **unambiguous** (matching a single file of the repo); the others are
    reported with the ``hf-file:`` that would have measured the quant their tag
    names.
    """

    def spec_of(combo: Combo) -> str:
        return str({**base, **combo.args}.get("hf-repo", ""))

    def ambiguity(combo: Combo) -> int:
        """How many files of the repo the combo's tag matches; 1 when pinned."""
        args = {**base, **combo.args}
        if isinstance(args.get("hf-file"), str) or not isinstance(
            spec := args.get("hf-repo"), str
        ):
            return 1
        repo, _, tag = spec.partition(":")
        return len(tag_candidates(repo, tag, hf_token(args))) or 1

    groups: dict[tuple[Any, ...], list[Combo]] = {}
    for combo in combos:
        rest = frozenset((k, v) for k, v in combo.key if k not in MODEL_KEYS)
        groups.setdefault((model_identity({**base, **combo.args}), rest), []).append(
            combo
        )

    dropped: set[int] = set()
    # Reported per (repo, tag), not per combo: one tag collides across every KV
    # setting of the sweep.
    collisions: dict[tuple[str, str], tuple[str, tuple[str, ...], str]] = {}
    for (identity, _), members in groups.items():
        if len(members) < 2:
            continue
        keeper, *others = sorted(members, key=ambiguity)
        kept_as = _model_spelling(keeper, base)
        files = identity[2] if identity[:1] == ("hf",) else ()
        for combo in others:
            dropped.add(id(combo))
            repo, _, tag = spec_of(combo).partition(":")
            if (spelling := _model_spelling(combo, base)) != kept_as:  # else a dup
                collisions[repo, tag] = (kept_as, files, spelling)

    for (repo, tag), (kept_as, files, spelling) in collisions.items():
        loads = ", ".join(files) if isinstance(files, tuple) else str(files)
        named = repo + (spelling if spelling.startswith(":") else f" {{{spelling}}}")
        print(f"[DROP] {named} loads {loads or '?'}, the same as {kept_as}")
        # Of the candidates ending in `-<tag>.gguf`, the shortest is the one
        # named after the tag rather than one that merely ends with it.
        named = [
            p
            for p in tag_candidates(repo, tag)
            if p.lower().endswith(f"-{tag}.gguf".lower())
        ]
        intended = min(named, key=len, default="")
        if intended and intended not in files:
            print(
                f"       to measure {intended}, pin it: "
                f"{{hf-repo: {repo}, hf-file: {intended}}}"
            )
    return [c for c in combos if id(c) not in dropped]


def file_provenance(path: pathlib.Path, lazy: int = 0) -> str:
    """Size, mtime and header hash of one model file; *lazy* is recorded only
    when non-zero."""
    try:
        st = path.stat()
        with path.open("rb") as f:
            digest = hashlib.sha256(f.read(HASH_BYTES)).hexdigest()
    except OSError as e:
        return f"{path} <unreadable: {e.strerror}>"
    mtime = datetime.datetime.fromtimestamp(st.st_mtime, datetime.UTC)
    # The byte count is in the label so the hash can be reproduced by hand:
    # head -c <n> <path> | sha256sum
    return (
        f"{path} size={st.st_size}{f' lazy={lazy}' if lazy else ''} "
        f"mtime={mtime.isoformat(timespec='seconds')} "
        f"sha256/{HASH_BYTES}B={digest}"
    )


def lazy_bytes_by_shard(files: list[pathlib.Path]) -> dict[pathlib.Path, int]:
    """Bytes of each shard that llama.cpp reads from disk on demand.

    A `TENSOR_READ_LAZY` tensor is registered as a byte range in the mmap and its
    rows are gathered per token; it never joins the resident weights and never
    reaches VRAM.  Only a header read can say how much it is, since the table's
    quant is the publisher's choice.

    The architecture lives in the **first** shard's metadata and nowhere else,
    while the tensor may sit in any shard, so the merged metadata is matched
    against each shard's own tensor table.  The byte count comes off the header's
    own **offset column** (`GgufHeader.lazy_bytes`), never a block-size
    derivation, so a publisher that re-numbered the ggml type ids still reports
    the right `lazy=`.  Returns {} on any failure: provenance must never abort a
    multi-day sweep.
    """
    headers = []
    metadata: dict[str, object] = {}
    for path in files:
        try:
            hdr = read_header(path)
        except (OSError, ValueError):
            return {}
        # First file wins, as in gguf-meta-extract: split 0 has the full hparams.
        for k, v in hdr.metadata.items():
            metadata.setdefault(k, v)
        headers.append((path, hdr))
    names = lazy_tensor_names(metadata)
    if not names:
        return {}
    out = {}
    for path, hdr in headers:
        if nbytes := sum(hdr.lazy_bytes(names).values()):
            out[path] = nbytes
    return out


def binary_version() -> str:
    """``llama-perplexity --version`` collapsed onto one line."""
    try:
        proc = subprocess.run(
            ["llama-perplexity", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as e:
        # Let the run itself report a missing binary.
        return f"<unknown: {e.strerror}>"
    # Drop backend chatter (e.g. CUDA init errors on a GPU-less host).
    lines = [
        line.strip()
        for line in (proc.stdout + proc.stderr).splitlines()
        if "version:" in line or "built with" in line
    ]
    return " | ".join(lines) or "<unknown>"


def provenance_lines(cmd: str) -> list[str]:
    """``#``-prefixed binary and model provenance for one run of *cmd*."""
    lines = [f"# llama-perplexity: {binary_version()}"]
    try:
        files = resolve_model_files(cmd)
    except (ValueError, OSError) as e:
        # Provenance must never abort a multi-day sweep.
        return lines + [f"# model: <unresolved: {e}>"]
    if not files:
        return lines + ["# model: <unresolved>"]
    lazy = lazy_bytes_by_shard(files)
    return lines + [f"# model: {file_provenance(f, lazy.get(f, 0))}" for f in files]


def run_llama_perplexity(
    cmd: str,
    logfile: pathlib.Path,
    baseline_eta: float | None = None,
    max_eta_factor: float = 4.0,
    label: str = "",
    log_label: str = "",
) -> float | None:
    """Run *cmd*, streaming stdout to *logfile* in real-time.

    *label* names the run in the progress and abort messages; *log_label* is
    logged as a ``# LABEL:`` comment for the report.  Returns the ETA in minutes,
    or None if no ETA line was seen or the run was aborted.
    """
    eta_minutes: float | None = None
    aborted = False

    # A previous sweep killed mid-run left its block unclosed; close it, or
    # this run's provenance lands in that run's section.
    seal_log(logfile)

    with open(logfile, "a") as f:
        provenance = provenance_lines(cmd)
        f.writelines(line + "\n" for line in provenance)
        if log_label:
            f.write(f"# LABEL: {log_label}\n")
        f.write(cmd + "\n")
        f.flush()

        process = subprocess.Popen(
            cmd,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            text=True,
        )
        assert process.stdout is not None

        last_line = ""
        for line in iter(process.stdout.readline, ""):
            f.write(line)
            f.flush()
            last_line = line

            eta = parse_eta_minutes(line)
            if eta is not None:
                eta_minutes = eta
                sys.stdout.write(f"  {line}")
                sys.stdout.flush()

                if (
                    baseline_eta is not None
                    and max_eta_factor > 0
                    and eta > baseline_eta * max_eta_factor
                ):
                    aborted = True
                    msg = (
                        f"  [ABORT] {label} ETA {eta:.2f}m "
                        f"> {max_eta_factor:.1f}x baseline {baseline_eta:.2f}m\n"
                    )
                    sys.stdout.write(msg)
                    sys.stdout.flush()
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    break

        if not aborted:
            process.wait()

        if last_line and not last_line.endswith("\n"):
            # A child killed mid-write leaves a partial line; without the break
            # the provenance below would be glued onto the end of it.
            f.write("\n")

        # The run that downloads its model cannot be described before it starts,
        # so re-log only if the provenance changed.
        if (after := provenance_lines(cmd)) != provenance:
            f.writelines(line + "\n" for line in after)

        if aborted:
            f.write(
                f"--- ABORTED (ETA {eta_minutes:.2f}m > "
                f"{max_eta_factor}x baseline {baseline_eta:.2f}m) ---\n"
            )
        else:
            f.write(SEPARATOR + "\n")

    return eta_minutes if not aborted else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run llama-perplexity with KLD over a cross-product of arbitrary "
            "CLI options (KV-cache quants, model quants, anything else).  "
            "Streams output in real-time; aborts runs exceeding "
            "max_eta_factor * baseline ETA."
        )
    )
    parser.add_argument(
        "-c",
        "--config",
        type=pathlib.Path,
        default=pathlib.Path("perplexity.yaml"),
        help="Path to YAML config file (default: perplexity.yaml)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=pathlib.Path,
        default=pathlib.Path("perplexity.log"),
        help="Output log file (default: perplexity.log)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be done without running llama-perplexity",
    )
    return parser.parse_args()


def file_size(path: pathlib.Path) -> str:
    """Human-readable size of *path*, or empty string if absent."""
    if path.exists():
        return f"{path.stat().st_size / 2**30:.1f} GiB"
    return ""


def main() -> None:
    args = parse_args()
    logfile: pathlib.Path = args.output
    # Every way the config can be wrong lands here; a traceback would only bury
    # the message.
    try:
        with open(args.config) as f:
            cfg = PerplexityConfig.model_validate(yaml.safe_load(f))
        cfg.validate_invariants()
        logits = cfg.logits
        baseline = cfg.baseline_combo
        combos = cfg.combos()
    except (ValidationError, ValueError) as e:
        sys.exit(f"ERROR in {args.config}: {e}")

    # After `combos()`, not inside it: the collision is only visible against the
    # Hub, and the config layer stays offline and testable without one.
    combos = drop_model_collisions(combos, cfg.common_args)

    print(f"Baseline: {baseline}")
    print(f"Logits dump: {logits}")
    print(f"Max ETA factor: {cfg.max_eta_factor}")
    print(f"Combos: {len(combos)}")
    print(f"Output log: {logfile}")
    if logfile.exists():
        print(f"  {logfile} exists, appending")

    baseline_eta: float | None = None
    cmd_base = f"{cfg.common} {baseline.cli()}".strip()

    if logits.exists():
        found = find_logits_run(logfile, cmd_signature(cmd_base))
        hint = ", completed in log" if found and found[1] else ""
        print(
            f"[SKIP] baseline {baseline} ({logits} ({file_size(logits)}) exists{hint})"
        )
        if found is None:
            # A dump left behind by another sweep describes another model, and
            # every KLD measured against it is silently meaningless.
            print(
                f"  WARNING: {logfile} holds no logits run matching this "
                f"baseline. If {logits} was written by a different sweep, "
                "delete it and start over.",
                file=sys.stderr,
            )
        elif (baseline_eta := found[0]) is None:
            print("  Baseline ETA not found in log -- cannot apply max_eta_factor")
        else:
            print(f"  Baseline ETA: {baseline_eta:.2f} minutes")
    elif args.dry_run:
        print(f"[DRY RUN] baseline {baseline}\n  {cmd_base}")
    else:
        print(f"[RUN] baseline {baseline}")
        baseline_eta = run_llama_perplexity(
            cmd_base,
            logfile,
            label=f"baseline {baseline}",
            log_label=baseline.label,
        )
        if baseline_eta is not None:
            print(f"  Baseline ETA: {baseline_eta:.2f} minutes")
        else:
            print("  No ETA line seen for baseline run")

    # Combos with a --kl-divergence run already in the log (any outcome) are
    # skipped.  Read once: each combo is unique and visited only here.
    present = {
        run.signature
        for run in (iter_runs(logfile.read_text()) if logfile.exists() else ())
        if run.has_kld
    }

    for combo in combos:
        cmd = f"{cfg.common} {combo.cli()} --kl-divergence".strip()

        if cmd_signature(cmd) in present:
            print(f"[SKIP] {combo}")
            continue

        if args.dry_run:
            print(f"[DRY RUN] {combo}")
            continue

        if combo == baseline:
            # Baseline rerun against its own logits: the noise floor and the
            # reference speed without logits-dump I/O.  Never aborted; its ETA
            # replaces the logits-writing baseline's as the abort threshold.
            print(f"[RUN] {combo} (baseline rerun)")
            rerun_eta = run_llama_perplexity(
                cmd,
                logfile,
                label=f"baseline-rerun {combo}",
                log_label=combo.label,
            )
            if rerun_eta is not None:
                baseline_eta = rerun_eta
                print(f"  Baseline ETA (rerun): {baseline_eta:.2f} minutes")
            continue

        print(f"[RUN] {combo}")
        run_llama_perplexity(
            cmd,
            logfile,
            baseline_eta=baseline_eta,
            max_eta_factor=cfg.max_eta_factor,
            label=str(combo),
            log_label=combo.label,
        )

    if logits.exists():
        print(f"\nLogits file: {logits} ({file_size(logits)})")


if __name__ == "__main__":
    main()
