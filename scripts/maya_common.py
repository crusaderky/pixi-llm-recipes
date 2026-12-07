"""Shared Project Maya command-line primitives.

Used by ``maya-run.py`` (which runs Maya's own ``maya.py``), ``maya-help.py`` (which prints
every flag ``maya.py`` accepts), ``llama-benchy-maya.py`` (which benchmarks whatever the live
server is serving) and ``inject-maya-model.sh`` (which points pi at every profile).
``start-maya.sh`` reads it through ``maya-run.py --print <key>``.

``maya.ini`` in the project root holds one section per model profile. Every key of the
active section becomes an argument for Maya's ``maya.py``, exactly as
``pixi run start-maya Hy4 -- --<key> <value>`` would pass it. A profile is named by its
section or by one of its ``aliases``, case-insensitively; ``MAYA_PROFILE`` selects it, and
with no selection the first section wins. Precedence, highest first: the command line, the
``MAYA_*`` environment, the profile's section in ``maya.ini``.

Two things this module adds on top of that translation:

* where Maya's writable state lives. ``maya.py`` writes the run configs, ``data/*.txt`` and
  the pack *inside its own folder*, and that folder is the installed app tree
  (``$CONDA_PREFIX/opt/maya``): writable at run time, gone at the next ``pixi clean`` or env
  update, exactly like the engine the recipe compiles into it. Downloads never live there.
* which files are already on disk. Maya downloads its GGUFs with curl into a models folder.
  This project keeps GGUFs where llama.cpp also finds them -- ``~/.cache/huggingface/hub`` --
  and symlinks them into the app tree's ``models/<size>/`` under the names Maya's own manifest
  expects, so a size is downloaded once for both engines and nothing is copied.

The scripts that import this live in the same directory and are invoked as
``python scripts/<name>.py``, so ``sys.path[0]`` is ``scripts/`` and a plain
``import maya_common`` resolves. (Their own file names are hyphenated and therefore not
importable, which is why this module carries the shared code.)
"""

from __future__ import annotations

import configparser
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

Pair = tuple[str, str | None]

INI_NAME = "maya.ini"
PROFILE_ENV = "MAYA_PROFILE"
#: the installed app tree, for working on this repo without the pixi task
APP_ENV = "MAYA_APP"
#: a profile's description, not a maya.py flag
PROFILE_META_KEYS = frozenset({"aliases"})

#: maya.py's switches that take no value (its `store_true` arguments).  In maya.ini such a
#: key is a flag on its own (`no-vision =`), and `no-vision = off` drops it.
VALUELESS_FLAGS = frozenset(
    {
        "--bench",
        "--bench-lock-ok",
        "--bench-smoke",
        "--calibrate",
        "--check",
        "--copy",
        "--download-model",
        "--force-fit",
        "--full-build-output",
        "--no-speed-calibration",
        "--no-start",
        "--no-vision",
        "--plain",
        "--rebuild",
        "--repack",
        "--report",
        "--setup",
        "--speed-calibration",
    }
)

#: a value that means "not this flag at all", for a key of ``VALUELESS_FLAGS``
OFF_VALUES = frozenset({"false", "off", "no", "none", "0"})

#: one-shot commands: they belong on a command line, not in maya.ini, where they would run
#: on every start (``--setup`` would re-prepare, ``--bench`` would stop the server)
COMMAND_FLAGS = frozenset(
    {
        "--bench",
        "--check",
        "--compare",
        "--import-model",
        "--no-start",
        "--report",
        "--setup",
    }
)

#: maya.py's switches that act on an *installed* config: a start applies them without
#: re-preparing anything, so they are not part of the prepare signature
START_FLAGS = frozenset({"--port", "--host", "--api-key", "--gpus", "--gpu"})

#: engine flags maya.py has no option of its own for: they belong in the run config's `args`
#: (the command line the engine runs with), so they are never forwarded to maya.py and
#: scripts/maya-run.py writes them into the config after a prepare -- which is why they are
#: part of the prepare signature.  `--kv` is the attention cache's format: Hy4-Flash's
#: `maya-hy4` takes `auto` (F16 rows wherever the context fits in VRAM), `f16` and `q8`
#: (8-bit rows, ~9.6 KB a token against ~17 KB); the GLM and Qwen engines take `int8`,
#: `k8v4` and `q4_0` instead, and `maya-hy4` has no 4-bit V at all.  `--kv-streaming`
#: (`auto` / `on` / `off`) and `--kv-resident N` are the same engine's KV streaming.
CONFIG_FLAGS = frozenset({"--kv", "--kv-streaming", "--kv-resident"})

#: set by scripts/maya-run.py itself, and refused in maya.ini rather than forwarded twice
WRAPPER_SET = {
    "--backend": "this project packages the CUDA backend only (the recipe is CUDA-only)",
    "--model-dir": "scripts/maya-run.py sets it to the folder of hard links into the shared "
    "Hugging Face cache",
    "--models-dir": "scripts/maya-run.py sets it to the app tree's models/ folder",
    "--llama-dir": "the llama.cpp source the recipe installs is handed to setup.py by "
    "scripts/maya-run.py",
    "--yes": "every task runs non-interactively",
    "--plain": "every task runs non-interactively",
    "--download-model": "files come from the shared Hugging Face cache: run "
    "`pixi run install-maya <profile>`",
}

#: this wrapper's own switches: they decide what maya-run.py does, and maya.py has no flag
#: of that name, so they are never forwarded
WRAPPER_FLAGS = frozenset({"--print", "--profile", "--no-prepare", "--force-setup"})

#: the environment variables that stand for a maya.ini key
ENV_FLAGS = {
    "MAYA_MODEL": "--model",
    "MAYA_HY4_QUANT": "--hy4-quant",
    "MAYA_DS4_QUANT": "--ds4-quant",
    "MAYA_MM3_QUANT": "--mm3-quant",
    "MAYA_QWEN_QUANT": "--qwen-quant",
    "MAYA_QWEN4MOE_QUANT": "--qwen4moe-quant",
    "MAYA_CONTEXT": "--context",
    "MAYA_PORT": "--port",
    "MAYA_HOST": "--host",
    "MAYA_API_KEY": "--api-key",
    "MAYA_GPU": "--gpu",
    "MAYA_GPUS": "--gpus",
    "MAYA_DRAFTING": "--drafting",
    "MAYA_PARALLEL": "--parallel",
    "MAYA_VRAM_RESERVE_MIB": "--vram-reserve-mib",
}

#: the model id each family serves under, for a profile that has never been prepared (the
#: installed run config's own `model_name` wins when there is one).  maya.py's
#: *_MODEL_NAME constants; the table is only a fallback for the pi injector.
MODEL_IDS = {
    "glm": "glm-5.3-flash",
    "glm-dsa": "glm-5.3",
    "deepseek": "deepseek-v4.1-flash",
    "minimax": "minimax-m3.1-flash",
    "qwen": "cyber-frost-3.8-ps",
    "hy4": "hy4-flash",
    "ik2": "inkling-2-mini",
    "ling": "ling-3.2-air",
    "qwen4moe": "qwen4-35b-a3b",
}

#: the manifest under tools/ that lists a family's files with their sizes, sha256 and
#: revisions, one table for the setup and for this project's prefetch into the Hub cache.  A
#: family that is not here keeps its files in maya.py's own MODELS table; the wrapper then
#: passes --models-dir and lets Maya download them itself.
MANIFESTS = {
    "hy4": "tools/hy4/download.json",
    "deepseek": "tools/ds4/download.json",
    "minimax": "tools/mm3/download.json",
    "ik2": "tools/ik2/download.json",
}


# ---------------------------------------------------------------------------
#  maya.ini
# ---------------------------------------------------------------------------
def repo_root() -> Path:
    """The project root: this module lives in its `scripts/` folder."""
    return Path(__file__).resolve().parent.parent


def ini_path() -> Path:
    """maya.ini in the project root ($MAYA_INI overrides it)."""
    return Path(os.environ.get("MAYA_INI") or repo_root() / INI_NAME)


def selected_profile() -> str | None:
    """The profile the tasks were called with, if any (they export MAYA_PROFILE)."""
    return os.environ.get(PROFILE_ENV) or None


def _ini_parser(path: Path) -> configparser.ConfigParser:
    if not path.is_file():
        sys.exit(
            f"{path} is missing, and it is where Maya's profiles live: restore it from git "
            "or point MAYA_INI at one. `pixi run maya-help` prints every flag it accepts."
        )
    parser = configparser.ConfigParser(
        allow_no_value=True,
        interpolation=None,  # a value is a command-line argument: no % substitution
        inline_comment_prefixes=("#", ";"),
    )
    parser.optionxform = str  # keys are flags: --vram-reserve-mib stays as written
    try:
        parser.read(path, encoding="utf-8")
    except (configparser.Error, OSError) as exc:
        sys.exit(f"{path}: {exc}")
    return parser


def parse_aliases(value: str | None) -> list[str]:
    """`aliases = [Hy4, Flash]` as the names it declares."""
    return [
        a.strip() for a in (value or "").strip().strip("[]").split(",") if a.strip()
    ]


def profiles(path: Path | None = None) -> list[tuple[str, list[str]]]:
    """Every profile in maya.ini: its section name and its aliases."""
    parser = _ini_parser(path or ini_path())
    return [
        (name, parse_aliases(parser[name].get("aliases"))) for name in parser.sections()
    ]


def select_profile(name: str | None, path: Path | None = None) -> str:
    """The section a profile name or alias picks, ignoring case. With no name, the first
    section written in the file wins."""
    path = path or ini_path()
    found = profiles(path)
    if not found:
        sys.exit(f"{path}: no model profile sections")
    if name:
        wanted = name.casefold()
        for section, aliases in found:
            if wanted in {s.casefold() for s in (section, *aliases)}:
                return section
        known = ", ".join(
            f"{section}" + (f" ({', '.join(aliases)})" if aliases else "")
            for section, aliases in found
        )
        sys.exit(f"{path}: no profile {name!r}; it knows {known}")
    return found[0][0]


def flag_name(key: str) -> str:
    """A maya.ini key as the flag it names: dashes or underscores, the `--` optional."""
    key = key.strip().replace("_", "-")
    return key if key.startswith("-") else f"--{key}"


def read_ini(path: Path | None = None, profile: str | None = None) -> list[Pair]:
    """One profile of maya.ini as `(flag, value)` pairs, in the order it was written.

    `key = value`; a key with no value is a valueless flag, and a value of `off`/`no`/
    `false` drops one.  Inline comments need the whitespace before them, so a value that
    contains a `#` (an api key) keeps it.
    """
    path = path or ini_path()
    section = select_profile(profile, path)
    parser = _ini_parser(path)
    pairs: list[Pair] = []
    for key, value in parser[section].items():
        flag = flag_name(key)
        if flag in {flag_name(name) for name in PROFILE_META_KEYS}:
            continue
        value = None if value is None else value.strip()
        if flag in COMMAND_FLAGS:
            sys.exit(
                f"{path}: {flag} is a one-shot command, not a setting -- it would run on "
                f"every start. Pass it on the command line instead: "
                f"pixi run install-maya <profile> -- {flag}"
            )
        if flag in WRAPPER_SET:
            sys.exit(f"{path}: {flag} is not a setting: {WRAPPER_SET[flag]}")
        if flag in VALUELESS_FLAGS:
            if (value or "").lower() in OFF_VALUES:
                continue
            value = None
        elif value == "":
            sys.exit(
                f"{path}: {key} needs a value; only {', '.join(sorted(VALUELESS_FLAGS))} "
                "may be written without one"
            )
        pairs.append((flag, value))
    return pairs


def env_args() -> list[Pair]:
    """The MAYA_* variables, as arguments: they override maya.ini and lose to the command
    line.  A variable that is unset, or set empty, says nothing."""
    out: list[Pair] = []
    for name, flag in ENV_FLAGS.items():
        value = os.environ.get(name)
        if not value:
            continue
        out.append((flag, value.strip()))
    return out


def parse_args(argv: Sequence[str]) -> list[Pair]:
    """An argument list as `(flag, value)` pairs.  `--flag value` and `--flag=value` both
    read as one flag with a value; a flag followed by another flag (or the end) is one
    without a value.  A token is a flag iff it starts with `--`: maya.py takes no
    single-dash flag and no positional argument."""
    pairs: list[Pair] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        if not token.startswith("--"):
            i += 1
            continue
        flag, sep, inline = token.partition("=")
        if sep:
            pairs.append((flag, inline))
            i += 1
        elif i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            pairs.append((flag, argv[i + 1]))
            i += 2
        else:
            pairs.append((flag, None))
            i += 1
    return pairs


def dedupe(pairs: Sequence[Pair]) -> list[Pair]:
    """One entry per flag: the position of its first appearance, the value of its last.
    That is what maya.py's argparse does with a repeated flag, so the last source written
    into the list is the one that wins."""
    order: list[str] = []
    values: dict[str, str | None] = {}
    for flag, value in pairs:
        if flag not in values:
            order.append(flag)
        values[flag] = value
    return [(flag, values[flag]) for flag in order]


def maya_args(cli: Sequence[str] = (), profile: str | None = None) -> list[Pair]:
    """The command line Maya gets: the selected profile, then the MAYA_* overrides, then the
    caller's own arguments -- so a command line beats the file and the file beats the
    environment."""
    return dedupe(
        read_ini(profile=profile or selected_profile()) + env_args() + parse_args(cli)
    )


def render(pairs: Sequence[Pair]) -> list[str]:
    """`(flag, value)` pairs back as an argument list, in the `--flag=value` spelling that
    cannot be misread as the next flag."""
    return [flag if value is None else f"{flag}={value}" for flag, value in pairs]


def flag_value(
    pairs: Sequence[Pair], flag: str, default: str | None = None
) -> str | None:
    """A flag's value, or `default` when it is not there.  The last one wins, as in argparse."""
    for pair_flag, value in reversed(list(pairs)):
        if pair_flag == flag:
            return default if value is None else value
    return default


def has_flag(pairs: Sequence[Pair], flag: str) -> bool:
    return any(pair_flag == flag for pair_flag, _ in pairs)


def without(pairs: Sequence[Pair], flags: frozenset[str] | set[str]) -> list[Pair]:
    return [pair for pair in pairs if pair[0] not in flags]


def prepare_signature(pairs: Sequence[Pair]) -> list[list[str]]:
    """What decides the run config's contents, which is what maya.py prepares a model for.

    A start of an installed run config applies that config's `args` to the engine verbatim,
    so a `--context` or `--drafting` that appears only on a start changes nothing: the config
    already says what the engine runs with.  Recording this next to the cache makes a change
    in maya.ini visible, and scripts/maya-run.py prepares again when it moves.  The engine
    flags of `CONFIG_FLAGS` are in it for the same reason even though maya.py never sees them:
    the wrapper rewrites the config's `args` after the prepare, and dropping one from
    maya.ini has to drop it from the config too.
    """
    skip = START_FLAGS | WRAPPER_FLAGS | COMMAND_FLAGS
    return sorted(
        [flag, value if value is not None else ""]
        for flag, value in dedupe(pairs)
        if flag not in skip
    )


def signature_diff(old: Sequence[Sequence[str]], new: Sequence[Sequence[str]]) -> str:
    """What moved between two preparation signatures, as one line."""
    before = {pair[0]: pair[1] for pair in old}
    after = {pair[0]: pair[1] for pair in new}
    moved = [
        f"{flag} {before.get(flag) or '(off)'} -> {after.get(flag) or '(off)'}"
        for flag in sorted(set(before) | set(after))
        if before.get(flag, "") != after.get(flag, "")
    ]
    return ", ".join(moved)


# ---------------------------------------------------------------------------
#  the app tree, the profiles' model folders and the preparation records
# ---------------------------------------------------------------------------
def hub_cache() -> Path:
    """Where the downloads are: huggingface_hub's own cache, shared with `llama-server -hf`."""
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:  # pragma: no cover - the env always has it
        return Path.home() / ".cache" / "huggingface" / "hub"
    return Path(HF_HUB_CACHE)


def models_root() -> Path:
    """The flat-name view of the model files: one folder per size, holding **symlinks** to the
    blobs in ``~/.cache/huggingface/hub`` and the pack Maya writes beside them.

    Inside the environment, because none of it is a download: the bytes stay in ``~/.cache``
    and a symlink costs nothing. Maya needs a writable folder (it writes its pack inside it)
    and each file under the name its manifest publishes -- the n-gram table under the name of
    the one file every size shares, not the size's own shard-2 name. A `pixi clean` or an env
    update drops the links and the pack, and `pixi r install-maya <profile>` puts them back
    from the cache with no download (`MAYA_MODELS_DIR` moves the folder).
    """
    return Path(os.environ.get("MAYA_MODELS_DIR") or package_app_dir() / "models")


def prepared_path(tag: str) -> Path:
    """One profile's preparation record: the settings its run config was written with."""
    return package_app_dir() / "prepared" / f"{tag}.json"


def prepared_signature(tag: str) -> list[list[str]] | None:
    """What this project last prepared this profile with, or None when nothing records it."""
    try:
        record = json.loads(prepared_path(tag).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    args = record.get("args") if isinstance(record, dict) else None
    return args if isinstance(args, list) else None


def record_prepared(tag: str, signature: Sequence[Sequence[str]]) -> None:
    path = prepared_path(tag)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps({"tag": tag, "args": list(signature)}, indent=1), encoding="utf-8"
    )
    os.replace(tmp, path)


def package_app_dirs() -> list[Path]:
    """Every installed Maya app tree this machine could be talking to: $MAYA_APP, the env
    itself, or this repo's own .pixi/envs/maya."""
    root = os.environ.get(APP_ENV)
    prefix = os.environ.get("CONDA_PREFIX")
    candidates = [
        Path(root) if root else None,
        Path(prefix) / "opt" / "maya" if prefix else None,
        repo_root() / ".pixi" / "envs" / "maya" / "opt" / "maya",
    ]
    return [path for path in candidates if path and (path / "maya.py").is_file()]


def package_app_dir() -> Path:
    """The one to run: $CONDA_PREFIX/opt/maya under the pixi tasks."""
    found = package_app_dirs()
    if found:
        return found[0]
    sys.exit(
        "no Maya installation found: run this through the pixi tasks "
        "(pixi run start-maya / install-maya / maya-help), or set MAYA_APP"
    )


def llama_dir(app: Path) -> Path:
    """The llama.cpp source the engines are compiled against: the recipe installs it inside
    the app tree, and setup.py takes it with --llama-dir instead of downloading it."""
    return app / "third_party" / "llama.cpp"


def configs(app: Path) -> list[Path]:
    """The run configs of an app tree, newest first.  Maya's own filter is `model_config()`
    (a dict with `exe` and `args`); the same one keeps a half-written file out."""
    found = []
    for path in app.glob("maya-*.json"):
        try:
            cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(cfg, dict) and cfg.get("exe") and cfg.get("args"):
            found.append(path)
    return sorted(found, key=lambda path: path.stat().st_mtime, reverse=True)


def read_config(path: Path) -> dict | None:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return cfg if isinstance(cfg, dict) else None


def config_for(app: Path, model: str | None) -> Path | None:
    """The run config a profile's `model` prepared, if it is there.

    maya.py names a config after the family and the quant (`maya-hy4-flash-maya-s.json`), and
    the profile's `model` value is that quant's own id, so the file name is the id.
    """
    if not model:
        return None
    for path in configs(app):
        if path.stem in (f"maya-{model}", model):
            return path
    return None


def load_module(name: str, path: Path) -> ModuleType:
    """One of Maya's own modules, imported by path: the tables (`tools/maya_quants.py`, the
    manifests' loader) must be the packaged version's, not a copy of them here."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        sys.exit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def quants(app: Path) -> ModuleType:
    """Maya's quant tables: `full_name(family, key)` and `setup_id(family, key)` are what turn
    a profile's `--model hy4-flash-maya-s` into the manifest's `Hy4-Flash-Maya-S`."""
    return load_module("_maya_quants", app / "tools" / "maya_quants.py")


def split_model(app: Path, model: str | None) -> tuple[str, str | None] | None:
    """A profile's `--model` as `(family, quant key)`, through Maya's own tables.

    `hy4-flash-maya-s` -> `("hy4", "maya-s")`; a GLM download keeps its own name
    (`Maya-S24` -> `("glm", "Maya-S24")`), and a model the tables do not know (an EXL3 folder,
    another GGUF) is None -- the wrapper then leaves the files to Maya itself.
    """
    if not model:
        return None
    q = quants(app)
    for family, key, _shown, setup_id in q.QUANTS:
        if setup_id == model or (family and f"{family}-{key}" == model):
            return family, key
    return None


def model_id(app: Path, model: str | None, family: str | None = None) -> str | None:
    """What the server names the model in /v1/models: the installed config's own
    `model_name` when there is one, else the family's default id."""
    cfg_path = config_for(app, model)
    if cfg_path is not None:
        cfg = read_config(cfg_path) or {}
        if cfg.get("model_name"):
            return str(cfg["model_name"])
    if family:
        return MODEL_IDS.get(family)
    return None


def profile_rows(
    active: str | None = None, app: Path | None = None, cli: Sequence[str] = ()
) -> list[dict]:
    """Every profile as one row for the pi injector and for prompts: its name, the model id
    the server would publish, its port and its context.

    The active profile's row is first, and it is the only one the caller's MAYA_* overrides
    and command line apply to -- an override names the profile being *run*, not every profile
    in the file.
    """
    rows: list[dict] = []
    for section, _aliases in profiles():
        pairs = (
            maya_args(cli, profile=section)
            if section == active
            else read_ini(profile=section)
        )
        model = flag_value(pairs, "--model")
        family = None
        if app is not None:
            family = (split_model(app, model) or (None, None))[0]
        port = flag_value(pairs, "--port")
        context = flag_value(pairs, "--context")
        rows.append(
            {
                "profile": section,
                "model": model,
                "id": model_id(app, model, family) if app is not None else None,
                "port": str(port) if port else None,
                "context": str(context) if context else None,
                "vision": not has_flag(pairs, "--no-vision"),
            }
        )
    rows.sort(key=lambda row: row["profile"] != active)
    return rows
