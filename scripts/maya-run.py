#!/usr/bin/env python3
"""Run one Project Maya profile out of the pixi environment.

    pixi run start-maya Hy4                     # serve (prepares first if the profile is new)
    pixi run install-maya Hy4                   # prepare only: files, links, pack, config
    pixi run start-maya Hy4 -- --context 131072 # anything after `--` goes to maya.py
    python scripts/maya-run.py --print port     # what start-maya.sh asks it

Three things this adds over calling ``maya.py`` directly, and one it takes away:

* **Preparation without a compiler.** The `maya` recipe compiles the CUDA engines at package
  build time, so the environment carries no ``nvcc``, no ``g++`` and no CMake; upstream's
  ``maya.py --setup`` would refuse to run. This wrapper therefore prepares a profile *in
  process*: it imports the installed ``maya.py`` and replaces exactly the three steps the
  package already did -- the PC check's toolkit questions (``check_pc``), the pip/pip-llama.cpp
  step (``tools_step``) and the engine build (``build_step``, which now verifies the recipe's
  ``build/MAYA-BUILD.json`` against the tree's source hash) -- then calls Maya's own ``main()``.
  Everything else is upstream: the GPU choice, the VRAM fit, the drafting decision, the pack,
  the run config. A start of an installed config needs none of that (Maya's own
  ``refresh_engine`` is a no-op while the source hash matches).

* **No private Python environment.** ``maya.py`` re-executes itself through ``maya.sh`` when it
  thinks it was started by hand, and ``maya.sh`` builds a ``.venv`` and pip-installs Maya's
  dependencies from PyPI -- unpinned, and it would ignore this environment. It decides that with
  ``sys.prefix == sys.base_prefix``, which is true in any conda env; ``MAYA_SH=1`` (the marker
  ``maya.sh`` sets itself) tells it the interpreter is already the right one, so the pixi
  packages are the ones used.

* **Files from the shared Hugging Face cache.** For a family whose files Maya publishes as a
  JSON manifest (``tools/hy4/download.json`` today) this downloads them at the pinned revision
  into ``~/.cache/huggingface/hub`` -- the same blobs ``llama-server -hf`` uses -- and symlinks
  them, under the names Maya's manifest expects, into ``<env>/opt/maya/models/<size>/``. Maya
  verifies them against the manifest's sizes and sha256 (once each) and writes the pack beside
  them. A family without such a manifest keeps Maya's own downloader, pointed at the same
  folder.

* **Prepare vs start.** A profile whose run config exists and whose settings did not move is
  started with ``--config``; anything else is prepared first. ``--force-setup`` ignores the
  record, ``--no-prepare`` refuses to prepare (start what is there or fail).

Two smaller ones:

* **Engine flags maya.py has no option for.** ``--kv`` (the attention cache's rows: Hy4-Flash's
  ``auto`` / ``f16`` / ``q8``), ``--kv-streaming`` and ``--kv-resident`` live in the run
  config's ``args``, and Maya's setup rewrites those from what it works out -- a value written
  there by hand is lost at the next prepare. This wrapper writes them into the config after
  every prepare, from the profile (``kv = q8`` in ``maya.ini``).

* **No browser.** ``maya.py`` appends ``--open`` to its server whenever it finds a display, and
  a start here is a background service: the dashboard is served either way, so ``DISPLAY`` and
  ``WAYLAND_DISPLAY`` are dropped from the environment the start inherits.

The port comes from ``maya.ini`` too: llama-server owns 9931 and Strata 8082, so these do not
collide. A port someone else owns is refused by ``start-maya.sh`` rather than taken over.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from maya_common import (
    CONFIG_FLAGS,
    MANIFESTS,
    PROFILE_ENV,
    START_FLAGS,
    config_for,
    configs,
    flag_value,
    has_flag,
    ini_path,
    llama_dir,
    maya_args,
    models_root,
    package_app_dir,
    prepare_signature,
    prepared_signature,
    quants,
    read_config,
    record_prepared,
    render,
    select_profile,
    selected_profile,
    signature_diff,
    split_model,
    without,
)


def say(msg: str = "") -> None:
    print(msg, flush=True)


def die(msg: str, hint: str | None = None) -> None:
    print(f"maya: {msg}", file=sys.stderr)
    if hint:
        print(f"      {hint}", file=sys.stderr)
    raise SystemExit(1)


# ---------------------------------------------------------------------------
#  the engine flags the profile owns
# ---------------------------------------------------------------------------
def without_args(args: list[str], flags: frozenset[str] | set[str]) -> list[str]:
    """A config's engine arguments without `flags` and the value each takes."""
    kept: list[str] = []
    i = 0
    while i < len(args):
        if args[i] in flags:
            i += 2  # (the flag and its value)
            continue
        kept.append(args[i])
        i += 1
    return kept


def pin_engine_args(config: Path, pairs: list[tuple[str, str | None]]) -> None:
    """Write the profile's `CONFIG_FLAGS` into the run config's `args`.

    `--kv`, `--kv-streaming` and `--kv-resident` are the engine's own options: maya.py has no
    flag for them, and its setup rewrites `args` from what it works out, so a value written
    there by hand does not survive the next prepare. They are written here instead, right
    after a prepare -- which is why they are part of the prepare signature (maya_common): a
    change in maya.ini prepares again and rewrites the config with the new value.
    """
    wanted = [(flag, value) for flag, value in pairs if flag in CONFIG_FLAGS]
    cfg = read_config(config)
    if cfg is None:
        return
    before = [str(a) for a in (cfg.get("args") or [])]
    args = without_args(before, CONFIG_FLAGS)
    for flag, value in wanted:
        args += [flag] if value is None else [flag, value]
    if args == before:
        return
    cfg["args"] = args
    config.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    pinned = " ".join(
        f"{flag} {value}" if value is not None else flag for flag, value in wanted
    )
    say(f"engine: {pinned or 'no pinned flags'} ({config.name})")


# ---------------------------------------------------------------------------
#  the model files
# ---------------------------------------------------------------------------
def local_name(rel: str) -> str:
    """A manifest path as the file name Maya keeps in the model folder: its Hub name, with a
    ``.gguf_file`` saved as the ``.gguf`` the pack and the engine read."""
    name = Path(rel).name
    return name[: -len("_file")] if name.endswith(".gguf_file") else name


def hub_blob(repo: str, revision: str, rel: str, size: int) -> Path:
    """One file of a Hub repo, downloaded at the pinned revision into the shared cache."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:  # pragma: no cover - the env always has it
        die("huggingface_hub is missing from this environment")
    path = Path(
        hf_hub_download(repo_id=repo, filename=rel, revision=revision or "main")
    )
    got = path.stat().st_size
    if size and got != size:
        die(f"{repo}/{rel}: {got} bytes, the manifest says {size}")
    return path.resolve()


def link_into(src: Path, dst: Path) -> None:
    """Symlink a Hub blob into the model folder, relative so the env survives being moved."""
    if dst.exists() or dst.is_symlink():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(os.path.relpath(src, dst.parent))


def hy4_plan(
    app: Path, key: str, pairs: list[tuple[str, str | None]]
) -> tuple[Path, list[tuple[str, str, str, int]], list[str]]:
    """Hy4-Flash's files for one size, as ``(model folder, [(repo, revision, path, size)],
    local names)`` -- what to fetch, in the order Maya's manifest lists it.

    The manifest is the single table of those files (``tools/hy4/download.json``): each size's
    trunk, the n-gram table every size shares, the size's DFly2 drafter, the MTP block when a
    profile drafts with it instead, and the vision tower's mmproj unless ``--no-vision``.
    """
    manifest = json.loads((app / "tools" / "hy4" / "download.json").read_text("utf-8"))
    full = quants(app).full_name("hy4", key)
    entry = (manifest.get("quants") or {}).get(full) or {}
    if not entry.get("files"):
        die(
            f"{full} is not published in this Maya version",
            "the sizes it does publish: "
            + ", ".join((manifest.get("quants") or {}) or ["none"]),
        )
    repo, revision = manifest["repo"], manifest.get("revision") or "main"
    wanted: list[tuple[str, str, str, int]] = [
        (repo, revision, rel, size) for rel, (size, _sha) in entry["files"].items()
    ]
    for rel, (size, _sha) in (manifest.get("ngram") or {}).items():
        wanted.append((repo, revision, rel, size))
    drafting = (flag_value(pairs, "--drafting") or "").lower()
    if drafting in ("dfly2", "on", "measure") or not drafting:
        for rel, (size, _sha) in (entry.get("drafter") or {}).items():
            wanted.append((repo, revision, rel, size))
    if drafting in ("mtp", "on"):
        for rel, (size, _sha) in (manifest.get("mtp") or {}).items():
            wanted.append((repo, manifest.get("mtp_revision") or revision, rel, size))
    if not has_flag(pairs, "--no-vision"):
        for rel, (size, _sha) in (manifest.get("vision") or {}).items():
            wanted.append((repo, revision, rel, size))
    return models_root() / full, wanted, [local_name(rel) for _r, _v, rel, _s in wanted]


def sync_model(app: Path, pairs: list[tuple[str, str | None]]) -> Path | None:
    """Put a profile's model files where Maya expects them, from the shared Hub cache.

    Returns the folder to hand ``maya.py --model-dir``, or None when this family's files are
    not in a manifest here and Maya should download them itself.
    """
    model = flag_value(pairs, "--model")
    split = split_model(app, model)
    if split is None:
        return None
    family, key = split
    if MANIFESTS.get(family) != "tools/hy4/download.json":
        return None
    folder, wanted, names = hy4_plan(app, key, pairs)
    missing = [name for name in names if not (folder / name).exists()]
    if missing:
        say(
            f"{folder}: linking {len(wanted)} files, "
            f"{sum(s for _r, _v, _p, s in wanted) / 1e9:.1f} GB from the Hub cache"
        )
        for repo, revision, rel, size in wanted:
            link_into(hub_blob(repo, revision, rel, size), folder / local_name(rel))
        missing = [name for name in names if not (folder / name).exists()]
        if missing:
            die(f"{folder}: missing after the link pass: {', '.join(missing)}")
    return folder


# ---------------------------------------------------------------------------
#  preparing a profile with the recipe's engine (no compiler in the environment)
# ---------------------------------------------------------------------------
def prepare(app: Path, args: list[str]) -> int:
    """Run Maya's own setup in this process, with the steps the package already did replaced.

    The three replacements are the whole difference to ``maya.py --setup``: no CUDA toolkit is
    asked for (the engine is compiled), nothing is pip-installed (the environment pins it), and
    the engine is not compiled (it is checked against the tree it was built from).
    """
    os.environ["MAYA_SH"] = (
        "1"  # (this *is* the right interpreter: see the module docstring)
    )
    sys.path.insert(0, str(app))
    sys.path.insert(0, str(app / "tools"))
    try:
        import maya
    except ImportError as exc:  # pragma: no cover - the env always has it
        die(
            f"cannot import Maya's own module from {app}: {exc}", "pixi install -e maya"
        )

    stamp = app / "build" / "MAYA-BUILD.json"
    engine = app / "build" / "maya-hy4"

    def build_step(a, pc, llama, target="maya", **_kwargs):
        """The recipe's engine, verified against the tree Maya is about to use."""
        if target != "maya-hy4":
            die(
                f"this package ships only the {target} engines it was built with (asked for {target})",
                "only Hy4-Flash profiles prepare here",
            )
        try:
            meta = json.loads(stamp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            die(
                f"{stamp} is missing or damaged: the engine the package built is not there",
                "pixi install -e maya",
            )
        src = maya.S.source_hash(maya.S.ENGINE_SOURCES)
        if meta.get("src") != src or target not in (meta.get("targets") or []):
            die(
                "the package's engine was not built from this app tree "
                f"({stamp}: src {meta.get('src')}, targets {meta.get('targets')}; tree {src})",
                "pixi install -e maya",
            )
        if not engine.is_file():
            die(f"{engine} is missing", "pixi install -e maya")
        say(
            f"engine: {engine} (compiled by the package for sm_{', sm_'.join(map(str, meta['archs']))})"
        )
        return meta

    def check_pc(a, family=""):
        """Maya's PC check, minus the toolkit and compiler questions it can no longer answer."""
        found = maya.S.gpus() or []
        if not found:
            maya.fail(
                "no NVIDIA GPU found (nvidia-smi did not answer)",
                "Maya's CUDA engines need one; the package is CUDA-only",
            )
        gpus = maya.choose_gpus(a, found, maya.MIN_CC, family)
        archs = sorted({int(g["arch"]) for g in gpus})
        maya.select_build_backend(
            "cuda"
        )  # (Maya's own check does this: build/, build/MAYA-BUILD.json)
        say(
            "GPUs: "
            + ", ".join(maya.gpu_label(g) for g in gpus)
            + f" (sm_{', sm_'.join(map(str, archs))})"
        )
        return {
            "backend": "cuda",
            "gpus": gpus,
            "archs": archs,
            "nvcc": None,
            "vcvars": None,
        }

    def tools_step(a, packages=None):
        """Python packages and llama.cpp's source: the environment and the package have both."""
        llama = llama_dir(app)
        if (
            not (llama / "ggml" / "CMakeLists.txt").is_file()
            or not (llama / "gguf-py").is_dir()
        ):
            die(
                f"{llama} is not the llama.cpp checkout the package ships",
                "pixi install -e maya",
            )
        say(f"llama.cpp: {llama} (the commit the package pins)")
        return llama

    maya.build_step = build_step
    maya.check_pc = check_pc
    maya.tools_step = tools_step

    argv = ["maya.py", *args]
    saved = sys.argv
    sys.argv = argv
    try:
        code = maya.main()
    except SystemExit as exc:  # Maya's fail() ends this way too
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.argv = saved
    return int(code or 0)


# ---------------------------------------------------------------------------
#  main
# ---------------------------------------------------------------------------
PRINT_KEYS = (
    "profile",
    "port",
    "host",
    "model",
    "context",
    "config",
    "app",
    "models",
    "args",
)


def print_key(key: str, pairs: list[tuple[str, str | None]], app: Path) -> int:
    model = flag_value(pairs, "--model")
    config = config_for(app, model)
    values = {
        "profile": select_profile(selected_profile()),
        "port": flag_value(pairs, "--port"),
        "host": flag_value(pairs, "--host"),
        "model": model,
        "context": flag_value(pairs, "--context"),
        "config": config.as_posix() if config else None,
        "app": app.as_posix(),
        "models": models_root().as_posix(),
        "args": " ".join(render(pairs)),
    }
    if key not in values:
        die(f"--print takes one of {', '.join(PRINT_KEYS)}")
    value = values[key]
    if value is None:
        return 1
    print(value)
    return 0


def main() -> int:
    argv = [a for a in sys.argv[1:] if a != "--"]
    print_key_wanted = None
    force_setup = False
    no_prepare = False
    rest: list[str] = []
    i = 0
    while i < len(argv):
        token = argv[i]
        flag, sep, inline = token.partition("=")
        takes_value = not sep and i + 1 < len(argv) and not argv[i + 1].startswith("--")
        if not token.startswith("--"):
            # a profile name is the shell scripts' business; a stray word here is a mistake
            die(f"unexpected argument {token!r}", "everything else goes after `--`")
        if flag == "--print":
            if sep:
                print_key_wanted = inline
                i += 1
            elif i + 1 < len(argv):
                print_key_wanted = argv[i + 1]
                i += 2
            else:
                die("--print needs a key", ", ".join(PRINT_KEYS))
            continue
        if flag == "--profile":
            if sep:
                os.environ[PROFILE_ENV] = inline
                i += 1
            elif i + 1 < len(argv):
                os.environ[PROFILE_ENV] = argv[i + 1]
                i += 2
            else:
                die("--profile needs a name")
            continue
        if flag == "--force-setup":
            force_setup = True
            i += 1
            continue
        if flag == "--no-prepare":
            no_prepare = True
            i += 1
            continue
        rest.append(token)
        if takes_value:
            rest.append(argv[i + 1])
            i += 2
        else:
            i += 1

    app = package_app_dir()
    pairs = maya_args(rest)
    if print_key_wanted is not None:
        return print_key(print_key_wanted, pairs, app)

    profile = select_profile(selected_profile())
    model = flag_value(pairs, "--model")
    if not model:
        die(
            f"{ini_path()}: profile {profile} has no `model`",
            "give it one, e.g. `model = hy4-flash-maya-s` (`pixi run maya-help` lists the ids)",
        )
    context = flag_value(pairs, "--context")
    if not context:
        die(
            f"{ini_path()}: profile {profile} has no `context`",
            "give it one, e.g. `context = 32768`",
        )
    port = flag_value(pairs, "--port")

    folder = sync_model(app, pairs)

    config = config_for(app, model)
    # the folder is part of the preparation: a different models root (MAYA_MODELS_DIR, a
    # recreated env) means the config's --model-dir and the pack paths inside it are stale
    signature = prepare_signature(
        [*pairs, ("--model-dir", folder.as_posix())] if folder is not None else pairs
    )
    recorded = prepared_signature(model)
    if force_setup:
        why = "forced"
    elif config is None:
        why = "no run config for this profile yet"
    elif recorded != signature:
        moved = signature_diff(recorded or [], signature)
        why = (
            f"the profile moved ({moved})"
            if moved
            else "no record of how it was prepared"
        )
    else:
        why = None

    # A start applies only maya.py's start-time flags to an installed config.  `--model-dir`
    # in particular must not appear there: maya.py reads it as "the files of a model you
    # already have", and without a family flag that means DeepSeek -- it would go and set up
    # maya-ds4 behind a Hy4-Flash profile.
    start_flags = [p for p in pairs if p[0] in START_FLAGS]
    prepare_flags = list(start_flags)
    if folder is not None:
        prepare_flags.append(("--model-dir", folder.as_posix()))

    if why is not None:
        if no_prepare:
            die(
                f"profile {profile} needs preparing ({why}) and --no-prepare was given",
                "run `pixi run install-maya <profile>`",
            )
        say(f"Preparing {profile} ({why})")
        args = [
            "--backend=cuda",
            "--yes",
            "--plain",
            "--setup",
            "--no-start",
            f"--model={model}",
            f"--context={context}",
            f"--llama-dir={llama_dir(app)}",
            *render(without(pairs, {"--no-start"} | CONFIG_FLAGS)),
            *render(prepare_flags),
        ]
        code = prepare(app, args)
        if code != 0:
            return code
        record_prepared(model, signature)
        config = config_for(app, model)
        if config is None:
            # the setup wrote another family's naming: take the newest config it wrote
            found = configs(app)
            config = found[0] if found else None
        if config is None:
            die("the setup finished but wrote no run config", "see the output above")
        say(f"Prepared: {config.name}")
        pin_engine_args(config, pairs)
        if has_flag(pairs, "--no-start"):
            say(f"Run `pixi run start-maya {profile}` to serve it.")
            return 0
    elif has_flag(pairs, "--no-start"):
        say(f"{profile} is prepared ({config.name}); nothing to do.")
        return 0
    else:
        say(f"Starting {profile} from {config.name}")

    args = [f"--config={config}", *render(start_flags)]
    if port:
        args.append(f"--port={port}")
    return run(app, args)


def run(app: Path, args: list[str]) -> int:
    """Hand over to Maya's own entry point, from the installed tree."""
    argv = [sys.executable, str(app / "maya.py"), *args]
    say("> " + " ".join(argv))
    env = dict(os.environ, MAYA_SH="1")  # see the module docstring
    # maya.py hands serve/server.py `--open` whenever it finds a display, and a start from a
    # task is a background service: nobody asked for a tab.  Only the automatic open goes --
    # the dashboard is served either way ("web_ui": false would take the page away too).
    env.pop("DISPLAY", None)
    env.pop("WAYLAND_DISPLAY", None)
    try:
        return subprocess.call(argv, cwd=app.as_posix(), env=env)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
