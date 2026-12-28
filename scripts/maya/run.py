#!/usr/bin/env python3
"""Run one Project Maya profile out of the pixi environment.

    pixi run maya-start Hy4.1                     # serve (prepares first if the profile is new)
    pixi run maya-install Hy4.1                   # prepare only: files, links, pack, config
    pixi run maya-start Hy4.1 -- --context 131072 # anything after `--` goes to maya.py
    python scripts/maya/run.py --print port     # what start.sh asks it

What this changes against calling ``maya.py`` directly:

* **Preparation without a compiler.** The recipe compiles the CUDA engines, so the environment
  carries no ``nvcc``, no ``g++`` and no CMake, and upstream's ``maya.py --setup`` would refuse
  to run.  Preparation imports the installed ``maya.py`` and replaces exactly the three steps
  the package already did -- the PC check's toolkit questions (``check_pc``), the pip step
  (``tools_step``) and the engine build (``build_step``, which verifies the recipe's
  ``build/MAYA-BUILD.json`` against the tree's source hash) -- then calls Maya's own ``main()``.
  The GPU choice, the VRAM fit, the drafting decision, the pack and the run config stay
  upstream's.  A start of an installed config needs none of that: ``refresh_engine`` is a
  no-op while the source hash matches, so a start can never bypass the recipe silently.
* **No private Python environment.** ``maya.py`` re-executes itself through ``maya.sh`` when
  ``sys.prefix == sys.base_prefix``, true in any conda env, and ``maya.sh`` would build a
  ``.venv`` and pip-install unpinned dependencies.  ``MAYA_SH=1``, the marker ``maya.sh`` sets
  itself, says the interpreter is already the right one.
* **Files from the shared Hugging Face cache.** A family whose files Maya publishes as a JSON
  manifest (``tools/hy4/download_41.json`` today) is fetched at the pinned revision into
  ``~/.cache/huggingface/hub`` and symlinked under the names the manifest expects into
  ``<env>/opt/maya/models/<size>/``; Maya verifies sizes and sha256 and writes the pack beside
  them.  A family without such a manifest keeps Maya's own downloader.
* **Prepare vs start.** A profile whose run config exists and whose settings did not move is
  started with ``--config``; anything else is prepared first.  ``--force-setup`` ignores the
  record, ``--no-prepare`` refuses to prepare.
* **Engine flags maya.py has no option for.** ``--kv``, ``--kv-streaming`` and
  ``--kv-resident`` live in the run config's ``args``, and Maya's setup rewrites those from
  what it works out, so the wrapper writes them in after every prepare.
* **No browser.** ``maya.py`` appends ``--open`` whenever it finds a display, and a start here
  is a background service, so ``DISPLAY`` and ``WAYLAND_DISPLAY`` are dropped.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from common import (
    CONFIG_FLAGS,
    MANIFESTS,
    PROFILE_ENV,
    START_FLAGS,
    config_for,
    configs,
    configure_backend,
    flag_value,
    has_flag,
    ini_path,
    llama_dir,
    maya_args,
    models_root,
    normalize_backend,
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


def single_gpu_as_gpu(
    pairs: list[tuple[str, str | None]],
) -> list[tuple[str, str | None]]:
    """Maya's CUDA path accepts one card in --gpus, its HIP path only in --gpu."""
    out: list[tuple[str, str | None]] = []
    for flag, value in pairs:
        if flag == "--gpus" and value is not None and "," not in value:
            out.append(("--gpu", value.strip()))
        else:
            out.append((flag, value))
    return out


def _override_gfx1150(maya):
    """Apply the owner-approved gfx1150 override for the current Maya process."""
    if os.environ.get("MAYA_ALLOW_GFX1150") != "1":
        return lambda: None
    real_archs = maya.HIP_ARCHS
    real_unified = maya.hip_unified_memory
    maya.HIP_ARCHS = tuple(dict.fromkeys([*real_archs, "gfx1150"]))

    def unified_with_override(g):
        return g.get("arch") == "gfx1150" or real_unified(g)

    maya.hip_unified_memory = unified_with_override

    def restore():
        maya.HIP_ARCHS = real_archs
        maya.hip_unified_memory = real_unified

    return restore


def pin_engine_args(config: Path, pairs: list[tuple[str, str | None]]) -> None:
    """Write the profile's `CONFIG_FLAGS` into the run config's `args`.

    Maya's setup rewrites `args` from what it works out, so a value written there by hand
    does not survive the next prepare.  They are part of the prepare signature (common): a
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


def local_name(rel: str) -> str:
    """A manifest path as the file name Maya keeps in the model folder: its Hub name, with a
    ``.gguf_file`` saved as the ``.gguf`` the pack and the engine read."""
    name = Path(rel).name
    return name[: -len("_file")] if name.endswith(".gguf_file") else name


def hub_name(rel: str) -> str:
    """A manifest path as the Hub's own file name, used where Maya expects the original
    name -- Qwen4's engram table is a ``.gguf_file``, not a ``.gguf``."""
    return Path(rel).name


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
    """Symlink a Hub blob into the model folder, relative so the env survives being moved.

    A link whose target was pruned from the cache is replaced, not kept as a broken
    path: a cache clean must be repairable by a plain `maya-install`.
    """
    if dst.is_symlink():
        if dst.resolve() == src.resolve():
            return
        dst.unlink()
    elif dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(os.path.relpath(src, dst.parent))


def prune_links(folder: Path, keep: list[str]) -> None:
    """Drop the folder's links to files this profile no longer uses.

    Maya's setup picks a side file by its name in this folder, so a link left behind by an
    earlier choice (another quant's engram table, the previous MTP file, a vision tower
    after ``no-vision``) would be taken for the current one. Only links are removed: a
    real file in there is the owner's.
    """
    wanted = set(keep)
    if not folder.is_dir():
        return
    for path in sorted(folder.iterdir()):
        if path.is_symlink() and path.name not in wanted:
            path.unlink()


def hy4_plan(
    app: Path, key: str, pairs: list[tuple[str, str | None]]
) -> tuple[Path, list[tuple[str, str, str, int]], list[str]]:
    """Hy4.1-Flash's files for one size, as ``(model folder, [(repo, revision, path, size)],
    local names)`` -- what to fetch, in the order Maya's manifest lists it.

    The manifest (``tools/hy4/download_41.json``) names each size's trunk, the n-gram table and
    BF16 row scales every size shares, the shared DFly2.1 drafter, the MTP block when a profile
    drafts with it instead, and the vision tower's mmproj unless ``--no-vision``.
    """
    manifest = json.loads((app / MANIFESTS["hy4"]).read_text("utf-8"))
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
    for rel, (size, _sha) in (manifest.get("engram_scales") or {}).items():
        wanted.append((repo, revision, rel, size))
    drafting = (flag_value(pairs, "--drafting") or "").lower()
    if drafting in ("dfly2", "on", "measure") or not drafting:
        per_size = entry.get("drafter") or {}
        shared = not per_size and bool(manifest.get("drafter"))
        files = per_size or (manifest.get("drafter") or {})
        rev = manifest.get("drafter_revision") or revision if shared else revision
        for rel, (size, _sha) in files.items():
            wanted.append((repo, rev, rel, size))
    if drafting in ("mtp", "on"):
        for rel, (size, _sha) in (manifest.get("mtp") or {}).items():
            wanted.append((repo, manifest.get("mtp_revision") or revision, rel, size))
    if not has_flag(pairs, "--no-vision"):
        for rel, (size, _sha) in (manifest.get("vision") or {}).items():
            wanted.append((repo, revision, rel, size))
    return models_root() / full, wanted, [local_name(rel) for _r, _v, rel, _s in wanted]


def qwen4_plan(
    app: Path, key: str, pairs: list[tuple[str, str | None]]
) -> tuple[Path, list[tuple[str, str, str, int]], list[str]]:
    """Qwen4-35B-A3B's unsloth GGUF and side files for one quant.

    Every file comes from unsloth's repo at the manifest's pins: the two shards are the
    blobs llama-server reads, and the draft head (and the vision tower, when the profile
    keeps it) are the files unsloth hosts beside them.  Nothing is downloaded into a
    second repository, and everything is symlinked into one flat model folder, which is
    where Maya's ``local_path()`` finds a file whose repo-relative folder is absent.
    """
    manifest = json.loads(
        (app / "tools" / "qwen4" / "download.json").read_text("utf-8")
    )
    table = quants(app)
    name = next(
        (n for n in manifest.get("quants") or {} if n.lower() == str(key).lower()),
        str(key).upper(),
    )
    entry = (manifest.get("quants") or {}).get(name) or {}
    if not entry.get("files"):
        die(
            f"{name} is not published in this Maya version",
            "the quants it does publish: "
            + ", ".join(sorted(manifest.get("quants") or {})),
        )
    repo, revision = manifest["repo"], manifest.get("revision") or "main"
    folder = models_root() / (
        table.full_name("qwen4moe", key) or f"Qwen4-35B-A3B-{name}"
    )
    wanted: list[tuple[str, str, str, int]] = []
    names: list[str] = []

    def add(repo_id: str, rev: str, hub: str, local: str, size: int) -> None:
        """One Hub file, under the name Maya's setup looks for in the model folder."""
        wanted.append((repo_id, rev, hub, size))
        names.append(local)

    # The quant's own shards: shard 1 is the trunk, shard 2 the per-layer n-gram table.
    for rel, (size, _sha) in entry["files"].items():
        add(repo, revision, f"{name}/{rel}", rel, size)

    # A split unsloth quant carries its own n-gram table in the last part, which is the
    # file the engines read: `--qwen4moe-engram own` and no copy at all.  Anything else
    # (including Maya's default, the quant's own type taken from the repo's engram/
    # folder) is a separate table file, linked from the same cache entry.
    table_type = flag_value(pairs, "--qwen4moe-engram")
    if table_type is None:
        table_type = str(entry.get("ngram_type") or "")
    if table_type and table_type.lower() != "own":
        rel = f"engram/Qwen4-35B-A3B-engram-{table_type.upper()}.gguf_file"
        spec = ((manifest.get("engram") or {}).get("files") or {}).get(hub_name(rel))
        if spec:
            add(repo, revision, rel, hub_name(rel), spec[0])

    drafting = (flag_value(pairs, "--drafting") or "auto").lower()
    mtp_choice = (flag_value(pairs, "--qwen4moe-mtp") or "q8").lower()
    if drafting != "off" and mtp_choice == "q8":
        drafter = manifest.get("mtp_drafter") or manifest.get("mtp") or {}
        # The updated head is hosted unchanged in both repos; use unsloth's copy so the
        # bytes stay in the one cache entry llama-server downloads from.  Its manifest
        # name (`...-20261207-Q8_0.gguf`) is what Maya's setup looks for.
        source_repo = drafter.get("source_repo") or repo
        source_revision = drafter.get("source_revision") or revision
        source_path = drafter.get("source_path")
        for local, (size, _sha) in (drafter.get("files") or {}).items():
            hub = source_path or (
                local if "/" in local else f"{drafter.get('folder', 'MTP')}/{local}"
            )
            add(source_repo, source_revision, hub, local_name(local), size)

    if not has_flag(pairs, "--no-vision"):
        vision = manifest.get("vision") or {}
        kind = flag_value(pairs, "--qwen4moe-vision") or "F16"
        if kind and kind.lower() != "off":
            rel = kind if str(kind).endswith(".gguf") else f"mmproj-{kind}.gguf"
            spec = (vision.get("files") or {}).get(rel)
            if spec:
                add(
                    vision.get("repo") or repo,
                    vision.get("revision") or revision,
                    rel,
                    local_name(rel),
                    spec[0],
                )
    return folder, wanted, names


def sync_model(app: Path, pairs: list[tuple[str, str | None]]) -> Path | None:
    """Put a profile's model files where Maya expects them, from the shared Hub cache.

    Returns the folder to hand ``maya.py --model-dir``, or None when Maya should download
    this family's files itself.
    """
    model = flag_value(pairs, "--model")
    split = split_model(app, model)
    if split is None:
        return None
    family, key = split
    if MANIFESTS.get(family) == "tools/qwen4/download.json":
        folder, wanted, names = qwen4_plan(app, key or "", pairs)
    elif MANIFESTS.get(family) == "tools/hy4/download_41.json":
        folder, wanted, names = hy4_plan(app, key or "", pairs)
    else:
        return None
    missing = [name for name in names if not (folder / name).exists()]
    if missing:
        say(
            f"{folder}: linking {len(wanted)} files, "
            f"{sum(s for _r, _v, _p, s in wanted) / 1e9:.1f} GB from the Hub cache"
        )
        for (repo, revision, rel, size), name in zip(wanted, names):
            link_into(hub_blob(repo, revision, rel, size), folder / name)
        missing = [name for name in names if not (folder / name).exists()]
        if missing:
            die(f"{folder}: missing after the link pass: {', '.join(missing)}")
    prune_links(folder, names)
    return folder


def prepare(app: Path, args: list[str], selected: str) -> int:
    """Run Maya's own setup in this process, with the steps the package already did replaced.

    The three replacements are the whole difference to ``maya.py --setup``: no CUDA toolkit is
    asked for (the engine is compiled), nothing is pip-installed (the environment pins it), and
    the engine is not compiled (it is checked against the tree it was built from).
    """
    os.environ["MAYA_SH"] = (
        "1"  # the marker maya.sh sets itself: see the module docstring
    )
    sys.path.insert(0, str(app))
    sys.path.insert(0, str(app / "tools"))
    environment = "maya-rocm" if selected == "hip" else "maya-cuda"
    try:
        import maya
    except ImportError as exc:  # pragma: no cover - the env always has it
        die(
            f"cannot import Maya's own module from {app}: {exc}",
            f"pixi install -e {environment}",
        )

    restore_override = _override_gfx1150(maya) if selected == "hip" else lambda: None
    original_check_pc = maya.check_pc
    maya.select_build_backend(selected)
    build = app / ("build-hip" if selected == "hip" else "build")
    stamp = build / "MAYA-BUILD.json"
    engines = {name: build / name for name in ("maya-hy4", "maya-qwen4moe")}

    def build_step(a, pc, llama, target="maya", **_kwargs):
        """The recipe's engine, verified against the tree Maya is about to use."""
        if target not in engines:
            die(
                f"this package ships no {target} engine",
                "this env carries " + ", ".join(sorted(engines)),
            )
        engine = engines[target]
        try:
            meta = json.loads(stamp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            die(
                f"{stamp} is missing or damaged: the engine the package built is not there",
                f"pixi install -e {environment}",
            )
        src = maya.S.source_hash(maya.S.ENGINE_SOURCES)
        if meta.get("src") != src or target not in (meta.get("targets") or []):
            die(
                "the package's engine was not built from this app tree "
                f"({stamp}: src {meta.get('src')}, targets {meta.get('targets')}; tree {src})",
                f"pixi install -e {environment}",
            )
        if meta.get("backend", "cuda") != selected:
            die(f"{stamp} is a {meta.get('backend', 'cuda')} build, not {selected}")
        if selected == "hip":
            wanted = set(pc.get("archs") or [])
            if not wanted <= set(meta.get("archs") or []):
                die(
                    f"the HIP engine has {meta.get('archs')}, but this profile needs "
                    f"{sorted(wanted)}",
                    "rebuild with MAYA_HIP_ARCHITECTURES containing every needed gfx target",
                )
            if meta.get("rocm") != pc.get("rocm"):
                die(
                    f"the HIP engine uses ROCm {meta.get('rocm')}, not {pc.get('rocm')}",
                    "rebuild with MAYA_ROCM_PATH set to the system ROCm in use",
                )
        if not engine.is_file():
            die(
                f"{engine} is missing",
                f"pixi install -e {environment}",
            )
        label = (
            ", ".join(meta.get("archs") or [])
            if selected == "hip"
            else "sm_" + ", sm_".join(map(str, meta.get("archs") or []))
        )
        say(f"engine: {engine} (compiled by the package for {label})")
        return meta

    def check_pc(a, family="glm", gguf=False, ds4_quant="exl3"):
        """Maya's PC check without runtime toolkit installation or compilation."""
        if selected == "hip":
            # Upstream's HIP check still does all GPU, ROCm and BLAS-kernel probes.
            # Its final `shutil.which("c++")` question is obsolete here: build_step
            # above replaces compilation, so satisfy only that presence probe while
            # delegating every other lookup to the real one.
            real_which = maya.shutil.which

            def which(name):
                if name == "c++":
                    return real_which(name) or "recipe-build-host-compiler"
                return real_which(name)

            maya.shutil.which = which
            try:
                return original_check_pc(a, family, gguf, ds4_quant)
            finally:
                maya.shutil.which = real_which

        found = maya.S.gpus() or []
        if not found:
            maya.fail(
                "no NVIDIA GPU found (nvidia-smi did not answer)",
                "this is the CUDA environment; use maya-rocm for an AMD GPU",
            )
        gpus = maya.choose_gpus(a, found, maya.MIN_CC, family)
        archs = sorted({int(g["arch"]) for g in gpus})
        maya.select_build_backend("cuda")  # Maya's own check does this too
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
                f"pixi install -e {environment}",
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
        restore_override()
    return int(code or 0)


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
            # profile names are the shell scripts' business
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
    requested_backend = flag_value(pairs, "--backend")
    if has_flag(pairs, "--backend") and requested_backend is None:
        die("--backend needs cuda or rocm/hip")
    selected = configure_backend(app)
    if (
        requested_backend is not None
        and normalize_backend(requested_backend) != selected
    ):
        die(
            f"--backend={requested_backend} does not match this environment's "
            f"{selected} backend; use the matching maya-cuda/maya-rocm task"
        )
    pairs = single_gpu_as_gpu(without(pairs, {"--backend"}))
    if print_key_wanted is not None:
        return print_key(print_key_wanted, pairs, app)

    profile = select_profile(selected_profile())
    model = flag_value(pairs, "--model")
    if not model:
        die(
            f"{ini_path()}: profile {profile} has no `model`",
            "give it one, e.g. `model = hy4.1-flash-maya-s` (`pixi run maya-help` lists the ids)",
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
    # recreated env) leaves the config's --model-dir and the pack paths inside it stale
    signature_pairs = list(pairs)
    if selected == "hip":
        signature_pairs.append(("--backend", "hip"))
    if folder is not None:
        signature_pairs.append(("--model-dir", folder.as_posix()))
    signature = prepare_signature(signature_pairs)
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
    # is a preparation flag, never a start one: maya.py reads it as "the files of a model you
    # already have", and without a family flag that means DeepSeek -- a Hy4.1-Flash start would
    # go and set up maya-ds4.
    start_flags = [p for p in pairs if p[0] in START_FLAGS]
    prepare_flags = list(start_flags)
    if folder is not None:
        prepare_flags.append(("--model-dir", folder.as_posix()))

    if why is not None:
        if no_prepare:
            die(
                f"profile {profile} needs preparing ({why}) and --no-prepare was given",
                "run `pixi run maya-install <profile>`",
            )
        say(f"Preparing {profile} ({why})")
        args = [
            f"--backend={selected}",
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
        code = prepare(app, args, selected)
        if code != 0:
            return code
        record_prepared(model, signature)
        config = config_for(app, model)
        if config is None:
            # The setup wrote another family's naming: take the newest config for
            # this backend, never a CUDA config left by another environment.
            found = [
                path
                for path in configs(app)
                if normalize_backend(
                    str((read_config(path) or {}).get("backend", "cuda"))
                )
                == selected
            ]
            config = found[0] if found else None
        if config is None:
            die("the setup finished but wrote no run config", "see the output above")
        say(f"Prepared: {config.name}")
        pin_engine_args(config, pairs)
        if has_flag(pairs, "--no-start"):
            say(f"Run `pixi run maya-start {profile}` to serve it.")
            return 0
    elif has_flag(pairs, "--no-start"):
        say(f"{profile} is prepared ({config.name}); nothing to do.")
        return 0
    else:
        say(f"Starting {profile} from {config.name}")

    args = [f"--backend={selected}", f"--config={config}", *render(start_flags)]
    if port:
        args.append(f"--port={port}")
    return run(app, args, selected)


def verify_start(app: Path, args: list[str], selected: str) -> None:
    """Refuse stale or unpackaged engines instead of letting upstream compile them."""
    config_arg = next((a for a in args if a.startswith("--config=")), None)
    if config_arg is None:
        die("no installed config was supplied for startup")
    config = Path(config_arg.split("=", 1)[1])
    try:
        cfg = json.loads(config.read_text(encoding="utf-8-sig"))
        sys.path.insert(0, str(app))
        sys.path.insert(0, str(app / "tools"))
        import maya

        maya.select_build_backend(selected)
        exe = Path(cfg["exe"])
        if not exe.is_absolute():
            exe = app / exe
        exe = exe.resolve()
        allowed = {maya.HY4_EXE.resolve(), maya.QWEN4_EXE.resolve()}
        if exe not in allowed:
            die(
                "this package ships only maya-hy4 and maya-qwen4moe; refusing to compile "
                f"another engine for {exe}",
                f"pixi install -e maya-{'rocm' if selected == 'hip' else 'cuda'}",
            )
        meta = maya.read_json(maya.STAMP) or {}
        src = maya.S.source_hash(maya.S.ENGINE_SOURCES)
        if meta.get("src") != src or exe.name not in (meta.get("targets") or []):
            die(
                "the packaged engine is stale or does not contain this target",
                f"pixi install -e maya-{'rocm' if selected == 'hip' else 'cuda'}",
            )
        if meta.get("backend", "cuda") != selected:
            die(
                f"{maya.STAMP} is a {meta.get('backend', 'cuda')} build, not {selected}"
            )
        if not exe.is_file():
            die(f"the packaged engine is missing: {exe}")
        if cfg.get("backend") and normalize_backend(str(cfg["backend"])) != selected:
            die(f"{config} is a {cfg['backend']} config, not {selected}")
        if cfg.get("mixed_gpus"):
            die("mixed-GPU starts are not supported by the packaged single-GPU engines")
    except SystemExit:
        raise
    except (ImportError, KeyError, OSError, ValueError) as exc:
        die(f"cannot verify the installed Maya engine: {exc}")


def run(app: Path, args: list[str], selected: str) -> int:
    """Run Maya in-process so the backend override covers setup and startup."""
    verify_start(app, args, selected)
    sys.path.insert(0, str(app))
    sys.path.insert(0, str(app / "tools"))
    try:
        import maya
    except ImportError as exc:
        die(f"cannot import Maya's own module from {app}: {exc}")
    restore_override = _override_gfx1150(maya) if selected == "hip" else lambda: None
    saved_argv = sys.argv
    saved_cwd = os.getcwd()
    saved_env = {
        key: os.environ.get(key) for key in ("MAYA_SH", "DISPLAY", "WAYLAND_DISPLAY")
    }
    os.environ["MAYA_SH"] = "1"
    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)
    sys.argv = [str(app / "maya.py"), *args]
    say("> " + " ".join(sys.argv))
    os.chdir(app)
    try:
        code = maya.main()
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    except KeyboardInterrupt:
        return 130
    finally:
        sys.argv = saved_argv
        os.chdir(saved_cwd)
        restore_override()
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    return int(code or 0)


if __name__ == "__main__":
    sys.exit(main())
