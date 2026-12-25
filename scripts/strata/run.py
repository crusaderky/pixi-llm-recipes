#!/usr/bin/env python3
"""Start Strata out of the conda package, with pixi owning the dependencies.

setup.py assumes a plain ``./setup.sh`` checkout. What this replaces:

* **Its command line.** The selected profile of ``strata.ini`` is the command line; a task
  names the profile positionally or through ``STRATA_PROFILE``, and a command line after
  ``--`` plus the ``STRATA_*`` variables override it, in that order.
* **Dependencies.** ``pip_install`` becomes a check that the recipe's packages are
  importable: installing into a conda prefix is the one thing this integration must not do.
  The CUDA libraries the engine links come from conda, so NVIDIA's wheels are not needed.
* **The model files.** Fetched into ``~/.cache/huggingface/hub`` at the revision setup.py
  pins and handed over as ``--gguf-dir``, a folder of symlinks, so llama.cpp and Strata read
  the same blobs. Never passed to a native family (Inkling-2-Mini, Hy4-Flash, Ling-3.2-Air):
  setup.py downloads and verifies those ``.strata`` builds itself, and their files and engine
  component are watched so a deleted build re-prepares once.
* **The MTP build inputs.** ``tensors/`` and the GGUF packed from it (~5 GB) are checked
  against the pinned SHA256s and deleted once ``rt/`` exists; setup.py re-fetches them if it
  ever rebuilds the layer. ``keep-mtp-inputs`` in strata.ini keeps them.
* **The DFlash2 drafter.** setup.py leaves it to ``strata drafting fetch``, a subcommand of a
  CLI this recipe does not package, so ``drafter = dflash2`` prepared a model with no drafter.
  It is fetched here, on ``strata-install`` and on a start. Muse-Glimmer 1.5 instead names its
  DFlash-2 GGUF with ``--mtp on`` and expects it beside the model in ``--gguf-dir``, so its
  drafter and mmproj are symlinked there from the Hub cache too.
* **The compile.** The recipe compiles the engine and the runtime env carries no compiler,
  so ``install_build_tools`` fails instead of reaching setup.py's sudo prompt.

Sampling is not this wrapper's: ``serve/server.py`` applies the model card's own
``MODEL_CARD_SAMPLING``, so a sampling key in strata.ini does nothing.

The expert pack, the MTP draft layer and the run config stay setup.py's. Data lives under
``~/.cache/strata-data`` for every backend; an explicit ``--data-dir`` still wins. Run
configs stay under
``$CONDA_PREFIX/opt/strata/terminal``. Strata's other per-user folders are redirected under
the prefix (``XDG_CONFIG_HOME``, ``XDG_DATA_HOME``, ``XDG_STATE_HOME``).

    python scripts/strata/run.py               # prepare if needed, then start the profile
    python scripts/strata/run.py --no-start    # prepare only, do not start
    python scripts/strata/run.py --print port  # the port strata.ini says, nothing else
    pixi run strata-start QFN -- --calibrate   # anything unknown is forwarded to setup.py

setup.py's start path hands its run config's engine arguments to the engine verbatim, so a
flag read only by its setup path does nothing on a start. The part of the command line it
reads only when preparing is recorded per model under ``<data-dir>/prepared/<tag>.json``,
and a change to it in strata.ini re-prepares once. ``context`` and ``drafter`` are applied
to the run config itself instead, so strata.ini can change them without that: setup.py reads
``--drafter`` only to decide what to download, and the server's ``auto`` (a config without
the key) swaps DFlash2 for the MTP as soon as ``parallel`` asks for more than one slot.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

from common import (
    INSTALL_FLAGS,
    PRINT_RESOLVERS,
    WRAPPER_FLAGS,
    app_dir,
    config_flag,
    configure_backend,
    family_table,
    flag_name,
    flag_value,
    glimmer_component,
    has_flag,
    ini_path,
    load_setup,
    normalize_backend,
    parse_args,
    pin_context,
    pin_drafting,
    pin_kv,
    pin_kv_offload,
    prepare_signature,
    prepared_args,
    q4_lite_component,
    record_prepared,
    render,
    run_setup,
    signature_diff,
    strata_args,
    without,
)

#: A pinned file URL as setup.py builds it: <endpoint>/<owner>/<repo>/resolve/<sha>/<path>
RESOLVE_URL = re.compile(
    r"^(?P<endpoint>https?://[^/]+)/(?P<repo>[^/]+/[^/]+)/resolve/"
    r"(?P<revision>[0-9a-f]{40})/(?P<path>.+)$"
)
#: The MTP draft layer's build inputs: the raw tensors `tools/mtp_fetch.py` range-reads out
#: of the BF16 checkpoint (~5 GB) and the GGUF `tools/mtp_pack.py` packs from them. The
#: engine loads neither -- `--mtp` takes the `rt/` folder `tools/mtp_rt.py` writes.
MTP_INPUTS = ("tensors", "mtp-q2_0.gguf")


def redirect_writes(prefix: Path) -> None:
    """Keep the folders Strata derives from the environment inside this env's prefix.

    Model files, packs and the Hub cache stay in ``~/.cache``.
    """
    for name, folder in (
        ("XDG_CONFIG_HOME", ".config"),
        ("XDG_DATA_HOME", ".local/share"),
        ("XDG_STATE_HOME", ".local/state"),
    ):
        os.environ[name] = str(prefix / folder)


def applies(line: str) -> bool:
    """Is this requirement line meant for this platform?  requirements.txt carries
    `colorama==4.0.6; sys_platform == "win32"`, which no Linux env installs."""
    if ";" not in line:
        return True
    try:
        from packaging.markers import InvalidMarker, Marker
    except ImportError:  # packaging is not installed (it comes in with huggingface_hub)
        return True
    try:
        return bool(Marker(line.split(";", 1)[1].strip()).evaluate())
    except InvalidMarker:  # a marker we cannot read: assume it applies
        return True


def replace_pip(setup: ModuleType) -> None:
    """setup.py's pip step, replaced: conda's packages are the same ones, already there."""

    def pip_install(packages, what):
        wanted = [line for line in packages if applies(line)]
        missing = [
            name for name in map(setup.req_name, wanted) if not setup._installed(name)
        ]
        if missing:
            setup.warn(
                f"{what}: {', '.join(missing)} installed neither by conda nor by pip -- add "
                "them to the run requirements in pixi-recipes/strata/recipe.yaml"
            )
        else:
            setup.ok(f"{what} (conda)")

    setup.pip_install = pip_install


def replace_build_tools(setup: ModuleType, root: Path, selected: str) -> None:
    """Replace every runtime compile path with a check of the recipe's engine.

    CUDA reaches ``install_build_tools``. HIP reaches ``build_engine_hip`` directly;
    replacing only the former would let upstream download a ROCm SDK or compile again.
    """
    environment = "strata-rocm" if selected == "hip" else "strata-cuda"

    def install_build_tools(gpu, yes):
        setup.fail(
            "the installed engine does not match its sources, and compiling it here needs "
            f"the {selected.upper()} toolchain this env does not carry",
            f"rebuild the recipe (`pixi install -e {environment}`): the sources the recipe "
            "installs and the ones setup.py's ENGINE_SOURCES hashes have drifted apart",
        )

    setup.install_build_tools = install_build_tools
    if selected != "hip":
        return

    eng = root / "terminal" / "engine"
    if not eng.is_dir():
        eng = root / "engine"

    def build_engine_hip(gpu, llama, vision="none"):
        """Verify the packaged HIP engine and its optional CPU/GPU picture readers."""
        try:
            meta = json.loads((eng / "BUILD.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = {}
        problems = []
        if meta.get("backend") != "hip":
            problems.append("BUILD.json is not a HIP engine")
        if meta.get("src") != setup.source_hash(setup.ENGINE_SOURCES):
            problems.append("the engine source hash does not match this app tree")
        if not (eng / setup.EXE).is_file():
            problems.append(f"{setup.EXE} is missing")
        wanted = setup.arch_names(gpu.get("archs") or [gpu.get("arch") or ""])
        built = setup.arch_names(meta.get("archs"))
        if not set(wanted) <= set(built):
            problems.append(
                f"the engine has {', '.join(built) or 'no architectures'}; this profile needs "
                f"{', '.join(wanted) or 'unknown'}"
            )
        floor = setup.cpu_floor(setup.cpu_info()[1])
        if (meta.get("isa_floor") or "") != floor:
            problems.append(
                f"this is the normal AVX2 engine, but this CPU needs ISA floor {floor!r}"
            )
        if vision != "none":
            if not (eng / setup.VEXE).is_file() or meta.get(
                "vision_src"
            ) != setup.source_hash(setup.VISION_SOURCES):
                problems.append("the CPU picture reader is missing or stale")
            if vision == "gpu":
                if not (eng / setup.HVEXE).is_file():
                    # Upstream deliberately keeps the CPU reader as the HIP fallback.
                    setup.warn(
                        "the HIP picture reader is not packaged; pictures use the CPU reader"
                    )
                elif not set(wanted) <= set(setup.arch_names(meta.get("vision_archs"))):
                    problems.append("the HIP picture reader architectures do not match")
        if problems:
            setup.fail(
                "the packaged HIP engine cannot serve this preparation: "
                + "; ".join(problems),
                f"rebuild with `pixi install -e {environment}`"
                + (
                    " and STRATA_HIP_ARCHITECTURES containing " + ", ".join(wanted)
                    if wanted
                    else ""
                ),
            )
        return eng

    setup.build_engine_hip = build_engine_hip


def own_path_table(setup: ModuleType) -> dict:
    """The families setup.py gives an engine path of their own.  ``PREVIEW_FAMILIES`` is
    upstream's alias for the same table, so either name is accepted."""
    return (
        getattr(setup, "OWN_PATH_FAMILIES", None)
        or getattr(setup, "PREVIEW_FAMILIES", None)
        or {}
    )


def resolve_family(setup: ModuleType, family: str) -> str:
    """The family as setup.py spells it, or the choices it would have offered."""
    known = {name.lower(): name for name in family_table(setup)}
    if family.lower() not in known:
        sys.exit(f"family {family!r}: setup.py knows {', '.join(family_table(setup))}")
    family = known[family.lower()]
    if family in getattr(setup, "HY4_FAMILIES", {}):
        # a native build: setup.py downloads and verifies it itself
        return family
    if family_table(setup)[family].get("ready"):
        # ready-made Strata packs (`nvfp4`) from a third-party repository: no GGUF shards to
        # fetch, so the --gguf-dir path this wrapper builds has nothing to walk
        sys.exit(
            f"family {family!r} ships ready-made Strata packs, not GGUF shards: this wrapper "
            "prepares the model files itself, and has no path for a pack it does not build"
        )
    return family


def resolve_model(setup: ModuleType, family: str, model: str) -> str:
    """The quant, checked against the family that ships it.

    A pack family lists its sizes in ``MODELS``; an own-path family carries its own
    ``models`` table instead, which is what its ``install_own_path`` reads.
    """
    fam = family_table(setup)[family]
    table = fam.get("models") or setup.MODELS
    known = {name.lower(): name for name in table}
    if model.lower() not in known:
        # MODELS holds every family's sizes; list only the ones this family ships
        offered = [
            name
            for name, meta in table.items()
            if table is not setup.MODELS
            or family in meta.get("families", ("qwen", "swift"))
        ]
        sys.exit(f"model {model!r}: {family} offers {', '.join(offered)}")
    model = known[model.lower()]
    if table is setup.MODELS:
        families = setup.MODELS[model].get("families", ("qwen", "swift"))
        if family not in families:
            sys.exit(
                f"model {model!r} exists only for {', '.join(families)}, not {family!r}"
            )
    return model


def model_base(setup: ModuleType, fam: dict, model: str) -> str:
    """The Hugging Face folder this model's shards come from: setup.py's own ``model_hf``.

    It applies a model's own ``revision`` and ``quant`` substitutions; a family's ``{q}``
    template alone would fetch the wrong revision.
    """
    model_hf = getattr(setup, "model_hf", None)
    if model_hf is not None:
        return model_hf(fam, model)
    return fam["hf"].format(q=model)


def qwen4_table(setup: ModuleType) -> dict:
    """Strata 0.2.26's Qwen4-35B-A3B family, absent from older releases."""
    return getattr(setup, "QWEN4_FAMILIES", None) or {}


def qwen4_gguf_build(setup: ModuleType, family: str, model: str) -> bool:
    """Is this build Unsloth's GGUF, read from the shared Hub cache rather than downloaded
    as a `.strata` file?"""
    infos = getattr(setup, "qwen4_family", None)
    return (
        family in qwen4_table(setup)
        and infos is not None
        and model in infos.GGUF_BUILDS
    )


def cached_blob(repo: str, revision: str, path: str) -> str | None:
    """The sha256 in the local Hub cache for one file, without a network request."""
    from huggingface_hub.constants import HF_HUB_CACHE

    link = (
        Path(HF_HUB_CACHE)
        / f"models--{repo.replace('/', '--')}"
        / "snapshots"
        / revision
        / path
    )
    try:
        target = (
            Path(os.readlink(link))
            if link.is_symlink()
            else link
            if link.is_file()
            else None
        )
    except OSError:
        return None
    return target.name if target is not None else None


def glimmer_links(setup: ModuleType, model: str, vision: str) -> list[tuple[str, str]]:
    """(Hub URL, link name) for a Muse-Glimmer GGUF and its pinned companions.

    ``install_glimmer`` runs with ``--gguf-dir``, so it never downloads the DFlash-2
    drafter or the ViT mmproj itself: they have to sit beside the model GGUF in the
    symlink folder, from the same pinned Hub revisions setup.py would have used.
    """
    infos = setup.glimmer_family
    names = [infos.build_file(model)]
    if vision not in ("no", "none", "off"):
        names.append(infos.MMPROJ_FILE)
    names.append(infos.DFLASH_FILE)
    return [(infos.urls_for(name)[0], name) for name in names]


def qwen4_gguf_links(
    setup: ModuleType, model: str, vision: str
) -> list[tuple[str, str]]:
    """(Hub URL, name under --gguf-dir) for Unsloth's Qwen4 GGUF build.

    Shard 2 keeps the default quant's folder even for another quant. llama-server's
    `-hf <repo>:UD-IQ4_XS` caches the same bytes under this quant's folder; point at that
    blob when it is there so Strata reuses llama.cpp's download.
    """
    infos = setup.qwen4_family
    files, remote = infos.gguf_files(model), infos.gguf_remote(model)
    base = f"https://huggingface.co/{infos.GGUF_REPO}/resolve/{infos.GGUF_REVISION}/"
    roles = ["shard1", "shard2"] + (
        ["mmproj"] if vision not in ("no", "none", "off") else []
    )
    out = []
    for role in roles:
        path = remote[role]
        if role == "shard2":
            quant = remote["shard1"].rsplit("/", 1)[0]
            cached = files["shard1"][0].replace("-00001-of-", "-00002-of-")
            local = f"{quant}/{cached}"
            if (
                cached_blob(infos.GGUF_REPO, infos.GGUF_REVISION, local)
                == files["shard2"][2]
            ):
                path = local
        out.append((base + path, files[role][0]))
    return out


def gguf_links(
    setup: ModuleType, family: str, model: str, vision: str
) -> list[tuple[str, str]]:
    """(URL, link name) of the files setup.py reads from --gguf-dir."""
    if qwen4_gguf_build(setup, family, model):
        return qwen4_gguf_links(setup, model, vision)
    if family in getattr(setup, "GLIMMER_FAMILIES", {}):
        return glimmer_links(setup, model, vision)
    return [
        (url, url.rsplit("/", 1)[-1])
        for url in model_files(setup, family, model, vision)
    ]


def model_files(setup: ModuleType, family: str, model: str, vision: str) -> list[str]:
    """The files setup.py downloads for this model: every shard, and the image encoder."""
    fam = family_table(setup)[family]
    if family in own_path_table(setup):
        # an own-path family: one GGUF, no shard pattern to walk (`fam["file"]` has no {i})
        shards = [fam["file"].format(q=model)]
    else:
        shards = [
            setup.model_file(fam, model, i)
            for i in range(1, setup.model_shards(fam, model) + 1)
        ]
    base = model_base(setup, fam, model)
    urls = [base + name for name in shards]
    if vision not in ("no", "none", "off") and fam.get("vision") is not False:
        urls.append(fam["mmproj_hf"] + fam["mmproj"])
    return urls


def snapshot(setup: ModuleType, repo: str, revision: str, path: str) -> Path:
    """One file of the Hub cache, downloading it there when it is not cached yet."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    try:
        root = snapshot_download(repo_id=repo, revision=revision, allow_patterns=[path])
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if revision == "main" or status != 404:
            raise
        # a revision the repository no longer has falls back to its current files
        # (what setup.py does with hf_unpinned())
        setup.warn(
            f"{repo}: revision {revision[:7]} is gone from the repository; taking its current file"
        )
        root = snapshot_download(repo_id=repo, revision="main", allow_patterns=[path])
    return Path(root) / path


def gguf_dir_path(setup: ModuleType, family: str, model: str) -> Path:
    """Where the --gguf-dir folder of this model lives, whether or not it is there yet."""
    prefix = Path(os.environ["CONDA_PREFIX"])
    return (
        prefix / "strata-models" / (family_table(setup)[family]["tag"] + model).lower()
    )


def missing_model_files(
    setup: ModuleType, family: str, model: str, vision: str
) -> list[str]:
    """The files the --gguf-dir folder should hold that are not there.

    setup.py records these paths in the run config, so a pruned Hub cache leaves the
    symlinks dangling and a start does not repair them (vision then dies with "failed to
    open GGUF file"). Naming one here forces a preparation, which rewrites the folder.
    """
    where = gguf_dir_path(setup, family, model)
    missing = []
    for url, name in gguf_links(setup, family, model, vision):
        if not (where / name).exists():
            missing.append(name)
    return missing


def gguf_dir(setup: ModuleType, family: str, model: str, vision: str) -> Path:
    """The folder of symlinks into the cache that setup.py is pointed at with --gguf-dir."""
    from huggingface_hub.constants import HF_HUB_CACHE

    where = gguf_dir_path(setup, family, model)
    where.mkdir(parents=True, exist_ok=True)
    print(f"  model files from {HF_HUB_CACHE}", flush=True)
    for url, name in gguf_links(setup, family, model, vision):
        match = RESOLVE_URL.match(url)
        if match is None:
            sys.exit(
                f"cannot read {url}: setup.py builds its model URLs differently now"
            )
        source = snapshot(setup, match["repo"], match["revision"], match["path"])
        link = where / name
        if link.is_symlink() and os.readlink(link) == str(source):
            continue
        link.unlink(missing_ok=True)
        link.symlink_to(source)
        print(f"  {link.name} -> {source}", flush=True)
    return where


def native_family(setup: ModuleType, family: str, model: str = "") -> ModuleType | None:
    """The setup.py helper of a family that installs its own .strata files, if any.

    Qwen4's Unsloth GGUF builds are not native: they come from the shared Hub cache.
    """
    if qwen4_gguf_build(setup, family, model):
        return None
    for attr, table in (
        ("inkling_family", "INKLING_FAMILIES"),
        ("hy4_family", "HY4_FAMILIES"),
        ("ling32_family", "LING32_FAMILIES"),
        ("qwen4_family", "QWEN4_FAMILIES"),
    ):
        if family in getattr(setup, table, {}):
            return getattr(setup, attr, None)
    return None


def native_folder(data: Path, family: str) -> Path:
    """Where setup.py's own installer puts a family's .strata files, beside the pack.

    setup.py downloads and SHA-256 checks them itself, so the wrapper must not hand it
    --gguf-dir.
    """
    return data / "models" / family


def native_files(
    setup: ModuleType, family: str, model: str, vision: str, mtp: bool | None = None
) -> list[str]:
    """The .strata files setup.py downloads for this family, build and vision choice.

    Only Ling-3.2-Air's `files_of` takes an `mtp` keyword; the other native families' third
    argument means something else.
    """
    infos = native_family(setup, family)
    if infos is None:
        return []
    want_vision = vision not in ("no", "none", "off")
    if mtp is not None and hasattr(infos, "MTP_MODES"):
        return infos.files_of(model, want_vision, mtp=mtp)
    return infos.files_of(model, want_vision)


def missing_native_files(
    setup: ModuleType,
    data: Path,
    family: str,
    model: str,
    vision: str,
    mtp: bool | None = None,
) -> list[str]:
    """Native build files gone from the data dir, so a start has to re-prepare."""
    folder = native_folder(data, family)
    return [
        n
        for n in native_files(setup, family, model, vision, mtp)
        if not (folder / n).is_file()
    ]


def missing_shape_engine(
    setup: ModuleType, family: str, model: str = "", selected: str = "cuda"
) -> str | None:
    """Why this family's own engine component has to be fetched again.

    setup.py fetches a shape engine only on its prepare path. The component folder follows
    XDG_DATA_HOME, so a profile prepared in an env that kept components in ~/.local/share
    has no engine in this env's redirected folder.
    """
    from strata_control import engine_component, shape_engine

    infos = native_family(setup, family, model)
    shape = (
        infos.SHAPE if infos is not None else family_table(setup)[family].get("shape")
    )
    if family in qwen4_table(setup):
        shape = getattr(getattr(setup, "qwen4_family", None), "SHAPE", shape)
    if not shape:
        return None
    components = engine_component.components_dir()
    try:
        shape_engine.find(shape, components, backend=selected)
    except (
        shape_engine.ShapeEngineMissing,
        engine_component.EngineIntegrityError,
    ) as exc:
        return str(exc)
    return None


def dir_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def verify_mtp(setup: ModuleType, mtp: Path) -> bool:
    """The fetched tensors against the checkpoint's SHA256 (setup.py's own #327 check, which
    catches a mirror that ignores Range and returns the shard's start)."""
    done = subprocess.run(
        [
            sys.executable,
            str(setup.ROOT / "tools" / "mtp_fetch.py"),
            "verify",
            "--out",
            str(mtp),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        tail = (done.stdout + done.stderr).strip().splitlines()[-6:]
        setup.warn("mtp_fetch.py verify: " + " | ".join(line.strip() for line in tail))
    return done.returncode == 0


def fetch_dflash2(
    setup: ModuleType,
    pairs: list[tuple[str, str | None]],
    data: Path,
    config: Path,
    family: str,
    model: str,
) -> None:
    """The DFlash2 drafter, which no task of this project would otherwise download.

    Fetched on both paths (``strata-install`` and a start that had nothing to prepare):
    ``drafting_fetch.ensure`` keeps a pack that is already there, checks the pinned SHA-256
    and resumes an interrupted download.

    Only an explicit choice of DFlash2 fetches anything -- ``drafter = dflash2`` in
    strata.ini, or ``"drafting": "dflash2"`` in the run config (``pin_drafting`` keeps the
    second in step with the first). ``auto`` downloads nothing and starts the MTP.
    """
    from strata_control import drafting, drafting_fetch

    asked = (flag_value(pairs, "--drafter") or "").lower()
    cfg: dict = {}
    try:
        cfg = json.loads(config.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass  # no run config yet, or one this wrapper cannot read
    if asked != "dflash2" and str(cfg.get("drafting") or "").lower() != "dflash2":
        return
    model_name = str(cfg.get("model_name") or "")
    qwen4 = drafting.is_qwen4_model(model_name or model, family=family, cfg=cfg)
    if not qwen4 and not drafting.supported_model(None, family):
        setup.warn(
            f"DFlash2 is for Qwen3.8-Flash-Next and Qwen4-35B-A3B only, not {family}: "
            "no drafter is fetched"
        )
        return

    state = {"step": "", "tenth": -1}

    def report(step: str, done: int, total: int) -> None:
        tenth = 10 * done // total if total else 10
        if step == state["step"] and (tenth == state["tenth"] or done >= total):
            return
        state["step"], state["tenth"] = step, tenth
        if done < total and total > 1_000_000:  # a byte count, not a packing step
            print(
                f"  {step} {done / 1e9:.2f} / {total / 1e9:.2f} GB "
                f"({100 * done / total:.0f}%)",
                flush=True,
            )
        else:
            print(f"  {step}", flush=True)

    # since 0.2.16 engine_dir() knows where the binaries are (ROOT moved to terminal/)
    engine_dir = (
        setup.engine_dir()
        if hasattr(setup, "engine_dir")
        else Path(setup.ROOT) / "engine"
    )
    engine = engine_dir / setup.EXE
    try:
        if qwen4:
            # Qwen4's engine is the shape component's `strata` program, not the generic
            # `engine/strata` above: which pack the drafter needs depends on it. Since
            # 0.2.34 every Qwen4 build runs on the main engine (`is_qwen4_strata_tier`
            # was removed).
            backend = str(cfg.get("backend") or "cuda")
            q4_engine = drafting.installed_qwen4_engine_exe(model_name, backend)
            path = drafting_fetch.ensure_qwen4(
                data, engine=q4_engine or engine, progress=report
            )
            vram = drafting.qwen4_vram_gb(data, q4_engine or engine)
        else:
            path = drafting_fetch.ensure(data, progress=report)
            if drafting.engine_reads_selector_q4(engine):
                path = drafting_fetch.convert_selector(data, progress=report) or path
            vram = drafting.vram_gb(data, engine)
    except Exception as exc:  # noqa: BLE001 - a download must not lose a prepared model
        setup.warn(f"the DFlash2 drafter could not be fetched: {exc}")
        setup.warn(
            "the model still starts; `pixi run strata-install` fetches it again, and a "
            "partial download resumes"
        )
        return
    setup.ok(f"DFlash2 drafter: {path} ({vram:.2f} GB of VRAM)")


def trim_mtp_inputs(setup: ModuleType, data: Path) -> None:
    """Reclaim the MTP layer's build inputs, once `rt/` is built and they check out."""
    mtp = data / "mtp"
    rt = mtp / "rt"
    # dense.txt is written last in the MTP layer, as setup.py's own build checks do
    if not (rt / "experts.bin").exists() or not (rt / "dense.txt").exists():
        return  # nothing built: leave it to setup.py
    inputs = [mtp / name for name in MTP_INPUTS if (mtp / name).exists()]
    if not inputs:
        return
    if (mtp / "tensors").is_dir() and not verify_mtp(setup, mtp):
        setup.warn(
            "keeping the MTP build inputs: setup.py fetches them again on the next run"
        )
        return
    freed = sum(dir_bytes(path) for path in inputs)
    for path in inputs:
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    setup.ok(
        f"MTP build inputs trimmed: {freed / 1e9:.1f} GB (setup.py re-fetches them if it "
        "ever rebuilds the draft layer)"
    )


def main() -> int:
    cli = [a for a in sys.argv[1:] if a != "--"]

    # start.sh's health check polls the port strata.ini is about to listen on
    if "--print" in cli:
        i = cli.index("--print")
        if i + 1 >= len(cli):
            print("--print takes a strata.ini key, e.g. --print port", file=sys.stderr)
            return 2
        key = cli[i + 1]
        rest = [a for j, a in enumerate(cli) if j not in (i, i + 1)]
        pairs = strata_args(rest)
        flag = flag_name(key)
        resolve = PRINT_RESOLVERS.get(flag)
        value = resolve(pairs) if resolve else flag_value(pairs, flag)
        if not value:
            print(f"{ini_path()}: nothing says {key}", file=sys.stderr)
            return 1
        print(value)
        return 0

    pairs = strata_args(cli)
    no_start = has_flag(pairs, "--no-start")
    keep_mtp = has_flag(pairs, "--keep-mtp-inputs")
    requested_backend = flag_value(pairs, "--backend")
    if has_flag(pairs, "--backend") and requested_backend is None:
        sys.exit("--backend needs cuda or rocm/hip")

    root = app_dir()
    prefix = os.environ.get("CONDA_PREFIX")
    if not prefix:
        sys.exit(
            "CONDA_PREFIX is not set: run this through the pixi tasks "
            "(pixi run strata-start / strata-install)"
        )
    prefix = Path(prefix)
    redirect_writes(prefix)
    selected = configure_backend(root)
    if (
        requested_backend is not None
        and normalize_backend(requested_backend) != selected
    ):
        sys.exit(
            f"--backend={requested_backend} does not match this environment's "
            f"{selected} backend; use the matching strata-cuda/strata-rocm task"
        )
    q4_lite_component(root, selected)
    glimmer_component(root, selected)
    pairs = without(pairs, WRAPPER_FLAGS | {"--backend"})
    if has_flag(pairs, "--build"):
        sys.exit(
            "--build is not supported by the packaged runtime: rebuild the matching "
            "strata-cuda/strata-rocm recipe instead"
        )
    setup = load_setup(root)
    replace_pip(setup)
    replace_build_tools(setup, root, selected)

    family = flag_value(pairs, "--family")
    model = flag_value(pairs, "--model")
    if not family or not model:
        sys.exit(
            f"{ini_path()}'s selected profile sets no family and model. This wrapper prepares "
            "the model files itself, so it has to know which model it is preparing; `pixi run "
            "strata-help <profile>` lists what setup.py offers."
        )
    family = resolve_family(setup, family)
    model = resolve_model(setup, family, model)

    # Data is a user cache, not env state, so a new prefix keeps its packs; an explicit
    # --data-dir still wins. Both backends use the same cache directory.
    default_data = Path.home() / ".cache" / "strata-data"
    data = Path(flag_value(pairs, "--data-dir") or default_data)
    data_dir = ["--data-dir", str(data)]
    fam = family_table(setup)[family]
    own = family in own_path_table(setup)
    inkling = family in getattr(setup, "INKLING_FAMILIES", {})
    hy4 = family in getattr(setup, "HY4_FAMILIES", {})
    ling = family in getattr(setup, "LING32_FAMILIES", {})
    glimmer = family in getattr(setup, "GLIMMER_FAMILIES", {})
    native = native_family(setup, family, model) is not None
    tag = (fam["tag"] + model).lower()
    # setup.py writes its run configs in ROOT, which since 0.2.16 is the packaged terminal/
    # folder.
    config = Path(setup.ROOT) / f"strata-{tag}.json"
    # Without a `vision` in strata.ini the choice is setup.py's, and its recommendation is
    # the GPU encoder.
    vision = flag_value(pairs, "--vision", "gpu")
    if fam.get("vision") is False and has_flag(pairs, "--vision"):
        # an own-path family with no image encoder: setup.py says images are not available
        # with it, so drop the flag before the download
        pairs = without(pairs, {"--vision"})
        vision = "no"
        setup.ok(
            f"images: {fam['title']} has no image encoder yet ({ini_path()}'s vision ignored)"
        )

    # Inkling drafts with DSpark, Hy4-Flash with DFly2 and Ling with its own MTP sidecar:
    # setup.py writes all three into the config itself, so the flag never reaches it.
    # Inkling's value stays for pin_drafting.
    drafter = flag_value(pairs, "--drafter")
    if inkling and drafter:
        pairs = without(pairs, {"--drafter"})
    elif (hy4 or ling or glimmer) and drafter:
        pairs = without(pairs, {"--drafter"})
        drafter = None
    # Their setup paths ignore --kv (and Inkling's --kv-offload) too: their engines read
    # those from the run config.
    kv = flag_value(pairs, "--kv")
    hip_kv = None
    if inkling and kv:
        pairs = without(pairs, {"--kv"})
        if selected == "hip" and kv.lower() in ("k8v4", "k8v8"):
            # Upstream maps these CUDA-profile formats to fp8 on HIP, and writes that
            # choice into the run config; pin fp8 here because setup never sees the
            # profile's --kv (the wrapper owns it for every backend).
            hip_kv = kv
            kv = "fp8"
    elif (hy4 or ling) and kv:
        pairs = without(pairs, {"--kv"})
        kv = None
    kv_offload = flag_value(pairs, "--kv-offload")
    if inkling and kv_offload:
        pairs = without(pairs, {"--kv-offload"})

    # `mtp = off` in strata.ini means Ling's sidecar is not downloaded, so a start must not
    # insist on finding it.
    mtp = flag_value(pairs, "--mtp")
    want_mtp = None if not ling else (mtp or "").lower() != "off"
    # 0.2.34: Qwen4's setup path reads the Qwen4 MTP choice from `--mtp`, not
    # `--drafter`; pass it explicitly so `drafter = mtp` really builds and keeps
    # the Qwen4 MTP runtime (`qwen4_mtp`), not only pins the drafting key.
    if (
        family in qwen4_table(setup)
        and (drafter or "").lower() == "mtp"
        and mtp is None
    ):
        pairs = [*pairs, ("--mtp", "on")]

    signature = prepare_signature(pairs)
    if own and has_flag(pairs, "--vram-reserve-mib"):
        # for an own-path family the reserve belongs to the preparation: install_own_path
        # translates it once into `--expert-vram`
        signature = sorted(
            signature
            + [["--vram-reserve-mib", flag_value(pairs, "--vram-reserve-mib") or ""]]
        )
    prepared = prepared_args(data, tag)  # what this model was last prepared with
    reason = None
    if not config.is_file():
        reason = f"{config.name} is not installed"
    elif no_start:
        reason = "strata-install prepares whatever strata.ini says"
    elif any(flag in INSTALL_FLAGS for flag, _ in parse_args(cli)):
        reason = "asked for on the command line"
    elif prepared is None:
        reason = "nothing records how this model was prepared"
    elif prepared != signature:
        reason = f"strata.ini changed: {signature_diff(prepared, signature)}"
    else:
        lost = (
            missing_native_files(setup, data, family, model, vision, want_mtp)
            if native
            else missing_model_files(setup, family, model, vision)
        )
        if lost:
            # the run config points the engine at these files; a pruned Hub cache leaves the
            # symlinks dangling
            reason = f"its model files are gone: {', '.join(lost)}"
        else:
            reason = missing_shape_engine(setup, family, model, selected)

    if reason:
        print(f"  preparing the model: {reason}", flush=True)
        argv = [
            *data_dir,
            f"--backend={selected}",
            *render(without(pairs, {"--no-start"})),
            "--no-start",
        ]
        if not native:
            # a native family's .strata files are downloaded by setup.py itself
            argv += ["--gguf-dir", str(gguf_dir(setup, family, model, vision))]
        code = run_setup(setup, argv)
        if code:
            return code
        record_prepared(data, tag, signature)
        if not keep_mtp and not native:
            trim_mtp_inputs(setup, data)

    # On both paths: a model prepared by an earlier run needs its drafter pack too.
    fetch_dflash2(setup, pairs, data, config, family, model)

    # setup.py's start path ignores --context, so the context strata.ini asks for is applied
    # to the config itself -- before the `--no-start` return as well, so an install leaves a
    # config that already agrees.
    ctx = flag_value(pairs, "--context")
    if ctx and pin_context(
        config, ctx, "--ctx" if (ling or glimmer) else "--max-context"
    ):
        setup.ok(f"context: {ctx} tokens ({config.name})")

    if inkling and kv and pin_kv(config, kv.lower()):
        setup.ok(f"kv: {kv} ({config.name})")
        if hip_kv:
            setup.warn(
                f"Inkling's --kv {hip_kv} is not supported on HIP; using --kv fp8 instead"
            )
    if inkling and kv_offload and pin_kv_offload(config, kv_offload.lower()):
        setup.ok(f"kv offload: {kv_offload} ({config.name})")

    # The drafter the same way: setup.py's `--drafter` only says whether the MTP layer is
    # fetched, and the server reads the choice from the config's own `drafting` key.  `auto`
    # (what a config without the key means) is DFlash2 for one request and the MTP from the
    # second slot on.
    if drafter and not (hy4 or ling) and pin_drafting(config, drafter.lower()):
        setup.ok(f"drafter: {drafter} ({config.name})")

    if no_start:
        return 0

    # Passing the reserve rewrites the config, so it is dropped when the config already
    # agrees with strata.ini.
    start = without(pairs, WRAPPER_FLAGS | INSTALL_FLAGS)
    reserve = flag_value(pairs, "--vram-reserve-mib")
    if reserve and config_flag(config, "--vram-reserve-mib") == reserve:
        start = without(start, {"--vram-reserve-mib"})
    if own or ling:
        # an own-path engine has no `--vram-reserve-mib` option (install_own_path turned the
        # reserve into `--expert-vram`) and logs that it ignores it on every start
        start = without(start, {"--vram-reserve-mib"})

    if not config.is_file():
        sys.exit(
            f"{config.name} is not installed: run `pixi run strata-install <profile>` first "
            f"(there is no preparation for this profile in {ini_path()})"
        )

    # setup.py's plain start picks the newest installed config. Several profiles share this
    # env, so hand it only this profile's: installing another model cannot change what starts.
    installed_configs = setup.installed_configs
    setup.installed_configs = lambda: [config]
    # Let the server replace this process: the pid start.sh records is then the server's
    # own, and SIGTERM lands in the code that answers the engine with QUIT.
    os.environ["STRATA_EXECV"] = "1"
    code = run_setup(setup, [*data_dir, f"--backend={selected}", *render(start)])
    setup.installed_configs = installed_configs
    return code


if __name__ == "__main__":
    sys.exit(main())
