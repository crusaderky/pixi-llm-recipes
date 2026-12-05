#!/usr/bin/env python3
"""Start Strata out of the conda package, with pixi owning the dependencies.

The upstream installer (setup.py) assumes a plain ``./setup.sh`` checkout; several of the
things it does there are replaced here:

* **Its command line.** What Strata runs with is the selected profile of ``strata.ini`` in
  the project root -- every key of it is an argument for setup.py, and ``pixi run
  strata-help <profile>`` prints the whole flag list. A task names the profile positionally
  (``pixi run strata-install QFN``); ``STRATA_PROFILE`` does the same for scripts that have
  no argument. A command line after ``--`` and the ``STRATA_*`` variables override the
  profile, in that order. Nothing here has an opinion about a model, a context or a VRAM
  reserve: the file does.
* **Dependencies.** Its step 3, and ``pip_cuda_libs()`` for a ready-made engine, run
  ``python -m pip install <pinned wheels>`` into whichever interpreter is running -- a
  ``.venv`` upstream, the conda prefix here. Installing into a conda prefix is the one
  thing this integration must not do, so ``pip_install`` is replaced with a check that the
  packages the recipe declares are importable. NVIDIA's wheels are not needed at all: the
  CUDA libraries the engine links (cuBLAS, cuRAND, cudart) come from conda.
* **The model files.** setup.py downloads every shard into ``<data-dir>/models``, with its
  own ``.done`` marks -- a second 55-111 GB copy of files ``llama-server -hf`` already
  keeps in the Hub cache. They are fetched into ``~/.cache/huggingface/hub`` instead
  (huggingface_hub, at the revision setup.py pins) and handed over through ``--gguf-dir``
  as a folder of symlinks, so llamacpp and Strata read the same blobs.
* **Native .strata builds.** Inkling-2-Mini, Hy4-Flash and Ling-3.2-Air ship complete
  builds and, for Inkling's and Ling's vision, extra `.strata` files; setup.py downloads,
  checks and places them itself under `<data-dir>/models`, with a shape engine of their own.
  This wrapper must not hand
  those families `--gguf-dir` (that would make setup.py treat the build as somebody else's
  local GGUFs), and watches their files and engine component so a deleted build or an env
  that kept components elsewhere re-prepares once.
* **The MTP draft layer's build inputs.** setup.py keeps the ~5 GB of checkpoint tensors it
  range-reads (its own ``tensors`` folder) and the GGUF packed from them, beside the ``rt/``
  folder the engine actually loads. Neither is read again -- ``rt/experts.bin`` going missing
  is setup.py's only reason to rebuild the layer, and it re-fetches the tensors then -- so
  they are checked against the pinned SHA256s (upstream's #327 check) and deleted once the
  layer is built. ``keep-mtp-inputs`` in strata.ini (or ``STRATA_KEEP_MTP_INPUTS=1``) keeps
  them.
* **The DFlash2 drafter.** setup.py fetches the MTP layer but leaves the alternative drafter
  to the Terminal's ``strata drafting fetch`` -- a subcommand of a CLI this recipe does not
  package -- so ``drafter = dflash2`` prepared a model with no drafter on disk at all and it
  started with "DFlash2 ... no drafter is downloaded" in its log. The pack, its draft
  vocabulary and the smaller Q4_0 selector this engine reads are downloaded here instead
  (``drafting_fetch``), on ``strata-install`` and on a start, once: the pinned SHA-256 is
  checked and an interrupted download resumes.
* **The compile at the first start.** setup.py compiles the engine itself when the one it
  finds does not match the sources it hashes (``ENGINE_SOURCES``), installing NVIDIA's CUDA
  Toolkit with apt and sudo when there is no ``nvcc`` -- the recipe compiles it here, and
  the runtime env has the CUDA libraries but no compiler. ``install_build_tools`` is replaced
  with the message that says so, so a mismatch can never reach a password prompt (see below).

Everything else stays setup.py's: the expert pack, the MTP draft layer, the run config.
The data -- the pack, the MTP layer, the preparation records -- lives under
``~/.cache/strata-data``, shared by every Strata env; only the run configs stay under
``$CONDA_PREFIX/opt/strata/terminal`` (0.2.16's app tree). Strata's other per-user
folders are redirected under the prefix: settings (``XDG_CONFIG_HOME``), engine
components (``XDG_DATA_HOME``) and runtime records (``XDG_STATE_HOME``).

    python scripts/strata-run.py               # prepare if needed, then start the profile
    python scripts/strata-run.py --no-start    # prepare only, do not start
    python scripts/strata-run.py --print port         # the port strata.ini says, nothing else
    pixi run start-strata QFN -- --calibrate   # anything unknown is forwarded to setup.py
    pixi run strata-install -- --keep-mtp-inputs

setup.py's start path hands its run config's engine arguments to the engine verbatim, so a
flag read only by its setup path (``--kv``, ``--parallel``, ``--vision``, ...) does nothing on
a start. The part of the command line it only reads when preparing is recorded in
``<data-dir>/strata-prepared.json``, and a change to it in strata.ini re-prepares the model
once instead of being silently ignored. Two keys the wrapper applies to the run config
itself, so strata.ini can change them without that: ``context`` rewrites ``--max-context``
before every start, and ``drafter`` writes the config's ``drafting`` key -- setup.py only
reads ``--drafter`` to decide what to download, and the server's ``auto`` (what a config
without the key means) swaps DFlash2 for the MTP as soon as ``parallel`` asks for more than
one request slot, so a named DFlash2 has to be written down.
Sampling is not this wrapper's at all: serve/server.py applies the model card's own recommended
set (``MODEL_CARD_SAMPLING``) to a request that names none.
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

from strata_common import (
    INSTALL_FLAGS,
    PRINT_RESOLVERS,
    WRAPPER_FLAGS,
    app_dir,
    config_flag,
    family_table,
    flag_name,
    flag_value,
    has_flag,
    ini_path,
    load_setup,
    parse_args,
    pin_context,
    pin_drafting,
    pin_kv,
    pin_kv_offload,
    prepare_signature,
    prepared_args,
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
#: The MTP draft layer's build inputs: the 31 raw tensors `tools/mtp_fetch.py` range-reads out
#: of the 360 GB BF16 checkpoint (~5 GB) and the GGUF `tools/mtp_pack.py` made of them. The
#: engine loads neither -- `--mtp` takes the `rt/` folder `tools/mtp_rt.py` writes -- and
#: setup.py's one reason to rebuild them is `rt/experts.bin` going missing, which re-fetches
#: the raw tensors anyway. `verify` makes the raw tensors worth their keep (#327: a mirror
#: that ignores Range returns the shard's start, and nothing else would catch it).
MTP_INPUTS = ("tensors", "mtp-q2_0.gguf")


def redirect_writes(prefix: Path) -> None:
    """Keep the folders Strata derives from the environment inside this env's prefix.

    setup.py and the server resolve the XDG variables when they use them: settings in
    ``~/.config/strata``, engine components in ``~/.local/share/strata/components`` and
    launch/runtime records in ``~/.local/state/strata``. Model files, packs and the Hub
    cache stay in ``~/.cache``, where ``--data-dir`` and huggingface_hub already put them.
    """
    for name, folder in (
        ("XDG_CONFIG_HOME", ".config"),
        ("XDG_DATA_HOME", ".local/share"),
        ("XDG_STATE_HOME", ".local/state"),
    ):
        os.environ[name] = str(prefix / folder)


def applies(line: str) -> bool:
    """Is this requirement line meant for this platform?  requirements.txt carries
    `colorama==4.0.6; sys_platform == "win32"`, which no Linux env will ever install."""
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


def replace_build_tools(setup: ModuleType) -> None:
    """setup.py's CUDA-toolkit step, replaced: this integration never compiles at runtime.

    ``build_engine`` reaches it the moment the installed engine does not match the sources
    setup.py hashes, and its own answer is to install NVIDIA's toolkit -- ``sudo dpkg -i
    /tmp/cuda-keyring.deb`` and ``sudo apt-get install cuda-toolkit-13-0`` -- after a "Install
    them now? [y]" that blocks on the password when a terminal is on stdin (see
    ``strata.log``). The engine comes from the recipe, so a mismatch is the packaging's
    problem, not something to fix by installing a compiler: ``fail`` names it instead. The
    start path catches the SystemExit and starts the installed engine, exactly as it did for
    a compile that failed.
    """

    def install_build_tools(gpu, yes):
        setup.fail(
            "the installed engine does not match its sources, and compiling it here needs "
            "the CUDA Toolkit this env does not carry",
            "rebuild the recipe (`pixi install -e strata`): the sources the recipe installs "
            "and the ones setup.py's ENGINE_SOURCES hashes have drifted apart",
        )

    setup.install_build_tools = install_build_tools


def own_path_table(setup: ModuleType) -> dict:
    """The families setup.py gives an engine path of their own: ``OWN_PATH_FAMILIES``, empty for
    a setup.py that has none (0.1.43.1 and older).  ``PREVIEW_FAMILIES`` is upstream's own alias
    for the same table, so either name is accepted.
    """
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
        # Like Inkling, Hy4-Flash ships .strata builds setup.py downloads and verifies itself;
        # the wrapper only has to keep --gguf-dir away from its install path.
        return family
    if family_table(setup)[family].get("ready"):
        # `nvfp4` (0.2.x): ready-made Strata packs from a third-party repository, not GGUF
        # shards -- there is no <hf> or <file> to walk. This wrapper fetches the model files
        # itself and hands setup.py a folder of symlinks (--gguf-dir), so a family with
        # nothing to fetch has no path here. setup.py's own setup path would prepare it.
        sys.exit(
            f"family {family!r} ships ready-made Strata packs, not GGUF shards: this wrapper "
            "prepares the model files itself, and has no path for a pack it does not build"
        )
    return family


def resolve_model(setup: ModuleType, family: str, model: str) -> str:
    """The quant, checked against the family that ships it.

    A pack family lists its sizes in ``MODELS``, each with the ``families`` that ship it. An
    own-path family is in ``MODELS`` not at all -- it carries its own ``models`` table (its
    ``UD-Q4_K_XL`` is another repository's single file, not Unsloth's Flash-Next file of the
    same name), which is what its own ``install_own_path`` reads.
    """
    fam = family_table(setup)[family]
    table = fam.get("models") or setup.MODELS
    known = {name.lower(): name for name in table}
    if model.lower() not in known:
        # only the family's own sizes: MODELS holds every family's (Q2_0 … Q8_0, the Gyro and NVFP4 files),
        # and a message that lists them all reads as if the family shipped them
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

    A family's ``hf`` names one revision of its repository (``HF_REVISIONS``), but a model can
    name a revision of its own (``MODELS[...]["revision"]``: Unsloth's v3.1 files sit at a
    commit its UD-Q4_K_XL does not) and its files on the Hub may carry a name of their own
    rather than the catalog name (``MODELS[...]["quant"]``: `UD-IQ4_XS-v31` is the catalog
    name of a file called UD-IQ4_XS). Both substitutions are setup.py's, so a family's
    ``{q}`` template alone would fetch the wrong revision -- a 404 for every v3.1 size.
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
    as a `.strata` file? Qwen4's other builds carry their own engine and files.
    """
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


def qwen4_gguf_links(
    setup: ModuleType, model: str, vision: str
) -> list[tuple[str, str]]:
    """(Hub URL, name under --gguf-dir) for Unsloth's Qwen4 GGUF build.

    Upstream expects shard 1 and the shared PLE shard 2 beside each other, but shard 2 keeps
    the default quant's name even for another quant. llama-server's `-hf <repo>:UD-IQ4_XS`
    caches the same bytes under this quant's folder; point at that blob when it is there so
    Strata reuses llama.cpp's download instead of making a second one.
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
        # What setup.py does with hf_unpinned(): a revision the repository no longer has
        # falls back to its current files.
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

    setup.py is handed that folder, never the Hub cache, and it records the paths in the run
    config it leaves behind, so the server starts the engine with whatever they say. A pruned
    Hub cache takes the blobs and leaves these symlinks dangling, and nothing repairs them on
    a start -- the vision encoder then dies on the first picture with "failed to open GGUF
    file". Only a preparation rewrites the folder, which is what naming a missing file here
    forces. An empty list is one stat per file.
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

    Inkling-2-Mini, Hy4-Flash, Ling-3.2-Air and Qwen4's .strata tiers carry their own
    model/engine tables and a `files_of` that names the build, the shared files and (when
    images are wanted) the vision shard. Ling also names its optional MTP sidecar.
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
    """Where setup.py's own installer puts a family's .strata files.

    These builds are not GGUF shards in the Hub cache; setup.py downloads them, checks their
    SHA-256 and leaves them beside the pack in the data dir, so the wrapper must not hand it
    --gguf-dir (that would make it treat the model as someone else's local files).
    """
    return data / "models" / family


def native_files(
    setup: ModuleType, family: str, model: str, vision: str, mtp: bool | None = None
) -> list[str]:
    """The .strata files setup.py downloads for this family, build and vision choice.

    Only Ling-3.2-Air has an optional MTP sidecar; its `files_of` takes an `mtp` keyword,
    while the other native families' third argument means something else entirely.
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


def missing_shape_engine(setup: ModuleType, family: str, model: str = "") -> str | None:
    """Why this family's own engine component has to be fetched again.

    setup.py fetches a shape engine (Inkling's ``strata-inkling``, a feed model's own
    engine) only on its prepare path; the server never downloads one at start. The
    component folder follows XDG_DATA_HOME, so a profile prepared in an env that kept
    components in ~/.local/share has no engine in this env's redirected folder.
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
    return (
        None
        if shape_engine.installed(shape, components)
        else f"{shape}'s engine is not in {components}"
    )


def dir_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def verify_mtp(setup: ModuleType, mtp: Path) -> bool:
    """The fetched tensors against the checkpoint's SHA256 (setup.py's own #327 check)."""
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
) -> None:
    """The DFlash2 drafter, which no task of this project would otherwise download.

    setup.py fetches the MTP draft layer as part of preparing a model and leaves DFlash2 to
    ``strata drafting fetch``, a subcommand of a CLI this recipe does not package: a
    ``drafter = dflash2`` install prepared with no drafter on disk and then served
    "Drafting: off (no drafter is downloaded yet)". The pack, the draft vocabulary the engine
    reads it with and the smaller Q4_0 selector this recipe's engine knows are fetched here
    instead, on both paths (``strata-install`` and a start that had nothing to prepare).
    ``drafting_fetch.ensure`` keeps a pack that is already there, checks the pinned SHA-256
    and resumes an interrupted download, so a second run costs one ``stat``.

    Only an explicit choice of DFlash2 fetches anything -- ``drafter = dflash2`` in
    strata.ini, or ``"drafting": "dflash2"`` in the run config (``pin_drafting`` keeps the
    second in step with the first). ``auto`` keeps the MTP as its fallback and downloads
    nothing; it says "the DFlash2 drafter isn't downloaded yet" and starts the MTP instead.
    """
    from strata_control import drafting, drafting_fetch

    asked = (flag_value(pairs, "--drafter") or "").lower()
    chosen = ""
    try:
        record = json.loads(config.read_text(encoding="utf-8"))
        chosen = str(record.get("drafting") or "").lower()
    except (OSError, ValueError):
        pass  # no run config yet, or one this wrapper cannot read
    if asked != "dflash2" and chosen != "dflash2":
        return
    if not drafting.supported_model(None, family):
        setup.warn(
            f"DFlash2 is for Qwen3.8-Flash-Next only (qwen, gyro, unsloth), not {family}: "
            "no drafter is fetched"
        )
        return

    # A MiB at a time is how `transfer` reports, so a tenth is what is worth printing.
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

    # setup.py puts the binaries in ROOT/engine; since 0.2.16 its engine_dir() is the one
    # that knows (ROOT moved to terminal/ while the sources moved one level up).
    engine_dir = (
        setup.engine_dir()
        if hasattr(setup, "engine_dir")
        else Path(setup.ROOT) / "engine"
    )
    engine = engine_dir / setup.EXE
    try:
        drafting_fetch.ensure(data, progress=report)
        if drafting.engine_reads_selector_q4(engine):
            drafting_fetch.convert_selector(data, progress=report)
    except Exception as exc:  # noqa: BLE001 - a download must not lose a prepared model
        setup.warn(f"the DFlash2 drafter could not be fetched: {exc}")
        setup.warn(
            "the model still starts; `pixi run strata-install` fetches it again, and a "
            "partial download resumes"
        )
        return
    setup.ok(
        f"DFlash2 drafter: {drafting.pack_path(data, engine)} "
        f"({drafting.vram_gb(data, engine):.2f} GB of VRAM)"
    )


def trim_mtp_inputs(setup: ModuleType, data: Path) -> None:
    """Reclaim the MTP layer's build inputs, once `rt/` is built and they check out."""
    mtp = data / "mtp"
    rt = mtp / "rt"
    # dense.txt is written last in the MTP layer, as setup.py's own build checks do
    if not (rt / "experts.bin").exists() or not (rt / "dense.txt").exists():
        return  # nothing built (a failed or an older data dir): leave it to setup.py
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

    # start-strata.sh asks this instead of carrying settings of its own, so a health check
    # polls the port strata.ini is about to listen on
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
    pairs = without(pairs, WRAPPER_FLAGS)

    root = app_dir()
    prefix = os.environ.get("CONDA_PREFIX")
    if not prefix:
        sys.exit(
            "CONDA_PREFIX is not set: run this through the pixi tasks "
            "(pixi run start-strata / strata-install)"
        )
    prefix = Path(prefix)
    redirect_writes(prefix)
    setup = load_setup(root)
    replace_pip(setup)
    replace_build_tools(setup)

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

    # The layout default, not a setting: data is a user cache, not env state, so a new
    # prefix keeps its packs and model builds. An explicit --data-dir in strata.ini, the
    # environment or the command line still wins.
    # Passed on both paths -- setup.py's own default is `Strata-data` next to the app folder,
    # and data_folder() moves model files between whatever it and the remembered one are.
    data = Path(
        flag_value(pairs, "--data-dir") or Path.home() / ".cache" / "strata-data"
    )
    data_dir = ["--data-dir", str(data)]
    fam = family_table(setup)[family]
    own = family in own_path_table(setup)
    inkling = family in getattr(setup, "INKLING_FAMILIES", {})
    hy4 = family in getattr(setup, "HY4_FAMILIES", {})
    ling = family in getattr(setup, "LING32_FAMILIES", {})
    native = native_family(setup, family, model) is not None
    tag = (fam["tag"] + model).lower()
    # setup.py writes its run configs in home(), which is ROOT outside Control mode.
    # Since 0.2.16 ROOT is the packaged terminal/ folder, not the app tree's top level.
    config = Path(setup.ROOT) / f"strata-{tag}.json"
    # Only decides whether the image encoder is fetched beside the shards. Without a
    # `vision` in strata.ini the choice is setup.py's, and its recommended answer is the GPU
    # encoder -- so fetching it is the assumption that cannot waste a later start.
    vision = flag_value(pairs, "--vision", "gpu")
    if fam.get("vision") is False and has_flag(pairs, "--vision"):
        # An own-path family whose image encoder is not wired up yet: setup.py accepts the flag
        # and says "images are not available with it yet", so dropping it here is the same
        # answer given before the download instead of after it.
        pairs = without(pairs, {"--vision"})
        vision = "no"
        setup.ok(
            f"images: {fam['title']} has no image encoder yet ({ini_path()}'s vision ignored)"
        )

    # Inkling drafts with DSpark, Hy4-Flash with DFly2 and Ling with its own MTP sidecar;
    # setup.py writes all three into the config itself and none is a --drafter choice this
    # install path reads. Keep the profile's value for pin_drafting when it applies, but
    # never hand it to setup.py.
    drafter = flag_value(pairs, "--drafter")
    if inkling and drafter:
        pairs = without(pairs, {"--drafter"})
    elif (hy4 or ling) and drafter:
        pairs = without(pairs, {"--drafter"})
        drafter = None
    # Their setup paths ignore --kv (and Inkling's --kv-offload) too: their engines read
    # those from the run config.
    kv = flag_value(pairs, "--kv")
    if inkling and kv:
        pairs = without(pairs, {"--kv"})
    elif (hy4 or ling) and kv:
        pairs = without(pairs, {"--kv"})
        kv = None
    kv_offload = flag_value(pairs, "--kv-offload")
    if inkling and kv_offload:
        pairs = without(pairs, {"--kv-offload"})

    # Ling's MTP sidecar is optional; `mtp = off` in strata.ini means it is not downloaded,
    # so a start must not insist on finding it in the data folder.
    mtp = flag_value(pairs, "--mtp")
    want_mtp = None if not ling else (mtp or "").lower() != "off"

    signature = prepare_signature(pairs)
    if own and has_flag(pairs, "--vram-reserve-mib"):
        # For a Flash-Next model the reserve is a start-path flag (setup.py rewrites it in the
        # config). `install_own_path` instead translates it once into `--expert-vram`, so here
        # it belongs to the preparation: changing it re-prepares, which re-derives that figure.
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
            # The run config points the engine at these files. A pruned Hub cache leaves the
            # symlinks dangling; a deleted .strata build breaks the native path the same way.
            reason = f"its model files are gone: {', '.join(lost)}"
        else:
            reason = missing_shape_engine(setup, family, model)

    if reason:
        print(f"  preparing the model: {reason}", flush=True)
        argv = [*data_dir, *render(without(pairs, {"--no-start"})), "--no-start"]
        if not native:
            # A pack family reads GGUFs from the shared Hub cache. The native families'
            # .strata files are downloaded and verified by setup.py into the data dir.
            argv += ["--gguf-dir", str(gguf_dir(setup, family, model, vision))]
        code = run_setup(setup, argv)
        if code:
            return code
        record_prepared(data, tag, signature)
        if not keep_mtp and not native:
            trim_mtp_inputs(setup, data)

    # The drafter setup.py does not fetch, on both paths (`strata-install` as well as a
    # start): a model prepared by an earlier run has to get its pack too (fetch_dflash2).
    # Inkling's DSpark and Hy4-Flash's DFly2 are in their own builds, so the call returns
    # without a download.
    fetch_dflash2(setup, pairs, data, config, family)

    # setup.py's start path ignores --context (it reads the config verbatim), so the context
    # strata.ini asks for is applied to the config itself.  Before the `--no-start` return as
    # well: `pixi run strata-install` leaves a config that already says what strata.ini says,
    # so the next start rewrites nothing.
    ctx = flag_value(pairs, "--context")
    if ctx and pin_context(config, ctx, "--ctx" if ling else "--max-context"):
        setup.ok(f"context: {ctx} tokens ({config.name})")

    if inkling and kv and pin_kv(config, kv.lower()):
        setup.ok(f"kv: {kv} ({config.name})")
    if inkling and kv_offload and pin_kv_offload(config, kv_offload.lower()):
        setup.ok(f"kv offload: {kv_offload} ({config.name})")

    # The drafter the same way: setup.py's `--drafter` only says whether the MTP layer is
    # fetched, and the server reads the choice from the config's own `drafting` key.  `auto`
    # (what a config without the key means) is DFlash2 for a single request and the MTP once
    # `parallel` asks for more than one slot, so a `drafter = dflash2` that was never written
    # down would stop meaning DFlash2 at the second request slot.
    if drafter and not (hy4 or ling) and pin_drafting(config, drafter.lower()):
        setup.ok(f"drafter: {drafter} ({config.name})")

    if no_start:
        return 0

    # The VRAM reserve setup.py does read on a start -- but passing it rewrites the config,
    # so a config that already agrees with strata.ini is left alone.
    start = without(pairs, WRAPPER_FLAGS | INSTALL_FLAGS)
    reserve = flag_value(pairs, "--vram-reserve-mib")
    if reserve and config_flag(config, "--vram-reserve-mib") == reserve:
        start = without(start, {"--vram-reserve-mib"})
    if own or ling:
        # An own-path engine reads no `--vram-reserve-mib` at all (its arguments are
        # `--expert-vram`, `--expert-slots`, `--hybrid-rows`, `--cpu-threads`) and logs
        # "ignoring --vram-reserve-mib (not an option of this engine)" on every start that
        # carries one. `install_own_path` already turned the reserve into that `--expert-vram`.
        start = without(start, {"--vram-reserve-mib"})

    if not config.is_file():
        sys.exit(
            f"{config.name} is not installed: run `pixi run strata-install <profile>` first "
            f"(there is no preparation for this profile in {ini_path()})"
        )

    # setup.py's plain start picks the newest of all installed run configs. Several profiles
    # live in this one env, so show it only this profile's config instead of touching files
    # to make one newest: installing another model can never change which one starts.
    installed_configs = setup.installed_configs
    setup.installed_configs = lambda: [config]
    # Let the server replace this process: the pid start-strata.sh records is then the
    # server's own, and SIGTERM lands in the code that answers the engine with QUIT --
    # the same reason upstream sets this for docker stop.
    os.environ["STRATA_EXECV"] = "1"
    code = run_setup(setup, [*data_dir, *render(start)])
    setup.installed_configs = installed_configs
    return code


if __name__ == "__main__":
    sys.exit(main())
