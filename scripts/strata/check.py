#!/usr/bin/env python3
"""Check the installed Strata engine, vision reader, stamps and dynamic links.

Run through the environment whose build is being checked:

    pixi run -e strata-cuda strata-check
    pixi run -e strata-rocm strata-check

The environment carries no compiler, so a recipe that silently stopped compiling would
otherwise leave its engine absent; the check also verifies that the installed engine was
built from the installed app tree and resolves every shared library.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from common import app_backend, app_dir, backend, load_setup, q4_lite_component


def die(message: str) -> None:
    print(f"strata-check: {message}", file=sys.stderr)
    raise SystemExit(1)


def archs(raw: str, hip: bool) -> list:
    items = [a.strip() for a in raw.replace(",", ";").split(";") if a.strip()]
    if hip:
        return items
    return [int(a.split("-")[0]) for a in items if a.split("-")[0].isdigit()]


def links(exe: Path, env: dict[str, str], rocm: str | None) -> None:
    done = subprocess.run(
        ["ldd", str(exe)], check=False, capture_output=True, text=True, env=env
    )
    if done.returncode:
        die(f"{exe.name}: ldd failed: {(done.stderr or done.stdout).strip()}")
    lines = done.stdout.splitlines()
    missing = [line.strip() for line in lines if "not found" in line]
    if missing:
        die(f"{exe.name}: unresolved links: {'; '.join(missing)}")
    if rocm:
        roots = {rocm.rstrip("/"), os.path.realpath(rocm).rstrip("/")}
        pattern = re.compile(r"lib(?:amdhip64|hipblas|rocblas|hipblaslt)\.so")
        wrong = [
            line.strip()
            for line in lines
            if pattern.search(line) and not any(f"{root}/" in line for root in roots)
        ]
        if wrong:
            die(
                f"{exe.name}: HIP libraries resolve outside {rocm}: " + "; ".join(wrong)
            )


def main() -> int:
    selected = backend()
    app = app_dir()
    if app_backend(app) != selected:
        die(f"{app} was not built for the {selected} backend")
    try:
        package = json.loads((app / "BUILD.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        die(f"{app / 'BUILD.json'} is missing or unreadable: {exc}")
    engine = app / "terminal" / "engine"
    if not engine.is_dir():
        engine = app / "engine"
    try:
        stamp = json.loads((engine / "BUILD.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        die(f"{engine / 'BUILD.json'} is missing or unreadable: {exc}")
    if stamp.get("backend") != selected:
        die(f"{engine / 'BUILD.json'} is a {stamp.get('backend')} build")
    if str(package.get("version")) != str(stamp.get("version")):
        die(f"app version {package.get('version')} != engine {stamp.get('version')}")

    if selected == "hip":
        expected = archs(
            os.environ.get("STRATA_HIP_ARCHITECTURES", "gfx1150"), hip=True
        )
        rocm = (
            os.environ.get("STRATA_ROCM_PATH")
            or package.get("rocm_path")
            or "/opt/rocm/core-10.0"
        )
        if stamp.get("rocm") != rocm:
            die(f"engine ROCm {stamp.get('rocm')} != {rocm}")
    else:
        expected = archs(os.environ.get("STRATA_CUDA_ARCHITECTURES", "86"), hip=False)
        rocm = None
    if stamp.get("archs") != expected:
        die(f"engine architectures {stamp.get('archs')} != expected {expected}")

    setup = load_setup(app)
    src = setup.source_hash(setup.ENGINE_SOURCES)
    if stamp.get("src") != src:
        die(f"engine source hash {stamp.get('src')} != app tree {src}")
    vision_src = setup.source_hash(setup.VISION_SOURCES)
    if stamp.get("vision_src") != vision_src:
        die(f"vision source hash {stamp.get('vision_src')} != app tree {vision_src}")
    if stamp.get("vision") != "gpu":
        die(f"the vision reader is not the GPU build: {stamp.get('vision')}")
    if selected == "hip" and stamp.get("vision_archs") != expected:
        die(f"vision architectures {stamp.get('vision_archs')} != expected {expected}")

    engines = ["strata", "strata-vision"]
    if selected == "hip":
        engines += ["strata-device", "strata-vision-hip"]

    prefix = Path(os.environ["CONDA_PREFIX"])
    env = dict(os.environ)
    if selected == "cuda":
        existing = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [
                str(prefix / "lib"),
                str(prefix / "lib64"),
                *([existing] if existing else []),
            ]
        )
    for name in engines:
        exe = engine / name
        if not os.access(exe, os.X_OK):
            die(f"{exe} is missing or not executable")
        links(exe, env, rocm)

    # The Qwen4 GGUF path runs on the q4_lite shape engine component packaged by
    # the recipe, not on the flash_next engine above.
    from strata_control import engine_component as ec
    from strata_control import shape_engine

    components = prefix / ".local" / "share" / "strata" / "components"
    os.environ["STRATA_COMPONENTS_DIR"] = str(components)
    q4_lite_component(app, selected)
    try:
        q4 = shape_engine.find("q4_lite", components, backend=selected, full=True)
    except (shape_engine.ShapeEngineMissing, ec.EngineIntegrityError) as exc:
        die(f"the q4_lite shape engine component is missing or damaged: {exc}")
    if q4.backend != selected or q4.version != setup.source_version():
        die(
            f"q4_lite component is {q4.version} {q4.backend}, expected "
            f"{setup.source_version()} {selected}"
        )
    if q4.shape != "q4_lite" or "strata_on_main" not in (q4.raw.get("features") or []):
        die("q4_lite component has the wrong shape or capabilities")
    q4_exe = q4.exe
    if not os.access(q4_exe, os.X_OK):
        die(f"{q4_exe} is missing or not executable")
    geom = subprocess.run(
        [str(q4_exe), "--geometry"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if geom.returncode or geom.stdout.strip() != "q4_lite":
        die(f"{q4_exe} --geometry reported {geom.stdout.strip()!r}, not q4_lite")
    links(q4_exe, env, rocm)
    q4_vision = q4.root / "strata-vision"
    if not q4_vision.is_file():
        die(f"{q4_vision} is missing from the q4_lite component")
    links(q4_vision, env, rocm)

    arch_label = ", ".join(str(a) for a in stamp["archs"])
    print(
        f"strata {package.get('version')}: {selected} {arch_label}, "
        f"src {str(stamp['src'])[:12]}, {len(engines)} programs + "
        f"q4_lite {q4.version} OK"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
