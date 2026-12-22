#!/usr/bin/env python3
"""Check the installed Maya engines, their stamps and their dynamic links.

Run through the environment whose build is being checked:

    pixi run -e maya-cuda maya-check
    pixi run -e maya-rocm maya-check

The environment carries no compiler, so a recipe that silently stopped compiling would
otherwise leave its engines absent; the check also verifies that the engines in the
package were built from the installed app tree and resolve every shared library.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

from common import app_backend, backend, package_app_dir

TARGETS = ("maya-hy4", "maya-qwen4moe")


def die(message: str) -> None:
    print(f"maya-check: {message}", file=sys.stderr)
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
    app = package_app_dir()
    if app_backend(app) != selected:
        die(f"{app} was not built for the {selected} backend")
    try:
        meta = json.loads((app / "BUILD.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        die(f"{app / 'BUILD.json'} is missing or unreadable: {exc}")
    if meta.get("llama_dir") != "third_party/llama.cpp":
        die(f"{app / 'BUILD.json'} names another llama.cpp directory: {meta}")
    if not (app / "third_party" / "llama.cpp" / "CMakeLists.txt").is_file():
        die("the packaged llama.cpp source is missing")

    build = app / ("build-hip" if selected == "hip" else "build")
    try:
        stamp = json.loads((build / "MAYA-BUILD.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        die(f"{build / 'MAYA-BUILD.json'} is missing or unreadable: {exc}")
    if stamp.get("backend", "cuda") != selected:
        die(f"{build / 'MAYA-BUILD.json'} is a {stamp.get('backend')} build")
    if sorted(stamp.get("targets") or []) != sorted(TARGETS):
        die(f"unexpected engine targets: {stamp.get('targets')}")
    if selected == "hip":
        expected = archs(os.environ.get("MAYA_HIP_ARCHITECTURES", "gfx1150"), hip=True)
    else:
        expected = archs(os.environ.get("MAYA_CUDA_ARCHITECTURES", "86"), hip=False)
    if stamp.get("archs") != expected:
        die(f"engine architectures {stamp.get('archs')} != expected {expected}")
    rocm = None
    if selected == "hip":
        rocm = (
            os.environ.get("MAYA_ROCM_PATH")
            or meta.get("rocm_path")
            or "/opt/rocm/core-10.0"
        )
        if stamp.get("rocm") != rocm:
            die(f"engine ROCm {stamp.get('rocm')} != {rocm}")

    sys.path.insert(0, str(app))
    import setup as upstream_setup

    src = upstream_setup.source_hash(upstream_setup.ENGINE_SOURCES)
    if stamp.get("src") != src:
        die(f"engine source hash {stamp.get('src')} != app tree {src}")

    prefix = Path(os.environ["CONDA_PREFIX"])
    env = dict(os.environ)
    if selected == "cuda":
        lib_dirs = [prefix / "lib", prefix / "lib64"]
        existing = env.get("LD_LIBRARY_PATH")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            [*(str(d) for d in lib_dirs), *([existing] if existing else [])]
        )
    for target in TARGETS:
        exe = build / target
        if not os.access(exe, os.X_OK):
            die(f"{exe} is missing or not executable")
        links(exe, env, rocm)

    arch_label = ", ".join(str(a) for a in stamp["archs"])
    print(
        f"maya {meta.get('version')}: {selected} {arch_label}, "
        f"src {str(stamp['src'])[:12]}, {len(TARGETS)} engines OK"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
