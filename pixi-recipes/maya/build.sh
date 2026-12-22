#!/usr/bin/env bash
set -euo pipefail

# Each model family has its own C++/CUDA engine. This package compiles the two it
# deploys -- `maya-hy4` and `maya-qwen4moe` -- so the environment needs no nvcc, g++ or
# CMake at run time, and scripts/maya/run.py can replace the engine step with a check
# of this build.
#
# Installed layout:
#   ${PREFIX}/opt/maya/                        Maya's app tree, verbatim (setup.py writes
#                                              run configs, data/ and model packs inside it)
#   ${PREFIX}/opt/maya/build/maya-{hy4,qwen4moe}
#                                              the engines, compiled for CUDA_ARCHITECTURES
#   ${PREFIX}/opt/maya/build/MAYA-BUILD.json   Maya's own stamp; the wrapper checks its
#                                              src hash against the tree
#   ${PREFIX}/opt/maya/third_party/llama.cpp   the llama.cpp commit setup.py pins
#   ${PREFIX}/opt/maya/BUILD.json              version + that commit, for the wrapper

WORK="$(cd "${SRC_DIR}" && pwd)"
if [ ! -f "${WORK}/maya/maya.py" ] && [ ! -f "${WORK}/maya/setup.py" ]; then
    WORK="$(cd "${SRC_DIR}/.." && pwd)"
fi
MAYA_SRC="${WORK}/maya"
LLAMA_SRC="${WORK}/llama.cpp"
if [ ! -f "${MAYA_SRC}/maya.py" ]; then
    echo "expected Project Maya's maya.py in ${MAYA_SRC}" >&2
    exit 1
fi
if [ ! -f "${LLAMA_SRC}/ggml/CMakeLists.txt" ]; then
    echo "expected the llama.cpp sources in ${LLAMA_SRC}" >&2
    exit 1
fi
export MAYA_SRC LLAMA_SRC

python - <<'PYEOF'
import os
import pathlib
import re
import shutil
import sys

src = pathlib.Path(os.environ["MAYA_SRC"])
llama = pathlib.Path(os.environ["LLAMA_SRC"])
pinned = os.environ["LLAMA_COMMIT"]

# setup.py's own pin; a bump of `version:` moves it, and this check keeps recipe.yaml
# from building the engine against another tree.
setup_py = (src / "setup.py").read_text(encoding="utf-8")
found = re.search(r'^LLAMA_CPP_COMMIT\s*=\s*"([0-9a-f]{40})"', setup_py, re.MULTILINE)
if found is None:
    sys.exit("setup.py no longer carries a literal LLAMA_CPP_COMMIT: update build.sh")
if found.group(1) != pinned:
    sys.exit(
        f"llama_cpp_commit in recipe.yaml ({pinned}) does not match this Maya tag's "
        f"LLAMA_CPP_COMMIT ({found.group(1)})"
    )

version = (src / "VERSION").read_text(encoding="utf-8").strip()
print(f"  Project Maya {version}, llama.cpp {pinned[:12]}", flush=True)
PYEOF

APPDIR="${PREFIX}/opt/maya"
rm -rf "${APPDIR}"
mkdir -p "${APPDIR}"
cp -a "${MAYA_SRC}/." "${APPDIR}/"

# Build trees of an earlier local compile, the workspace's own sources and the test
# and example trees are not part of what the app runs.
rm -rf "${APPDIR}/.git" "${APPDIR}/.github" "${APPDIR}/.venv" \
    "${APPDIR}/build" "${APPDIR}/build-vision" "${APPDIR}/build-cpu" "${APPDIR}/build-hip" \
    "${APPDIR}/build-cuda" "${APPDIR}/.bench-builds"
find "${APPDIR}" -name '*.pyc' -delete
find "${APPDIR}" -name '__pycache__' -type d -prune -exec rm -rf {} +

# The llama.cpp the engines build against: setup.py hands -DMAYA_GGML_DIR this folder
# instead of downloading the same commit.
mkdir -p "${APPDIR}/third_party"
cp -a "${LLAMA_SRC}" "${APPDIR}/third_party/llama.cpp"
rm -rf "${APPDIR}/third_party/llama.cpp/.git" \
    "${APPDIR}/third_party/llama.cpp/tests" \
    "${APPDIR}/third_party/llama.cpp/examples" \
    "${APPDIR}/third_party/llama.cpp/docs" \
    "${APPDIR}/third_party/llama.cpp/models" # 55 MB of vocab GGUFs

python - "${APPDIR}" "${LLAMA_COMMIT}" <<'PYEOF'
import json
import os
import pathlib
import sys

app = pathlib.Path(sys.argv[1])
meta = {
    "version": (app / "VERSION").read_text(encoding="utf-8").strip(),
    "llama_cpp_commit": sys.argv[2],
    "llama_dir": "third_party/llama.cpp",
}
(app / "BUILD.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
print(f"  app tree: {app} ({meta})", flush=True)
PYEOF

# Maya's own CMake invocation (maya.py's compile_engine), minus what only makes sense
# on the machine that runs the engine: the architecture list comes from the recipe and
# the toolkit is this build prefix's.
export MAYA_CUDA_ARCHITECTURES="${MAYA_CUDA_ARCHITECTURES:-86}"
export APPDIR

python - <<'PYEOF'
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

app = pathlib.Path(os.environ["APPDIR"])
prefix = pathlib.Path(os.environ["PREFIX"])
sys.path.insert(0, str(app))
import setup as S  # noqa: E402  Maya's own helper: source_hash() and ENGINE_SOURCES

archs = [
    a.strip()
    for a in os.environ["MAYA_CUDA_ARCHITECTURES"].replace(",", ";").split(";")
    if a.strip()
]
if not archs:
    sys.exit("MAYA_CUDA_ARCHITECTURES is empty")
cuda_archs = ";".join(archs)
arch_nums = [int(a.split("-")[0]) for a in archs if a.split("-")[0].isdigit()]

nvcc = shutil.which("nvcc")
cmake = shutil.which("cmake")
ninja = shutil.which("ninja")
host = shutil.which("x86_64-conda-linux-gnu-c++") or shutil.which("g++")
missing = [n for n, p in (("nvcc", nvcc), ("cmake", cmake), ("ninja", ninja)) if not p]
if missing:
    sys.exit(f"the build environment has no {', '.join(missing)} (recipe build requirements)")
print(f"  nvcc {nvcc}, host compiler {host}, architectures {cuda_archs}", flush=True)

llama = app / "third_party" / "llama.cpp"
build = app / "build"
conf = [
    cmake,
    "-G",
    "Ninja",
    f"-DCMAKE_MAKE_PROGRAM={ninja}",
    "-S",
    str(app),
    "-B",
    str(build),
    "-DCMAKE_BUILD_TYPE=Release",
    "-DMAYA_ENABLE_CUDA=ON",
    f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}",
    "-DMAYA_NATIVE_EXPERTS=ON",
    "-DMAYA_BUILD_TESTS=OFF",
    f"-DCMAKE_CUDA_COMPILER={nvcc}",
    f"-DCUDAToolkit_ROOT={prefix}",
    f"-DMAYA_GGML_DIR={llama}",
]
if host:
    conf.append(f"-DCMAKE_CUDA_HOST_COMPILER={host}")
# nvcc takes a few GB per job on the big kernels
jobs = str(max(2, min((os.cpu_count() or 4) // 2, 16)))
subprocess.run(conf, check=True)
targets = ("maya-hy4", "maya-qwen4moe")
subprocess.run(
    [cmake, "--build", str(build), "--target", *targets, "-j", jobs], check=True
)

exes = [build / name for name in targets]
for exe in exes:
    if not exe.is_file():
        sys.exit(f"the build wrote no {exe}")
strip = shutil.which("strip")
if strip:
    for exe in exes:
        subprocess.run([strip, str(exe)], check=False)

# build/MAYA-BUILD.json has the shape Maya's own compile_engine writes. `src` is
# source_hash over ENGINE_SOURCES, so a tree that does not match this binary is
# refused. `lib_dirs` is the CUDA runtime the engine links, which the server prepends
# to LD_LIBRARY_PATH; rattler-build rewrites the build prefix in this file.
lib_dirs = [
    str(p)
    for p in (
        prefix / "lib64",
        prefix / "targets" / "x86_64-linux" / "lib",
        prefix / "lib",
    )
    if p.is_dir()
]
meta = {
    "src": S.source_hash(S.ENGINE_SOURCES),
    "archs": arch_nums,
    "gpu_ids": [],
    "nvcc": nvcc,
    "host_compiler": host,
    "llama": str(llama),
    "lib_dirs": lib_dirs,
    "date": time.strftime("%Y-%m-%d %H:%M"),
    "targets": list(targets),
}
(build / "MAYA-BUILD.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

# Without a compiler in the environment the object files are dead weight: ship the
# binary and the stamp.
for name in (
    "CMakeCache.txt",
    "CMakeFiles",
    "cmake_install.cmake",
    "build.ninja",
    ".ninja_deps",
    ".ninja_log",
    "generated",
    "compile_commands.json",
):
    path = build / name
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists():
        path.unlink()
print(f"  engines: {', '.join(p.name for p in exes)} (src {meta['src']}, sm_{cuda_archs})", flush=True)
PYEOF

echo "maya installed to ${APPDIR}"
