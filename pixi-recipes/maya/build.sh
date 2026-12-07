#!/usr/bin/env bash
set -euo pipefail

# Project Maya publishes no Linux binary of anything: its app is Python, and each model
# family has its own C++/CUDA engine (maya, maya-ds4, maya-mm3, maya-hy4, maya-ik2,
# maya-ling, maya-qwen4moe) built against a specific llama.cpp commit.
#
# This package compiles the one engine it deploys -- `maya-hy4`, for Hy4-Flash -- so the
# environment needs no nvcc, no g++ and no CMake at run time: a GPU host that runs models
# should not carry a toolchain for them. scripts/maya-run.py then drives Maya's own setup
# with the engine step replaced by a check of this package's build, and a start of an
# installed run config compiles nothing at all.
#
# What is installed here:
#   ${PREFIX}/opt/maya/                        Maya's app tree, verbatim (setup.py writes the
#                                              run configs, data/ and the model packs inside it)
#   ${PREFIX}/opt/maya/build/maya-hy4          the engine, compiled for CUDA_ARCHITECTURES
#   ${PREFIX}/opt/maya/build/MAYA-BUILD.json   what it was built from: Maya's own stamp, which
#                                              the wrapper checks against the tree's source hash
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

# setup.py's own pin, one `LLAMA_CPP_COMMIT = "..."` line. A bump of `version:` moves it;
# this check is what keeps recipe.yaml from silently building engines against another tree.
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

# Build trees of an earlier local compile, the vendored workspace's own sources and the
# ~50 MB of test/example trees are not part of what the app runs.
rm -rf "${APPDIR}/.git" "${APPDIR}/.github" "${APPDIR}/.venv" \
    "${APPDIR}/build" "${APPDIR}/build-vision" "${APPDIR}/build-cpu" "${APPDIR}/build-hip" \
    "${APPDIR}/build-cuda" "${APPDIR}/.bench-builds"
find "${APPDIR}" -name '*.pyc' -delete
find "${APPDIR}" -name '__pycache__' -type d -prune -exec rm -rf {} +

# The llama.cpp the engines build against: setup.py hands -DMAYA_GGML_DIR this folder, and
# a first start with no --llama-dir would download and unzip the same commit instead.
mkdir -p "${APPDIR}/third_party"
cp -a "${LLAMA_SRC}" "${APPDIR}/third_party/llama.cpp"
rm -rf "${APPDIR}/third_party/llama.cpp/.git" \
    "${APPDIR}/third_party/llama.cpp/tests" \
    "${APPDIR}/third_party/llama.cpp/examples" \
    "${APPDIR}/third_party/llama.cpp/docs" \
    "${APPDIR}/third_party/llama.cpp/models" # 55 MB of vocab GGUFs the tests use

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

# ---------------------------------------------------------------------------------------
# the engine
# ---------------------------------------------------------------------------------------
# Maya's own CMake invocation (maya.py's compile_engine), minus the parts that only make
# sense on the machine that runs the engine: the architecture list comes from the recipe
# (cards are not known here), and the toolkit is this build prefix's.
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
subprocess.run(
    [cmake, "--build", str(build), "--target", "maya-hy4", "-j", jobs], check=True
)

exe = build / "maya-hy4"
if not exe.is_file():
    sys.exit("the build wrote no build/maya-hy4")
strip = shutil.which("strip")
if strip:
    subprocess.run([strip, str(exe)], check=False)

# The stamp Maya reads at a start and when preparing (build/MAYA-BUILD.json): its own
# compile_engine writes the same shape. `src` is source_hash over ENGINE_SOURCES, so a tree
# that does not match this binary is refused instead of silently used. `lib_dirs` is the
# CUDA runtime the engine links, which the server prepends to LD_LIBRARY_PATH; rattler-build
# rewrites the build prefix in this file to the install prefix.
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
    "targets": ["maya-hy4"],
}
(build / "MAYA-BUILD.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

# Without a compiler in the environment the object files are dead weight (~170 MB): ship the
# binary and the stamp. `refresh_engine` only wants to rebuild when the source moved, and that
# is a reinstalled package here.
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
print(f"  engine: {exe} (src {meta['src']}, sm_{cuda_archs})", flush=True)
PYEOF

echo "maya installed to ${APPDIR}"
