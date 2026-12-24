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
export BACKEND="${BACKEND:-cuda}"
export MAYA_CUDA_ARCHITECTURES="${MAYA_CUDA_ARCHITECTURES:-86}"
export MAYA_HIP_ARCHITECTURES="${MAYA_HIP_ARCHITECTURES:-gfx1150}"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm/core-10.0}"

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

python - "${APPDIR}" "${LLAMA_COMMIT}" "${BACKEND}" "${ROCM_PATH}" <<'PYEOF'
import json
import os
import pathlib
import sys

app = pathlib.Path(sys.argv[1])
meta = {
    "version": (app / "VERSION").read_text(encoding="utf-8").strip(),
    "llama_cpp_commit": sys.argv[2],
    "llama_dir": "third_party/llama.cpp",
    "backend": sys.argv[3],
}
if sys.argv[3] == "rocm":
    meta["rocm_path"] = sys.argv[4]
(app / "BUILD.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
print(f"  app tree: {app} ({meta})", flush=True)
PYEOF

# Maya's own CMake invocation (maya.py's compile_engine/compile_engine_hip), minus
# what only makes sense on the machine that runs the engine: architecture lists come
# from the recipe and the toolkit is either this prefix or the system ROCm.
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

backend = os.environ["BACKEND"]
if backend == "rocm":
    # Upstream compile_engine_hip: HIP + the mandatory GGML MMQ prefill path and
    # the same architecture list for the engine and Qwen4. No conda HIP packages
    # are used; ROCM_PATH names the host's complete system installation.
    root = pathlib.Path(os.environ["ROCM_PATH"])
    archs = [
        a.strip()
        for a in os.environ["MAYA_HIP_ARCHITECTURES"].replace(",", ";").split(";")
        if a.strip()
    ]
    if not archs:
        sys.exit("MAYA_HIP_ARCHITECTURES is empty")
    if not (root / "bin" / "hipcc").is_file():
        sys.exit(f"no hipcc in {root}/bin; set MAYA_ROCM_PATH to the system ROCm prefix")
    if not (root / "include" / "hip" / "hip_runtime.h").is_file():
        sys.exit(f"no HIP headers in {root}/include; install the system ROCm development files")
    if not any((root / d / "cmake" / "hip-lang" / "hip-lang-config.cmake").is_file() for d in ("lib", "lib64")):
        sys.exit(f"no CMake HIP language package under {root}; install the system ROCm development files")
    if not any(list((root / d).glob("libhipblas.so*")) for d in ("lib", "lib64")):
        sys.exit(f"no libhipblas.so under {root}; install the system ROCm BLAS development package")

    clang = next(
        (
            p
            for p in (
                root / "llvm" / "bin" / "clang++",
                root / "lib" / "llvm" / "bin" / "clang++",
                root / "lib64" / "llvm" / "bin" / "clang++",
                root / "lib64" / "rocm" / "llvm" / "bin" / "clang++",
                root / "bin" / "clang++",
            )
            if p.is_file()
        ),
        None,
    )
    if clang is None:
        sys.exit(f"no HIP clang++ under {root}; set MAYA_ROCM_PATH to a complete ROCm prefix")
    cmake = shutil.which("cmake")
    ninja = shutil.which("ninja")
    host = shutil.which("x86_64-conda-linux-gnu-c++") or shutil.which("g++")
    missing = [n for n, p in (("cmake", cmake), ("ninja", ninja)) if not p]
    if missing:
        sys.exit(f"the build environment has no {', '.join(missing)} (recipe build requirements)")

    lib_dirs = [str(p) for p in (root / "lib", root / "lib64") if p.is_dir()]
    os.environ.update(
        {
            "HIP_PLATFORM": "amd",
            "HIP_COMPILER": "clang",
            "HIP_RUNTIME": "rocclr",
            "ROCM_PATH": str(root),
            "HIP_PATH": str(root),
            "LD_LIBRARY_PATH": os.pathsep.join(
                lib_dirs + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else [])
            ),
            "PATH": os.pathsep.join([str(root / "bin"), str(clang.parent), os.environ.get("PATH", "")]),
        }
    )
    llama = app / "third_party" / "llama.cpp"
    build = app / "build-hip"
    hip_archs = ";".join(archs)
    hip_flags = f"--rocm-path={root}"
    # Match conda GCC's sysroot and library search for ROCm clang's host link;
    # its linker scripts otherwise name absolute /lib64 paths that do not exist
    # in the build sandbox.
    if os.environ.get("CONDA_BUILD_SYSROOT"):
        hip_flags = f"--sysroot={os.environ['CONDA_BUILD_SYSROOT']} {hip_flags}"
        build_prefix = pathlib.Path(os.environ.get("BUILD_PREFIX", str(prefix)))
        gcc_root = build_prefix / "lib" / "gcc"
        gcc_dirs = sorted(
            p for p in gcc_root.glob("x86_64-conda-linux-gnu/*") if (p / "libstdc++.so").is_file()
        )
        if gcc_dirs:
            gcc = gcc_dirs[-1]
            hip_flags += (
                f" -B{gcc} -L{gcc} -L{prefix / 'lib'}"
                f" -isystem {gcc}/include/c++ -isystem {gcc}/include/c++/x86_64-conda-linux-gnu"
                f" -isystem {gcc}/include/c++/backward"
            )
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
        "-DMAYA_ENABLE_HIP=ON",
        "-DMAYA_ENABLE_CUDA=OFF",
        "-DMAYA_PREFILL_MMQ=ON",
        "-DMAYA_NATIVE_EXPERTS=ON",
        "-DMAYA_BUILD_TESTS=OFF",
        f"-DCMAKE_HIP_ARCHITECTURES={hip_archs}",
        f"-DQ4_HIP_ARCHITECTURES={hip_archs}",
        f"-DCMAKE_HIP_COMPILER={clang}",
        f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={root}",
        f"-DCMAKE_PREFIX_PATH={root}",
        f"-DCMAKE_HIP_FLAGS={hip_flags}",
        f"-DCMAKE_INSTALL_RPATH={os.pathsep.join(lib_dirs)}",
        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
        f"-DMAYA_GGML_DIR={llama}",
    ]
    print(
        f"  system ROCm {root}, HIP compiler {clang}, host compiler {host}, architectures {hip_archs}",
        flush=True,
    )
    subprocess.run(conf, check=True)
    targets = ("maya-hy4", "maya-qwen4moe")
    jobs = str(max(1, min(4, (os.cpu_count() or 4) // 2)))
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

    meta = {
        "backend": "hip",
        "src": S.source_hash(S.ENGINE_SOURCES),
        "archs": archs,
        "rocm": str(root),
        "gpu_ids": [],
        "llama": str(llama),
        "lib_dirs": lib_dirs,
        "host_compiler": host,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "targets": list(targets),
    }
    (build / "MAYA-BUILD.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")

    # Without a compiler in the environment the object files are dead weight:
    # ship the binary and the stamp, as for the CUDA build below.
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
    print(f"  engines: {', '.join(p.name for p in exes)} (src {meta['src']}, {hip_archs})", flush=True)
    sys.exit(0)
if backend != "cuda":
    sys.exit(f"unknown backend {backend!r}; expected cuda or rocm")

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
    "backend": "cuda",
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
