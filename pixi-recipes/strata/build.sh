#!/usr/bin/env bash
set -euo pipefail

# Strata publishes no Linux prebuilt, so the engine and the image encoder are
# compiled here; the first start then only downloads the model.
# CUDA_ARCHITECTURES (recipe.yaml) is the GPU list to embed; no GPU is needed at
# build time.

# rattler-build extracts each source into <work>/<target_directory>, but SRC_DIR
# has moved between versions, so both layouts are accepted.
WORK="$(cd "${SRC_DIR}" && pwd)"
if [ ! -f "${WORK}/strata/setup.py" ] && [ ! -f "${WORK}/strata/terminal/setup.py" ]; then
    WORK="$(cd "${SRC_DIR}/.." && pwd)"
fi
STRATA_SRC="${WORK}/strata"
# 0.2.16 moved setup.py into terminal/ and the engine sources into engine/. The
# source hash and the installed engine folder still follow setup.py's own
# ROOT/engine_src(), so never hardcode either one here.
if [ -f "${STRATA_SRC}/setup.py" ]; then
    SETUP_DIR="${STRATA_SRC}"
elif [ -f "${STRATA_SRC}/terminal/setup.py" ]; then
    SETUP_DIR="${STRATA_SRC}/terminal"
else
    echo "expected Strata's setup.py in ${STRATA_SRC} or ${STRATA_SRC}/terminal" >&2
    exit 1
fi
LLAMA_SRC="${WORK}/llama.cpp"
if [ ! -d "${LLAMA_SRC}/ggml" ]; then
    echo "expected the llama.cpp sources in ${WORK}" >&2
    exit 1
fi
export STRATA_SRC SETUP_DIR LLAMA_SRC
export BACKEND="${BACKEND:-cuda}"
export CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES:-86}"
export HIP_ARCHITECTURES="${HIP_ARCHITECTURES:-gfx1150}"
export ROCM_PATH="${ROCM_PATH:-/opt/rocm/core-10.0}"

python - <<'PYEOF'
import json
import os
import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, os.environ["SETUP_DIR"])
import setup  # noqa: E402  Strata's own build driver: the flags cannot drift from upstream

if setup.LLAMA_CPP_COMMIT != os.environ["LLAMA_COMMIT"]:
    sys.exit(
        f"llama_cpp_commit in recipe.yaml ({os.environ['LLAMA_COMMIT']}) does not match "
        f"this Strata tag's LLAMA_CPP_COMMIT ({setup.LLAMA_CPP_COMMIT})"
    )

# "89,120" -> CMake's semicolon-separated form
archs = [a.strip() for a in os.environ["CUDA_ARCHITECTURES"].replace(",", ";").split(";") if a.strip()]
if not archs:
    sys.exit("CUDA_ARCHITECTURES is empty")
cuda_archs = ";".join(archs)

backend = os.environ["BACKEND"]


def install_shape_engine(shape, program, backend_name, layer_archs, lib_dirs, vision_cpu=None, vision_gpu=None):
    """Install a shape engine's binaries in the prefix.

    scripts/strata writes engine-component.json at run time: rattler-build patches
    the ELF RPATHs after this script, so hashes recorded here would be stale.
    """
    version = setup.source_version()
    comp = (
        pathlib.Path(os.environ["PREFIX"])
        / ".local"
        / "share"
        / "strata"
        / "components"
        / "shapes"
        / shape
        / "engine"
        / f"{version}-linux-x86_64-{backend_name}"
    )
    shutil.rmtree(comp, ignore_errors=True)
    comp.mkdir(parents=True)
    shutil.copy2(program, comp / ("strata-glimmer" if shape == "glimmer" else setup.EXE))
    if vision_cpu is not None:
        shutil.copy2(vision_cpu, comp / setup.VEXE)
    if vision_gpu is not None and vision_gpu.is_file():
        shutil.copy2(vision_gpu, comp / setup.HVEXE)
    manifest_archs = (
        [a if a.startswith(("sm_", "compute_")) else f"sm_{a}" for a in layer_archs]
        if backend_name == "cuda"
        else list(layer_archs)
    )
    build_meta = {
        "source": "local",
        "shape": shape,
        "backend": backend_name,
        "version": version,
        "archs": manifest_archs,
        "lib_dirs": lib_dirs,
    }
    (comp / "BUILD.json").write_text(
        json.dumps(build_meta, indent=1) + "\n", encoding="utf-8"
    )
    print(f"  {shape} shape engine binaries: {comp}", flush=True)
    return comp


def install_q4_lite(program, vision_cpu, vision_gpu, backend_name, layer_archs, lib_dirs):
    return install_shape_engine(
        "q4_lite", program, backend_name, layer_archs, lib_dirs, vision_cpu, vision_gpu
    )


if backend == "rocm":
    # Upstream's HIP build path (setup.build_engine_hip/build_vision_hip), with
    # the toolchain and architectures supplied by the recipe instead of detected
    # from a GPU. The runtime environment still carries no compiler.
    root = pathlib.Path(os.environ["ROCM_PATH"])
    archs = [
        a.strip()
        for a in os.environ["HIP_ARCHITECTURES"].replace(",", ";").split(";")
        if a.strip()
    ]
    if not archs:
        sys.exit("HIP_ARCHITECTURES is empty")
    if not (root / "bin" / "hipcc").is_file():
        sys.exit(f"no hipcc in {root}/bin; set STRATA_ROCM_PATH to the system ROCm prefix")
    missing = setup.rocm_dev_missing(root)
    if missing:
        sys.exit(f"system ROCm {root} lacks HIP development files: {', '.join(missing)}")
    version = setup.rocm_version(root)
    if version is not None and version < (7, 0):
        sys.exit(f"system ROCm {version[0]}.{version[1]} is too old; Strata HIP needs 7 or newer")
    hipblas_dirs = setup.rocm_hipblas_dirs(root)
    if not hipblas_dirs:
        sys.exit(f"no libhipblas.so in {root}; install the system ROCm BLAS development package")
    clang = setup.rocm_clang(root)
    if not clang.is_file():
        sys.exit(f"no HIP clang++ under {root}; set STRATA_ROCM_PATH to a complete ROCm prefix")

    bitcode = next(
        (
            p
            for p in (
                root / "lib" / "llvm" / "amdgcn" / "bitcode",
                root / "amdgcn" / "bitcode",
            )
            if p.is_dir()
        ),
        root / "amdgcn" / "bitcode",
    )
    lib_dirs = list(
        dict.fromkeys(
            [str(root / "lib")]
            + [str(p) for p in (root / "lib64",) if p.is_dir()]
            + [str(p) for p in hipblas_dirs]
        )
    )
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
            "PATH": os.pathsep.join(
                [str(root / "bin"), str(clang.parent), os.environ.get("PATH", "")]
            ),
        }
    )
    hip_flags = f"-isystem {root}/include --rocm-path={root}"
    if bitcode.is_dir():
        hip_flags += f" --rocm-device-lib-path={bitcode}"
    # conda's libm.so is a linker script naming /lib64/libm.so.6. ROCm clang
    # does not inherit the conda GCC driver's sysroot and -B search path, so
    # provide both explicitly or the final HIP link cannot find libm/libstdc++.
    if os.environ.get("CONDA_BUILD_SYSROOT"):
        hip_flags = f"--sysroot={os.environ['CONDA_BUILD_SYSROOT']} {hip_flags}"
        build_prefix = pathlib.Path(os.environ.get("BUILD_PREFIX", os.environ["PREFIX"]))
        gcc_root = build_prefix / "lib" / "gcc"
        gcc_dirs = sorted(
            p for p in gcc_root.glob("x86_64-conda-linux-gnu/*") if (p / "libstdc++.so").is_file()
        )
        if gcc_dirs:
            gcc = gcc_dirs[-1]
            hip_flags += (
                f" -B{gcc} -L{gcc} -L{pathlib.Path(os.environ['PREFIX']) / 'lib'}"
                f" -isystem {gcc}/include/c++ -isystem {gcc}/include/c++/x86_64-conda-linux-gnu"
                f" -isystem {gcc}/include/c++/backward"
            )
    rpath = ":".join(lib_dirs)
    common = [
        f"-DCMAKE_HIP_COMPILER={clang}",
        f"-DCMAKE_HIP_COMPILER_ROCM_ROOT={root}",
        "-DCMAKE_PREFIX_PATH=" + ";".join([str(root), *lib_dirs]),
        f"-DCMAKE_HIP_FLAGS={hip_flags}",
        f"-DCMAKE_INSTALL_RPATH={rpath}",
        "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON",
        *setup.host_compiler_defs(False),
    ]
    print(
        f"  system ROCm {root}, HIP compiler {clang}, architectures {';'.join(archs)}",
        flush=True,
    )
    engine_defs = [
        "-DSTRATA_ENABLE_HIP=ON",
        "-DSTRATA_ENABLE_CUDA=OFF",
        "-DSTRATA_BUILD_TESTS=OFF",
        "-DSTRATA_Q6K_EXPERTS=ON",
        "-DCMAKE_HIP_ARCHITECTURES=" + ";".join(archs),
        *common,
    ]
    setup.cmake_build(
        setup.engine_src(),
        setup.ROOT / "build-hip",
        "strata",
        engine_defs,
        None,
        "",
    )
    # strata-device is the HIP ordinal probe used by setup and serve/server.py;
    # it is a separate CMake target, not a dependency of strata.
    subprocess.run(
        [
            shutil.which("cmake"),
            "--build",
            str(setup.ROOT / "build-hip"),
            "--target",
            "strata-device",
            "-j",
            str(max(2, (os.cpu_count() or 4) // 2)),
        ],
        check=True,
    )

    eng = setup.ROOT / "engine"
    eng.mkdir(exist_ok=True)
    shutil.copy2(setup.ROOT / "build-hip" / setup.EXE, eng / setup.EXE)
    shutil.copy2(setup.ROOT / "build-hip" / "strata-device", eng / "strata-device")
    kq = setup.ROOT / "build-hip" / setup.KQ_LIB
    if kq.is_file():
        shutil.copy2(kq, eng / setup.KQ_LIB)
    else:
        (eng / setup.KQ_LIB).unlink(missing_ok=True)

    # HIP always carries the CPU picture reader as fallback. The GPU reader is
    # optional upstream; a failed HIP vision build must not discard the engine.
    setup.cmake_build(
        setup.ROOT / "tools" / "vision",
        setup.ROOT / "build-vision",
        "strata-vision",
        [
            "-DSTRATA_VISION_CUDA=OFF",
            "-DSTRATA_VISION_HIP=OFF",
            "-DSTRATA_PORTABLE=OFF",
            *setup.host_compiler_defs(False),
        ],
        None,
        "",
    )
    shutil.copy2(setup.ROOT / "build-vision" / "bin" / setup.VEXE, eng / setup.VEXE)
    vision_gpu = False
    try:
        setup.cmake_build(
            setup.ROOT / "tools" / "vision",
            setup.ROOT / "build-vision-hip",
            "strata-vision",
            [
                "-DSTRATA_VISION_HIP=ON",
                "-DSTRATA_VISION_HIP_ARCHS=" + ";".join(archs),
                "-DSTRATA_PORTABLE=OFF",
                *common,
            ],
            None,
            "",
        )
        shutil.copy2(
            setup.ROOT / "build-vision-hip" / "bin" / setup.HVEXE,
            eng / setup.HVEXE,
        )
        vision_gpu = True
    except (Exception, SystemExit) as exc:  # noqa: BLE001 - CPU pictures remain usable
        print(f"  HIP picture reader did not compile; using CPU fallback: {exc}", flush=True)

    if vision_gpu:
        # tools/vision forces INSTALL_RPATH=$ORIGIN, which hides the system HIP
        # BLAS libraries after installation. Keep $ORIGIN for relocatability and
        # add the same ROCm directories recorded in BUILD.json.
        patchelf = shutil.which("patchelf")
        if patchelf is None:
            sys.exit("patchelf is required to make the HIP picture reader relocatable")
        subprocess.run(
            [
                patchelf,
                "--set-rpath",
                ":".join(["$ORIGIN", *lib_dirs]),
                str(eng / setup.HVEXE),
            ],
            check=True,
        )

    setup.cmake_build(
        setup.engine_src(),
        setup.ROOT / "build-hip-q4-lite",
        "strata",
        [*engine_defs, "-DSTRATA_GEOMETRY=q4_lite"],
        None,
        "",
    )
    install_q4_lite(
        setup.ROOT / "build-hip-q4-lite" / setup.EXE,
        eng / setup.VEXE,
        eng / setup.HVEXE if vision_gpu else None,
        "hip",
        archs,
        lib_dirs,
    )

    # The signed feed has no Linux gfx1150 HIP package for Muse-Glimmer 1.5
    # (its HIP builds cover gfx1151, gfx103x, gfx110x and gfx120x only), so
    # compile its cleanroom HIP engine against the same system ROCm. Its
    # drafter, mmproj and GGUF come from the shared Hub cache at run time.
    # The parent engine CMakeLists only allows STRATA_BUILD_GLIMMER for CUDA,
    # so build the glimmer tree standalone for HIP.
    setup.cmake_build(
        setup.engine_src() / "src" / "glimmer",
        setup.ROOT / "build-hip-glimmer",
        "strata-glimmer",
        [
            "-DSTRATA_ENABLE_HIP=ON",
            "-DSTRATA_ENABLE_CUDA=OFF",
            "-DSTRATA_BUILD_TESTS=OFF",
            "-DCMAKE_HIP_ARCHITECTURES=" + ";".join(archs),
            *common,
        ],
        None,
        "",
    )
    install_shape_engine(
        "glimmer",
        setup.ROOT / "build-hip-glimmer" / "strata-glimmer",
        "hip",
        archs,
        lib_dirs,
    )

    meta = {
        "source": "local-hip",
        "backend": "hip",
        "version": setup.source_version(),
        "archs": archs,
        "vision": "gpu" if vision_gpu else "cpu",
        "vision_src": setup.source_hash(setup.VISION_SOURCES),
        "vision_cpu": setup.VEXE,
        "lib_dirs": lib_dirs,
        "rocm": str(root),
        "isa_floor": "",
        "src": setup.source_hash(setup.ENGINE_SOURCES),
    }
    if vision_gpu:
        meta["vision_archs"] = archs
        meta["vision_gpu"] = setup.HVEXE
    (eng / "BUILD.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"  engine: {meta}", flush=True)
    sys.exit(0)
elif backend != "cuda":
    sys.exit(f"unknown backend {backend!r}; expected cuda or rocm")

nvcc, version = setup.find_nvcc()
if nvcc is None:
    sys.exit("no nvcc in the build environment (the recipe's cuda-nvcc build requirement)")
print(f"  nvcc {nvcc} (CUDA {version[0]}.{version[1]}), architectures {cuda_archs}", flush=True)

# engine_defs adds -DSTRATA_EXPERIMENTAL_SM60=ON for a card below sm_75 or a
# CUDA 12 toolkit; without it a Pascal engine cannot run. The toolkit major
# comes from the nvcc that builds, not from the recipe's cuda-version pin.
# arch_nums is the same digits BUILD.json records; an architecture name CMake
# spells with a suffix ("90a", "compute_90") cannot be a Pascal card, so it
# skips the floor check.
arch_nums = [int(a.split("-")[0]) for a in archs if a.split("-")[0].isdigit()]
toolkit = int(version[0])

# Two of upstream's def helpers are not called, both being about the machine that
# runs setup.py rather than about this package:
#   toolkit_root_defs -> -DCUDAToolkit_ROOT. The build env has exactly one toolkit,
#       in ${PREFIX}, and CMake's own search beats pointing it at a conda prefix
#       (conda ships libraries in lib/, FindCUDAToolkit looks for lib64 first).
#   isa_floor_defs -> the older-CPU engine (STRATA_ISA_FLOOR). A package must not
#       be tuned to the build host, so this builds the normal engine.
engine_defs = [
    "-DSTRATA_ENABLE_CUDA=ON",
    "-DSTRATA_BUILD_TESTS=OFF",
    "-DSTRATA_Q6K_EXPERTS=ON",
    f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}",
    f"-DCMAKE_CUDA_COMPILER={nvcc}",
    *setup.host_compiler_defs(True),
    *(setup.engine_defs(arch_nums, toolkit) if arch_nums else []),
]
setup.cmake_build(
    setup.engine_src(),
    setup.ROOT / "build",
    "strata",
    engine_defs,
    None,
    "build-strata.bat",
)
# Upstream's vision defs: Strata's own tower, the same host compilers.
vision_defs = [
    "-DSTRATA_VISION_CUDA=ON",
    "-DSTRATA_PORTABLE=OFF",
    *setup.host_compiler_defs(True),
    f"-DCMAKE_CUDA_ARCHITECTURES={cuda_archs}",
    f"-DCMAKE_CUDA_COMPILER={nvcc}",
]
setup.cmake_build(
    setup.ROOT / "tools" / "vision",
    setup.ROOT / "build-vision",
    "strata-vision",
    vision_defs,
    None,
    "build-vision.bat",
)

# BUILD.json decides at the first start whether the engine is current: source=local
# plus a matching src hash means nothing is compiled again, so the runtime never
# needs a compiler. `cuda_dirs` is where the engine's shared libraries are found
# after installation; rattler-build rewrites the prefix in this file and the server
# prepends the result to LD_LIBRARY_PATH.
eng = setup.ROOT / "engine"
eng.mkdir(exist_ok=True)
shutil.copy2(setup.ROOT / "build" / setup.EXE, eng / setup.EXE)
shutil.copy2(setup.ROOT / "build-vision" / "bin" / setup.VEXE, eng / setup.VEXE)
# libstrata_kq.so: llama.cpp's MMQ prompt instances in a library of their own, so the
# engine does not pay VRAM for them at every start. Normally absent since 0.2.14
# (STRATA_MMQ defaults OFF); the copy stays for an A/B build where the loader wants it.
kq = setup.ROOT / "build" / setup.KQ_LIB
if kq.is_file():
    shutil.copy2(kq, eng / setup.KQ_LIB)
    print(f"  K-quant prompt kernels: {setup.KQ_LIB}", flush=True)
else:
    (eng / setup.KQ_LIB).unlink(missing_ok=True)

meta = {
    "source": "local",
    "backend": "cuda",
    "version": setup.source_version(),
    "archs": arch_nums,
    "vision": "gpu",
    "cuda_dirs": [str(pathlib.Path(os.environ["PREFIX"]) / "lib")],
    "src": setup.source_hash(setup.ENGINE_SOURCES),
    "vision_src": setup.source_hash(setup.VISION_SOURCES),
}
(eng / "BUILD.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print(f"  engine: {meta}", flush=True)

setup.cmake_build(
    setup.engine_src(),
    setup.ROOT / "build-q4-lite",
    "strata",
    [*engine_defs, "-DSTRATA_GEOMETRY=q4_lite"],
    None,
    "build-strata.bat",
)
install_q4_lite(
    setup.ROOT / "build-q4-lite" / setup.EXE,
    eng / setup.VEXE,
    None,
    "cuda",
    archs,
    meta["cuda_dirs"],
)
PYEOF

# Every part ENGINE_SOURCES names must be installed byte for byte, plus
# terminal/tools/vision and engine/third_party/stb (VISION_SOURCES) and
# engine/third_party/strata-gguf-py (the preparation tools). source_hash()
# fingerprints the sources at the first start, and a missing one makes the engine
# look stale, which sends setup.py to a compile it cannot do (no CUDA Toolkit in
# the env) and then to an apt/sudo prompt. `strata_control/` is imported at
# module level by setup.py and serve/server.py, so an app tree without it cannot
# even be loaded. The three requirements files are what setup.py reads to build
# its own package list; the wrapper checks this env instead of pip-installing.
APPDIR="${PREFIX}/opt/strata"
rm -rf "${APPDIR}"
mkdir -p "${APPDIR}/terminal" "${APPDIR}/engine"
cp -a "${SETUP_DIR}/." "${APPDIR}/terminal/"
cp -a "${WORK}/strata/engine/." "${APPDIR}/engine/"
python - "${APPDIR}" "${BACKEND}" "${ROCM_PATH}" <<'PYEOF'
import json
import pathlib
import sys

app = pathlib.Path(sys.argv[1])
engine_stamp = app / "terminal" / "engine" / "BUILD.json"
meta = json.loads(engine_stamp.read_text(encoding="utf-8"))
package = {
    "version": meta["version"],
    "backend": sys.argv[2],
}
if sys.argv[2] == "rocm":
    package["rocm_path"] = sys.argv[3]
(app / "BUILD.json").write_text(json.dumps(package, indent=1) + "\n", encoding="utf-8")
PYEOF
# Not hashed and not shipped.
rm -rf "${APPDIR}/terminal/build" "${APPDIR}/terminal/build-vision" \
    "${APPDIR}/terminal/build-hip" "${APPDIR}/terminal/build-vision-hip" \
    "${APPDIR}/terminal/build-q4-lite" "${APPDIR}/terminal/build-hip-q4-lite" \
    "${APPDIR}/terminal/build-hip-glimmer" \
    "${APPDIR}/terminal/tests" "${APPDIR}/terminal/bench" "${APPDIR}/terminal/ref" \
    "${APPDIR}/engine/tests" "${APPDIR}/engine/bench" "${APPDIR}/engine/spark" \
    "${APPDIR}/engine/metal" "${APPDIR}/engine/sycl"
chmod +x "${APPDIR}/terminal/engine/strata" "${APPDIR}/terminal/engine/strata-vision"
if [ "${BACKEND}" = rocm ]; then
    chmod +x "${APPDIR}/terminal/engine/strata-device"
    if [ -f "${APPDIR}/terminal/engine/strata-vision-hip" ]; then
        chmod +x "${APPDIR}/terminal/engine/strata-vision-hip"
    fi
fi

rm -rf "${SETUP_DIR}/build" "${SETUP_DIR}/build-vision" \
    "${SETUP_DIR}/build-hip" "${SETUP_DIR}/build-vision-hip" \
    "${SETUP_DIR}/build-q4-lite" "${SETUP_DIR}/build-hip-q4-lite" \
    "${SETUP_DIR}/build-hip-glimmer"

echo "strata installed to ${APPDIR}"
