#!/usr/bin/env bash
set -euo pipefail

# CCACHE_DIR / CCACHE_MAXSIZE come from recipe.yaml: HOME here points at the
# throwaway work dir, so the cache location cannot be left to ccache's default.
# The settings below make objects hit across build trees, which move on every
# build (rattler-build compiles in .pixi/bld/<pkg>/<hash>/, and conda prefixes
# are recreated with fresh inode timestamps):
#   base_dir       rewrite paths below the build root to CWD-relative ones, so
#                  -I/-isystem args and __FILE__ stop depending on <hash>
#   hash_dir=off   don't hash the (moving) CWD into the result
#   compilercheck  hash the compiler's contents, not its path+mtime
# Never add system_headers or include_file_mtime/include_file_ctime: the host
# prefix is passed as -isystem and CCACHE_BASEDIR rewrites its path, so those
# would mark every ${PREFIX}/include header (openssl, CUDA, vulkan) immutable
# and reuse objects compiled against a different version of them. Purge the
# cache (ccache -C) after changing the sloppiness line.
export CCACHE_BASEDIR="$(dirname "${SRC_DIR}")"
export CCACHE_NOHASHDIR=1
export CCACHE_COMPILERCHECK=content
export CCACHE_SLOPPINESS=time_macros,pch_defines,locale
# Per-build statistics, without zeroing the shared cache's counters (several
# backends may be building at once).
export CCACHE_STATSLOG="${SRC_DIR}/ccache-stats.log"
mkdir -p "${CCACHE_DIR}"

# Explicit launchers also short-circuit ggml's own GGML_CCACHE autodetection.
EXTRA_CMAKE_ARGS=(
    -DCMAKE_C_COMPILER_LAUNCHER=ccache
    -DCMAKE_CXX_COMPILER_LAUNCHER=ccache
)
INSTALL_RPATH='$ORIGIN'

case "${BACKEND}" in
    cpu)
        ;;
    cuda)
        EXTRA_CMAKE_ARGS+=(-DGGML_CUDA=ON)
        EXTRA_CMAKE_ARGS+=(-DCMAKE_CUDA_COMPILER_LAUNCHER=ccache)
        # Faster runtime for exotic KV quantization combinations, slower compile.
        EXTRA_CMAKE_ARGS+=(-DGGML_CUDA_FA_ALL_QUANTS=ON)
        # CUDA_ARCHS (LLAMA_CUDA_ARCHS in recipe.yaml): "all" keeps ggml's
        # portable list, anything else becomes CMAKE_CUDA_ARCHITECTURES.
        case "${CUDA_ARCHS:-native}" in
            all) ;;
            *)   EXTRA_CMAKE_ARGS+=(-DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS:-native}") ;;
        esac
        ;;
    vulkan)
        EXTRA_CMAKE_ARGS+=(-DGGML_VULKAN=ON)
        ;;
    rocm)
        # hipBLAS/rocBLAS are not on conda-forge, so this backend links against
        # the build host's ROCm. ROCM_PATH comes from recipe.yaml; ggml's HIP
        # CMakeLists prepends $ENV{ROCM_PATH} to CMAKE_PREFIX_PATH. Never
        # `hipconfig -R`: /usr/bin/hipconfig is a Debian alternatives symlink,
        # so its answer depends on alternatives priority.
        if [ ! -d "${ROCM_PATH:-}" ]; then
            echo "ROCM_PATH=${ROCM_PATH} does not exist." >&2
            echo "Install ROCm there, or point LLAMA_ROCM_PATH at your ROCm prefix." >&2
            exit 1
        fi
        export ROCM_PATH
        export HIP_PATH="${HIP_PATH:-${ROCM_PATH}}"
        # Ask that prefix's own hipconfig, not whichever one is on PATH.
        if [ -z "${HIPCXX:-}" ]; then
            export HIPCXX="$("${ROCM_PATH}/bin/hipconfig" -l)/clang++"
        fi
        # ROCm 10's libamdhip64.so.7 shares a soname with Ubuntu's ROCm 7.1 on
        # the default linker path; without an absolute RPATH this build binds to
        # 7.1. See the rpath_allowlist in recipe.yaml.
        INSTALL_RPATH="${INSTALL_RPATH}:${ROCM_PATH}/lib"
        # GPU_TARGETS comes from recipe.yaml: no GPU detection, so the build
        # also compiles on GPU-less CI hosts.
        EXTRA_CMAKE_ARGS+=(-DGGML_HIP=ON)
        EXTRA_CMAKE_ARGS+=(-DAMDGPU_TARGETS="${GPU_TARGETS}")
        EXTRA_CMAKE_ARGS+=(-DGPU_TARGETS="${GPU_TARGETS}")
        EXTRA_CMAKE_ARGS+=(-DCMAKE_HIP_COMPILER="${HIPCXX}")
        EXTRA_CMAKE_ARGS+=(-DCMAKE_HIP_COMPILER_LAUNCHER=ccache)
        ;;
    *)
        echo "Unknown backend: ${BACKEND}"
        exit 1
        ;;
esac

cmake -S . -B build -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="${PREFIX}" \
    -DCMAKE_INSTALL_LIBDIR=opt/llama \
    -DCMAKE_INSTALL_BINDIR=opt/llama \
    -DCMAKE_INSTALL_RPATH="${INSTALL_RPATH}" \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DGGML_BACKEND_DL=ON \
    -DGGML_NATIVE=OFF \
    -DGGML_CPU_ALL_VARIANTS=ON \
    -DGGML_RPC=ON \
    -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=ON \
    -DLLAMA_BUILD_SERVER=ON \
    "${EXTRA_CMAKE_ARGS[@]}"

cmake --build build --config Release --parallel "${CPU_COUNT:-2}"

echo "ccache statistics for this build (cache dir: ${CCACHE_DIR}):"
ccache --show-log-stats

cmake --install build --config Release

# Executables and shared libraries are co-located in ${PREFIX}/opt/llama so
# llama.cpp can dlopen its optional backend DLLs (e.g. libggml-cuda.so).
# Symlinks into ${PREFIX}/bin must be relative for prefix portability.
mkdir -p "${PREFIX}/bin"
pushd "${PREFIX}/bin" >/dev/null
for exe in "${PREFIX}/opt/llama/"llama-* "${PREFIX}/opt/llama/rpc-server"; do
    [ -f "$exe" ] || continue
    [ -x "$exe" ] || continue
    name="$(basename "$exe")"
    ln -svf "../opt/llama/${name}" "${name}"
done
popd >/dev/null
