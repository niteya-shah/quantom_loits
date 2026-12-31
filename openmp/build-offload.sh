#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SITE="${SITE:?Set SITE to mercury, phoenix, odyssey, or aurora}"
cd "$ROOT/.."

case "$SITE" in
    mercury|phoenix)
        ARCH=sm_90
        TARGET=nvptx64-nvidia-cuda
        CXX="${OMP_OFFLOAD_CXX:-clang++}"
        ;;
    odyssey)
        ARCH=gfx942
        TARGET=amdgcn-amd-amdhsa
        CXX="${OMP_OFFLOAD_CXX:-amdclang++}"
        ;;
    aurora)
        TARGET=spir64_gen
        CXX="${OMP_OFFLOAD_CXX:-icpx}"
        ;;
    *) echo "Unsupported SITE=$SITE" >&2; exit 2 ;;
esac

CXX="$(command -v "$CXX")"
PREFIX="$(dirname "$(dirname "$(readlink -f "$CXX")")")"
BUILD="$ROOT/build/offload-$SITE"
mkdir -p "$BUILD"
read -r -a FLAGS <<< "${OMP_OFFLOAD_FLAGS:-}"
HOST_FLAGS=()
RUNTIME_FLAGS=()
TORCH_DEVICE=cuda
GCC="${CONDA_PREFIX:-}/bin/x86_64-conda-linux-gnu-g++"
if [[ -x "$GCC" ]]; then
    HOST_FLAGS+=("--gcc-install-dir=$(dirname "$("$GCC" -print-file-name=crtbegin.o)")"
        "--sysroot=$("$GCC" -print-sysroot)" -L"$CONDA_PREFIX/lib"
        -Wl,-rpath,"$CONDA_PREFIX/lib" -Wl,-rpath-link,"$CONDA_PREFIX/lib")
fi
if [[ "$SITE" == aurora ]]; then
    source "$ROOT/offload-env.sh"
    openmp_offload_environment "$SITE"
    TORCH_DEVICE=xpu
    TARGET_FLAGS=(-fiopenmp -fopenmp-targets=spir64_gen -Xs "-device pvc")
else
    TARGET_FLAGS=(-fopenmp -fopenmp-offload-mandatory -fopenmp-targets="$TARGET" --offload-arch="$ARCH")
fi

if [[ "$TARGET" == nvptx64-nvidia-cuda ]]; then
    source "$ROOT/offload-env.sh"
    openmp_cuda_environment
    openmp_cuda_single_device
    cuda_include_flags "$CUDA_PATH"
    openmp_cuda_runtime "$PREFIX"
    HOST_FLAGS+=("--cuda-path=$CUDA_PATH" "${CUDA_INCLUDE_FLAGS[@]}"
        -isystem "$CONDA_PREFIX/include" -fuse-ld=lld
        -L"$CUDA_LIBRARY_DIR" -Wl,-rpath,"$CUDA_LIBRARY_DIR" -Wl,-rpath-link,"$CUDA_LIBRARY_DIR")
    RUNTIME_FLAGS+=(-L"$OPENMP_OMP_DIR" -L"$OPENMP_TARGET_DIR" -L"$PREFIX/lib"
        -Wl,-rpath,"$OPENMP_OMP_DIR" -Wl,-rpath,"$OPENMP_TARGET_DIR"
        -Wl,-rpath-link,"$OPENMP_OMP_DIR" -Wl,-rpath-link,"$OPENMP_TARGET_DIR"
        -Wl,-rpath-link,"$PREFIX/lib")
fi

"$CXX" --version | tee "$BUILD/compiler.txt"
"$CXX" -std=c++17 -O3 -DNDEBUG -fPIC -shared -fno-math-errno \
    "${TARGET_FLAGS[@]}" \
    -DQUANTOM_OPENMP_OFFLOAD "${RUNTIME_FLAGS[@]}" "${HOST_FLAGS[@]}" "${FLAGS[@]}" \
    -Wl,-rpath,"$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib64" \
    -Wl,-rpath,"$PREFIX/lib/x86_64-unknown-linux-gnu" \
    "$ROOT/loits_core.cpp" -o "$BUILD/libquantom_loits_openmp.so"
if [[ "$TARGET" == nvptx64-nvidia-cuda ]]; then
    openmp_cuda_verify_runtime "$BUILD/libquantom_loits_openmp.so"
    printf '%s\n' "$PREFIX" > "$BUILD/llvm-prefix.txt"
else
    ldd "$BUILD/libquantom_loits_openmp.so"
fi
QUANTOM_SITE="$SITE" OMP_TARGET_OFFLOAD=MANDATORY python -c 'import sys; from openmp.backend import prepare_extension; prepare_extension(sys.argv[1], verbose=True); print("OpenMP/PyTorch GPU interop: PASS")' "$TORCH_DEVICE"
