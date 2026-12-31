#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SITE="${SITE:?Set SITE to mercury, phoenix, or odyssey}"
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
    *) echo "Unsupported SITE=$SITE" >&2; exit 2 ;;
esac

CXX="$(command -v "$CXX")"
PREFIX="$(dirname "$(dirname "$(readlink -f "$CXX")")")"
BUILD="$ROOT/build/offload-$SITE"
mkdir -p "$BUILD"
read -r -a FLAGS <<< "${OMP_OFFLOAD_FLAGS:-}"
HOST_FLAGS=()
GCC="${CONDA_PREFIX:-}/bin/x86_64-conda-linux-gnu-g++"
if [[ -x "$GCC" ]]; then
    HOST_FLAGS+=("--gcc-install-dir=$(dirname "$("$GCC" -print-file-name=crtbegin.o)")"
        "--sysroot=$("$GCC" -print-sysroot)" -L"$CONDA_PREFIX/lib"
        -Wl,-rpath,"$CONDA_PREFIX/lib" -Wl,-rpath-link,"$CONDA_PREFIX/lib")
fi
if [[ "$TARGET" == nvptx64-nvidia-cuda ]]; then
    HOST_FLAGS+=("--cuda-path=${CUDA_HOME:-${CONDA_PREFIX:?Activate the site Torch environment}}")
fi

"$CXX" --version | tee "$BUILD/compiler.txt"
"$CXX" -std=c++17 -O3 -DNDEBUG -fPIC -shared -fno-math-errno \
    -fopenmp -fopenmp-offload-mandatory -fopenmp-targets="$TARGET" --offload-arch="$ARCH" \
    -DQUANTOM_OPENMP_OFFLOAD "${HOST_FLAGS[@]}" "${FLAGS[@]}" \
    -Wl,-rpath,"$PREFIX/lib" -Wl,-rpath,"$PREFIX/lib64" \
    -Wl,-rpath,"$PREFIX/lib/x86_64-unknown-linux-gnu" \
    "$ROOT/loits_core.cpp" -o "$BUILD/libquantom_loits_openmp.so"
ldd "$BUILD/libquantom_loits_openmp.so"
QUANTOM_SITE="$SITE" OMP_TARGET_OFFLOAD=MANDATORY python -c 'from openmp.backend import prepare_extension; prepare_extension("cuda", verbose=True); print("OpenMP/PyTorch GPU interop: PASS")'
