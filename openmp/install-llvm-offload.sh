#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SITE="${SITE:?Set SITE to mercury, phoenix, or odyssey}"
source toolchains.lock
case "$SITE" in
    mercury|phoenix) TARGETS=cpu,cuda; TRIPLE=nvptx64-nvidia-cuda ;;
    odyssey) TARGETS=cpu,hip; TRIPLE=amdgcn-amd-amdhsa; source sycl/rocm-toolchains.lock ;;
    *) echo "Unsupported SITE=$SITE" >&2; exit 2 ;;
esac

export LLVM_REF
export LLVM_OPENMP_OFFLOAD=1
TOOLCHAIN_ROOT="${TOOLCHAIN_ROOT:-$ROOT/.toolchains}"
export LLVM_SOURCE_DIR="${LLVM_SOURCE_DIR:-$TOOLCHAIN_ROOT/sources/llvm-$LLVM_REF}"
export LLVM_WORKDIR="$TOOLCHAIN_ROOT/work/openmp-offload-$SITE-$LLVM_REF"
PREFIX="$TOOLCHAIN_ROOT/openmp-offload/$SITE/llvm-$LLVM_REF"

: "${CONDA_PREFIX:?Activate the site Torch environment}"
export LLVM_C_COMPILER="${LLVM_C_COMPILER:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc}"
export LLVM_CXX_COMPILER="${LLVM_CXX_COMPILER:-$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++}"

EXTRA="-DLLVM_ENABLE_PROJECTS=clang;lld -DLLVM_ENABLE_RUNTIMES=compiler-rt;openmp;offload -DOPENMP_ENABLE_LIBOMPTARGET=ON"
if [[ "$TRIPLE" == nvptx64-nvidia-cuda ]]; then
    source openmp/offload-env.sh
    openmp_cuda_environment
    cuda_include_flags "$CUDA_PATH"
    EXTRA+=" -DCUDAToolkit_ROOT=$CUDA_PATH -DCUDA_TOOLKIT_ROOT_DIR=$CUDA_PATH"
    EXTRA+=" -DCUDA_NVCC_EXECUTABLE=$CUDA_PATH/bin/nvcc -DCUDA_TOOLKIT_INCLUDE=$CUDA_HEADER_DIR"
fi
if (( ${LLVM_VERSION%%.*} >= 22 )); then
    EXTRA+=" -DLLVM_RUNTIME_TARGETS=default;$TRIPLE -DRUNTIMES_${TRIPLE}_LLVM_ENABLE_RUNTIMES=openmp"
fi
export LLVM_CMAKE_ARGS="$EXTRA ${LLVM_CMAKE_ARGS:-}"
bash sycl/install-llvm.sh "$PREFIX" "$TARGETS" "$LLVM_VERSION"
printf '\nOMP_OFFLOAD_CXX=%s/bin/clang++\n' "$PREFIX"
