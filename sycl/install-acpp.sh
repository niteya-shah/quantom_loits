#!/usr/bin/env bash
set -e

usage() {
  cat >&2 <<'USAGE'
usage: install-acpp.sh <install-prefix> <llvm-prefix> <cpu|cuda|hip> [git-ref]

Build and install AdaptiveCpp against an explicit LLVM installation.
QuantOm uses an explicit LLVM installation rather than a system LLVM.

Examples:
  ./sycl/install-acpp.sh /shared/toolchains/adaptivecpp /shared/toolchains/llvm-20.1.8 cpu <commit>

Environment overrides:
  ACPP_REF          git ref if the third positional argument is omitted
  ACPP_WORKDIR      build root; preserved across restarts
  ACPP_SOURCE_DIR   AdaptiveCpp checkout prepared by setup-cluster-sycl.sh (required)
  ACPP_JOBS         parallel build jobs (default: all available cores)
  ACPP_BUILD_TYPE   CMake build type (default: Release)
  ACPP_CMAKE_ARGS   additional whitespace-separated CMake arguments
  ACPP_GCC_INSTALL_DIR
                    GCC installation selected for Clang's host C/C++ runtime.
                    The cluster helper derives this from g++ on PATH.
  CUDA_PATH         CUDA toolkit root (cuda only)
  ROCM_PATH         ROCm toolkit root (hip only)
  ACPP_EXPERIMENTAL_LLVM set to 1 to allow unsupported LLVM releases
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ $# -lt 3 || $# -gt 4 ]]; then
  usage
  exit 2
fi

PREFIX="$1"
LLVM_PREFIX="$2"
TARGET="$3"
REF="${4:-${ACPP_REF:-}}"
JOBS="${ACPP_JOBS:-$(nproc)}"
BUILD_TYPE="${ACPP_BUILD_TYPE:-Release}"
WORK_ROOT="${ACPP_WORKDIR:-${TMPDIR:-/tmp}/quantom-adaptivecpp-${USER:-user}}"
SOURCE="${ACPP_SOURCE_DIR:-}"
BUILD="$WORK_ROOT/build"

[[ -n "$PREFIX" ]] || { echo "install prefix must not be empty" >&2; exit 2; }
[[ -n "$LLVM_PREFIX" ]] || { echo "LLVM prefix must not be empty" >&2; exit 2; }
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "ACPP_JOBS must be a positive integer" >&2; exit 2; }
case "$TARGET" in
  cpu) ;;
  cuda)
    source "$(dirname "${BASH_SOURCE[0]}")/cuda-includes.sh"
    cuda_isolate_environment
    cuda_include_flags "$CUDA_PATH"
    ;;
  hip) [[ -d "${ROCM_PATH:-}" ]] || { echo "ROCM_PATH must point to the ROCm toolkit" >&2; exit 2; } ;;
  *) echo "Invalid AdaptiveCpp target: $TARGET" >&2; exit 2 ;;
esac
CUDA_ENABLED=OFF
HIP_ENABLED=OFF
if [[ "$TARGET" == "cuda" ]]; then CUDA_ENABLED=ON; fi
if [[ "$TARGET" == "hip" ]]; then HIP_ENABLED=ON; fi

LLVM_CLANG="$LLVM_PREFIX/bin/clang"
LLVM_CLANGXX="$LLVM_PREFIX/bin/clang++"
LLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm"
CLANG_DIR="$LLVM_PREFIX/lib/cmake/clang"

for required in \
  "$LLVM_CLANG" \
  "$LLVM_CLANGXX" \
  "$LLVM_DIR/LLVMConfig.cmake" \
  "$CLANG_DIR/ClangConfig.cmake"; do
  [[ -e "$required" ]] || {
    echo "custom LLVM installation is incomplete: missing $required" >&2
    echo "build it first with ./sycl/install-llvm.sh" >&2
    exit 2
  }
done

if ! compgen -G "$LLVM_PREFIX/lib/libLLVM.so*" >/dev/null; then
  echo "custom LLVM installation is incomplete: no libLLVM.so under $LLVM_PREFIX/lib" >&2
  exit 2
fi

if ! grep -Fxq 'build_profile=conda-minimal-v2' "$LLVM_PREFIX/quantom-llvm-info.txt"; then
  echo "LLVM does not have the required standalone Conda build profile. Run setup-cluster-sycl.sh install acpp." >&2
  exit 2
fi

LLVM_CONFIG="$LLVM_PREFIX/bin/llvm-config"
if [[ -x "$LLVM_CONFIG" ]]; then
  LLVM_VERSION_ACTUAL="$($LLVM_CONFIG --version)"
  LLVM_MAJOR="${LLVM_VERSION_ACTUAL%%.*}"
  if [[ "$LLVM_MAJOR" =~ ^[0-9]+$ ]] && (( LLVM_MAJOR < 15 )); then
    echo "LLVM $LLVM_VERSION_ACTUAL is too old for this AdaptiveCpp configuration." >&2
    exit 2
  fi
  if [[ "$LLVM_MAJOR" =~ ^[0-9]+$ ]] && (( LLVM_MAJOR > 22 )) && [[ "${ACPP_EXPERIMENTAL_LLVM:-0}" != "1" ]]; then
    echo "LLVM $LLVM_VERSION_ACTUAL is outside the supported LLVM range." >&2
    exit 2
  fi
fi

for tool in cmake python3; do
  command -v "$tool" >/dev/null 2>&1 || { echo "required tool not found: $tool" >&2; exit 127; }
done

[[ -n "$SOURCE" ]] || {
  echo "ACPP_SOURCE_DIR is required for the build step." >&2
  echo "Run the site fetch step first." >&2
  exit 2
}
[[ -f "$SOURCE/CMakeLists.txt" ]] || {
  echo "ACPP_SOURCE_DIR is not an AdaptiveCpp source tree: $SOURCE" >&2
  echo "Run ./sycl/setup-cluster-sycl.sh before building." >&2
  exit 2
}

COMMIT="$(git -C "$SOURCE" rev-parse HEAD)" || exit 2
[[ "$REF" =~ ^[[:xdigit:]]{40}$ && "$COMMIT" == "$REF" ]] || { echo "Expected pinned source $REF, found $COMMIT" >&2; exit 2; }
DESCRIBE="$(git -C "$SOURCE" describe --always --tags 2>/dev/null || true)"

mkdir -p "$PREFIX" "$BUILD"
if [[ -f "$BUILD/CMakeCache.txt" ]]; then
  echo "Resuming existing AdaptiveCpp build directory: $BUILD"
else
  echo "Creating AdaptiveCpp build directory: $BUILD"
fi

# AdaptiveCpp is built
# by, and linked against, the same controlled LLVM installation.
LIBOMP="$(find "$LLVM_PREFIX/lib" -name libomp.so -print -quit)"
[[ -f "$LIBOMP" ]] || { echo "LLVM libomp.so not found under $LLVM_PREFIX/lib" >&2; exit 2; }
LLVM_OMP_DIR="$(dirname "$LIBOMP")"

export PATH="$LLVM_PREFIX/bin:$PATH"
export LD_LIBRARY_PATH="$LLVM_OMP_DIR:$LLVM_PREFIX/lib:$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [[ -n "${ACPP_GCC_INSTALL_DIR:-}" && ! -d "$ACPP_GCC_INSTALL_DIR" ]]; then
  echo "ACPP_GCC_INSTALL_DIR does not exist: $ACPP_GCC_INSTALL_DIR" >&2
  exit 2
fi

read -r -a EXTRA_CMAKE <<< "${ACPP_CMAKE_ARGS:-}"

CMAKE_CMD=(
  cmake
  -S "$SOURCE"
  -B "$BUILD"
  "-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
  "-DCMAKE_INSTALL_PREFIX=$PREFIX"
  "-DCMAKE_C_COMPILER=$LLVM_CLANG"
  "-DCMAKE_CXX_COMPILER=$LLVM_CLANGXX"
  "-DLLVM_DIR=$LLVM_DIR"
  "-DCLANG_EXECUTABLE_PATH=$LLVM_CLANGXX"
  -DACPP_COMPILER_FEATURE_PROFILE=full
)

# Use the Conda GCC sysroot and development libraries with the custom Clang.
: "${CONDA_PREFIX:?Activate the site Torch environment}"
: "${ACPP_GCC_INSTALL_DIR:?Set the Conda GCC installation directory}"
GCC_DRIVER_FLAG="--gcc-install-dir=$ACPP_GCC_INSTALL_DIR"
if [[ -n "${ACPP_GCC_SYSROOT:-}" ]]; then
  GCC_DRIVER_FLAG+=" --sysroot=$ACPP_GCC_SYSROOT"
fi
COMPILE_FLAGS="$GCC_DRIVER_FLAG -isystem \"$CONDA_PREFIX/include\""
LINK_FLAGS="$GCC_DRIVER_FLAG -L\"$LLVM_OMP_DIR\" -Wl,-rpath,\"$LLVM_OMP_DIR\" -Wl,-rpath-link,\"$LLVM_OMP_DIR\" -L\"$LLVM_PREFIX/lib\" -Wl,-rpath,\"$LLVM_PREFIX/lib\" -Wl,-rpath-link,\"$LLVM_PREFIX/lib\" -L\"$CONDA_PREFIX/lib\" -Wl,-rpath,\"$CONDA_PREFIX/lib\" -Wl,-rpath-link,\"$CONDA_PREFIX/lib\""
CMAKE_CMD+=(
  "-DCMAKE_C_FLAGS=$COMPILE_FLAGS"
  "-DCMAKE_CXX_FLAGS=$COMPILE_FLAGS"
  "-DCMAKE_EXE_LINKER_FLAGS=$LINK_FLAGS"
  "-DCMAKE_SHARED_LINKER_FLAGS=$LINK_FLAGS"
  "-DCMAKE_MODULE_LINKER_FLAGS=$LINK_FLAGS"
  "-DOpenMP_omp_LIBRARY:FILEPATH=$LIBOMP"
  "-DOpenMP_libomp_LIBRARY:FILEPATH=$LIBOMP"
)

if [[ "${ACPP_EXPERIMENTAL_LLVM:-0}" == "1" ]]; then
  CMAKE_CMD+=(-DACPP_EXPERIMENTAL_LLVM=ON)
fi

driver_args=("--gcc-install-dir=$ACPP_GCC_INSTALL_DIR")
if [[ -n "${ACPP_GCC_SYSROOT:-}" ]]; then
  driver_args+=("--sysroot=$ACPP_GCC_SYSROOT")
fi
printf '#include <numa.h>\n#include <llvm-c/Core.h>\nint main() { (void)numa_available(); LLVMContextDispose(LLVMContextCreate()); }\n' | \
  "$LLVM_CLANGXX" "${driver_args[@]}" -isystem "$CONDA_PREFIX/include" -isystem "$LLVM_PREFIX/include" \
  -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib" -Wl,-rpath-link,"$CONDA_PREFIX/lib" \
  -L"$LLVM_PREFIX/lib" -Wl,-rpath,"$LLVM_PREFIX/lib" -Wl,-rpath-link,"$LLVM_PREFIX/lib" \
  -x c++ - -lnuma -lLLVM -o "$BUILD/quantom-llvm-check"
"$BUILD/quantom-llvm-check"
rm -f "$BUILD/quantom-llvm-check"

CMAKE_CMD+=("${EXTRA_CMAKE[@]}")
CMAKE_CMD+=(
  "-DWITH_CUDA_BACKEND=$CUDA_ENABLED"
  "-DWITH_ROCM_BACKEND=$HIP_ENABLED"
  -DWITH_OPENCL_BACKEND=OFF
  -DWITH_LEVEL_ZERO_BACKEND=OFF
  -DWITH_VULKAN_BACKEND=OFF
)
if [[ "$TARGET" == "cuda" ]]; then
  printf '#include <cuda_runtime.h>\n__global__ void probe() {}\n' | \
    "$LLVM_CLANGXX" "${driver_args[@]}" "--cuda-path=$CUDA_PATH" --cuda-gpu-arch=sm_90 \
    "${CUDA_INCLUDE_FLAGS[@]}" -x cuda -c - -o "$BUILD/quantom-cuda-check.o"
  rm -f "$BUILD/quantom-cuda-check.o"
  CMAKE_CMD+=(
    "-DCUDA_TOOLKIT_ROOT_DIR=$CUDA_PATH"
    "-DCUDA_NVCC_EXECUTABLE=$CUDA_PATH/bin/nvcc"
    "-DCUDA_TOOLKIT_INCLUDE=$CUDA_HEADER_DIR"
    "-DCUDA_CUDART_LIBRARY=$CUDA_LIBRARY_DIR/libcudart.so"
  )
fi
if [[ "$TARGET" == "hip" ]]; then
  bash "$(dirname "${BASH_SOURCE[0]}")/../scripts/check-rocm.sh" "$LLVM_CLANGXX"
  CMAKE_CMD+=("-DROCM_PATH=$ROCM_PATH")
fi

printf 'Configuring AdaptiveCpp:'
printf ' %q' "${CMAKE_CMD[@]}"
printf '\n'
"${CMAKE_CMD[@]}"

for setting in "CMAKE_CXX_FLAGS=$COMPILE_FLAGS" "CMAKE_EXE_LINKER_FLAGS=$LINK_FLAGS" "CMAKE_SHARED_LINKER_FLAGS=$LINK_FLAGS"; do
  if ! grep -Fxq "${setting%%=*}:STRING=${setting#*=}" "$BUILD/CMakeCache.txt"; then
    echo "CMake did not retain the Conda compiler/linker flags: $setting" >&2
    exit 2
  fi
done

for setting in "WITH_CUDA_BACKEND=$CUDA_ENABLED" "WITH_ROCM_BACKEND=$HIP_ENABLED"; do
  name="${setting%%=*}"
  enabled="${setting#*=}"
  value="$(sed -n "s/^${name}:[^=]*=//p" "$BUILD/CMakeCache.txt" | tail -n 1)"
  if [[ "$value" == ON || "$value" == TRUE || "$value" == 1 ]]; then
    value=ON
  fi
  if [[ "$value" == OFF || "$value" == FALSE || "$value" == 0 ]]; then
    value=OFF
  fi
  [[ "$value" == "$enabled" ]] || { echo "Unexpected AdaptiveCpp option: $name=$value, expected $enabled" >&2; exit 2; }
done

cmake --build "$BUILD" --target install --parallel "$JOBS"

OMP_BACKEND="$(find "$PREFIX/lib" -name librt-backend-omp.so -print -quit)"
[[ -f "$OMP_BACKEND" ]] || { echo "AdaptiveCpp OpenMP backend not found." >&2; exit 2; }
OMP_DEPENDENCIES="$(env -u LD_LIBRARY_PATH -u LD_PRELOAD ldd "$OMP_BACKEND")"
if grep -q 'not found' <<< "$OMP_DEPENDENCIES"; then
  echo "Unresolved AdaptiveCpp OpenMP backend dependencies:" >&2
  echo "$OMP_DEPENDENCIES" >&2
  exit 2
fi
LOADED_LIBOMP="$(awk '$1 ~ /^libomp[.]so([.]|$)/ && $2 == "=>" {print $3; exit}' <<< "$OMP_DEPENDENCIES")"
if [[ -z "$LOADED_LIBOMP" || ! "$LOADED_LIBOMP" -ef "$LIBOMP" ]]; then
  echo "AdaptiveCpp OpenMP backend does not resolve the pinned LLVM libomp: $LOADED_LIBOMP" >&2
  exit 2
fi

# Fix narrowing in the installed host rootn builtin for Clang 20.
HOST_BUILTINS="$PREFIX/include/AdaptiveCpp/hipSYCL/sycl/libkernel/host/builtins.hpp"
if [[ -f "$HOST_BUILTINS" ]] && grep -Fq 'std::pow(x, T{1}/T{y})' "$HOST_BUILTINS"; then
  sed -i 's/std::pow(x, T{1}\/T{y})/std::pow(x, T{1}\/static_cast<T>(y))/g' "$HOST_BUILTINS"
fi

ACPP="$PREFIX/bin/acpp"
if [[ ! -x "$ACPP" ]]; then
  echo "AdaptiveCpp install completed but compiler driver was not found: $ACPP" >&2
  exit 1
fi

cat > "$PREFIX/quantom-acpp-info.txt" <<INFO
llvm_profile=conda-minimal-v2
runtime_profile=conda-libomp-rpath-v1
llvm_prefix=$LLVM_PREFIX
libomp=$LIBOMP
adaptivecpp_ref=$REF
adaptivecpp_commit=$COMMIT
cuda_path=${CUDA_PATH:-}
rocm_path=${ROCM_PATH:-}
target=$TARGET
gcc_install_dir=${ACPP_GCC_INSTALL_DIR:-}
INFO

echo
echo "AdaptiveCpp installed successfully"
echo "  prefix:   $PREFIX"
echo "  compiler: $ACPP"
echo "  LLVM:     $LLVM_PREFIX"
"$ACPP" --acpp-version || true

echo
echo "Use this installation for QuantOm with:"
echo "  export ACPP_PREFIX='$PREFIX'"
echo "or:"
echo "  export ACPP_CXX='$ACPP'"
