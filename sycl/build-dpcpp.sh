#!/usr/bin/env bash
set -e


HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BUILD_ROOT="$HERE/build"

usage() {
  echo "usage: $0 <variant> <cpu|xpu|cuda|hip> [architecture]" >&2
  echo "examples:" >&2
  echo "  $0 dpcpp-xpu xpu" >&2
  echo "  $0 dpcpp-mercury-h200 cuda sm_90" >&2
  echo "  $0 dpcpp-odyssey-mi300a hip gfx942" >&2
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage
  exit 2
fi

VARIANT="$1"
MODE="$2"
ARCH="${3:-}"

# A source-built DPC++ toolchain is used directly from its build directory,
# matching Intel's current source-build documentation. Explicit per-mode
# compiler overrides still take precedence.
DPCPP_PREFIX="${DPCPP_PREFIX:-}"

resolve_cxx() {
  local specific="$1"
  local fallback="$2"
  if [[ -n "$specific" ]]; then
    printf '%s\n' "$specific"
  elif [[ -n "${DPCPP_CXX:-}" ]]; then
    printf '%s\n' "$DPCPP_CXX"
  elif [[ -n "$DPCPP_PREFIX" ]]; then
    printf '%s\n' "$DPCPP_PREFIX/bin/clang++"
  else
    printf '%s\n' "$fallback"
  fi
}

if [[ ! "$VARIANT" =~ ^[A-Za-z0-9][A-Za-z0-9_.+-]*$ ]]; then
  echo "invalid SYCL variant name: $VARIANT" >&2
  exit 2
fi

case "$MODE" in
  cpu)
    [[ -z "$ARCH" ]] || { echo "cpu target does not take an architecture" >&2; exit 2; }
    CXX="$(resolve_cxx "${DPCPP_CPU_CXX:-}" icpx)"
    TARGET_FLAGS=(-fsycl -fsycl-targets=native_cpu)
    TORCH_DEVICE="cpu"
    ;;
  xpu)
    [[ -z "$ARCH" ]] || { echo "xpu target does not take an architecture" >&2; exit 2; }
    CXX="$(resolve_cxx "${DPCPP_XPU_CXX:-}" icpx)"
    TARGET_FLAGS=(-fsycl -fsycl-targets=spir64)
    TORCH_DEVICE="xpu"
    ;;
  cuda)
    [[ -n "$ARCH" ]] || { echo "CUDA architecture is required, e.g. sm_90" >&2; usage; exit 2; }
    CXX="$(resolve_cxx "${DPCPP_CUDA_CXX:-}" clang++)"
    TARGET="nvptx64-nvidia-cuda"
    TARGET_FLAGS=(-fsycl -fsycl-targets="$TARGET" -Xsycl-target-backend "--cuda-gpu-arch=$ARCH")
    source "$HERE/cuda-includes.sh"
    cuda_isolate_environment
    cuda_include_flags "$CUDA_PATH"
    TARGET_FLAGS+=("--cuda-path=$CUDA_PATH" --cuda-feature=+ptx88 "${CUDA_INCLUDE_FLAGS[@]}")
    TORCH_DEVICE="cuda"
    ;;
  hip)
    [[ -n "$ARCH" ]] || { echo "HIP architecture is required, e.g. gfx942" >&2; usage; exit 2; }
    CXX="$(resolve_cxx "${DPCPP_HIP_CXX:-}" clang++)"
    TARGET="amdgcn-amd-amdhsa"
    TARGET_FLAGS=(-fsycl -fsycl-targets="$TARGET" -Xsycl-target-backend "--offload-arch=$ARCH" -DQUANTOM_DPCPP_HIP=1 -D__HIP_PLATFORM_AMD__=1)
    TORCH_DEVICE="cuda"
    ;;
  *)
    usage
    exit 2
    ;;
esac

# Final launch geometry. DPC++ Native CPU uses the best measured CPU
# configuration; all GPU targets use the fixed GPU configuration selected
# during tuning.
if [[ "$MODE" == "cpu" ]]; then
  VJP_TEAM_SIZE=8
  VJP_ITEMS_PER_LANE=4
  COMPACT_TEAM_SIZE=8
  COMPACT_ITEMS_PER_LANE=4
else
  VJP_TEAM_SIZE=64
  VJP_ITEMS_PER_LANE=2
  COMPACT_TEAM_SIZE=64
  COMPACT_ITEMS_PER_LANE=2
fi

BUILD="$BUILD_ROOT/$VARIANT"
mkdir -p "$BUILD"
if ! command -v "$CXX" >/dev/null 2>&1; then
  echo "SYCL compiler not found: $CXX" >&2
  exit 127
fi

LIBSPIRV_FLAGS=()
HIP_LINK_FLAGS=()
if [[ "$MODE" == "hip" ]]; then
  if [[ -n "${DPCPP_LIBSPIRV_PATH:-}" ]]; then
    LIBSPIRV="$DPCPP_LIBSPIRV_PATH"
  else
    RESOURCE_DIR="$("$CXX" -print-resource-dir)"
    LIBSPIRV="$RESOURCE_DIR/lib/amdgcn-amd-amdhsa-llvm/libspirv.l64.signed_char.bc"
  fi

  if [[ ! -f "$LIBSPIRV" ]]; then
    echo "DPC++ HIP libspirv not found: $LIBSPIRV" >&2
    echo "compiler: $CXX" >&2
    echo "resource dir: ${RESOURCE_DIR:-<DPCPP_LIBSPIRV_PATH override>}" >&2
    echo "set DPCPP_LIBSPIRV_PATH to the full libspirv.l64.signed_char.bc path if needed" >&2
    exit 2
  fi

  echo "DPC++ HIP libspirv: $LIBSPIRV"
  LIBSPIRV_FLAGS+=("-fsycl-libspirv-path=$LIBSPIRV")

  ROCM_ROOT="${ROCM_PATH:-/opt/rocm}"
  HIP_RUNTIME="$ROCM_ROOT/lib/libamdhip64.so"
  if [[ ! -f "$HIP_RUNTIME" ]]; then
    HIP_RUNTIME="$ROCM_ROOT/lib64/libamdhip64.so"
  fi
  if [[ ! -f "$HIP_RUNTIME" ]]; then
    echo "ROCm HIP runtime not found under: $ROCM_ROOT" >&2
    exit 2
  fi
  TARGET_FLAGS+=("--rocm-path=$ROCM_ROOT" "-I$ROCM_ROOT/include")
  HIP_LINK_FLAGS+=("$HIP_RUNTIME")
fi

rm -f \
  "$BUILD/libquantom_loits_sycl.so" \
  "$BUILD/variant.py" \
  "$BUILD/toolchain.txt" \
  "$BUILD/torch_device.txt" \
  "$BUILD/target.txt" \
  "$BUILD/architecture.txt"
read -r -a EXTRA <<< "${SYCL_EXTRA_FLAGS:-}"
DIAGNOSTIC_FLAGS=()
if [[ "$VARIANT" == *-usm-diag ]]; then
  DIAGNOSTIC_FLAGS=(-DQUANTOM_SYCL_USM_DIAGNOSTICS=1)
  echo "USM diagnostics enabled: $VARIANT"
fi
HOST_FLAGS=()
if [[ -n "${ACPP_GCC_INSTALL_DIR:-}" ]]; then
  HOST_FLAGS+=("--gcc-install-dir=$ACPP_GCC_INSTALL_DIR")
fi
if [[ -n "${ACPP_GCC_SYSROOT:-}" ]]; then
  HOST_FLAGS+=("--sysroot=$ACPP_GCC_SYSROOT")
fi
RPATH_FLAGS=()
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  RPATH_FLAGS+=("-L$CONDA_PREFIX/lib" "-Wl,-rpath,$CONDA_PREFIX/lib" "-Wl,-rpath-link,$CONDA_PREFIX/lib")
  if [[ "$MODE" == "cuda" && -d "$CONDA_PREFIX/targets/x86_64-linux/lib" ]]; then
    RPATH_FLAGS+=("-L$CONDA_PREFIX/targets/x86_64-linux/lib" "-Wl,-rpath,$CONDA_PREFIX/targets/x86_64-linux/lib" "-Wl,-rpath-link,$CONDA_PREFIX/targets/x86_64-linux/lib")
  fi
fi
if [[ -n "$DPCPP_PREFIX" ]]; then
  RPATH_FLAGS+=("-Wl,-rpath,$DPCPP_PREFIX/lib" "-Wl,-rpath-link,$DPCPP_PREFIX/lib")
fi

"$CXX" \
  -O3 -std=c++17 -DNDEBUG -DQUANTOM_SYCL_NATIVE=1 \
  -DQUANTOM_SYCL_VJP_TEAM_SIZE="$VJP_TEAM_SIZE" \
  -DQUANTOM_SYCL_VJP_ITEMS_PER_LANE="$VJP_ITEMS_PER_LANE" \
  -DQUANTOM_SYCL_COMPACT_TEAM_SIZE="$COMPACT_TEAM_SIZE" \
  -DQUANTOM_SYCL_COMPACT_ITEMS_PER_LANE="$COMPACT_ITEMS_PER_LANE" \
  -fPIC -shared \
  "${HOST_FLAGS[@]}" \
  "${TARGET_FLAGS[@]}" \
  "${LIBSPIRV_FLAGS[@]}" \
  -I"$ROOT" \
  "${EXTRA[@]}" \
  "${DIAGNOSTIC_FLAGS[@]}" \
  "${RPATH_FLAGS[@]}" \
  "$HERE/loits_core.cpp" "$HERE/runtime.cpp" \
  "${HIP_LINK_FLAGS[@]}" \
  -Wl,-soname,libquantom_loits_sycl.so \
  -o "$BUILD/libquantom_loits_sycl.so"

if [[ "$VARIANT" == *-usm-diag ]] && ! grep -aFq 'QUANTOM_USM,' "$BUILD/libquantom_loits_sycl.so"; then
  echo "USM instrumentation missing in $BUILD/libquantom_loits_sycl.so" >&2
  exit 1
fi

rm -f "$BUILD"/quantom_loits_sycl_binding*.so "$BUILD"/bindings.o "$BUILD"/build.ninja "$BUILD"/lock
(cd "$ROOT" && QUANTOM_SYCL_VARIANT="$VARIANT" python -m sycl.build)

QUANTOM_SYCL_COMPILER_VERSION="$("$CXX" --version 2>&1)" python - "$BUILD/variant.py" "dpcpp" "$MODE" "$TORCH_DEVICE" "$ARCH" \
  "$VJP_TEAM_SIZE" "$VJP_ITEMS_PER_LANE" "$COMPACT_TEAM_SIZE" "$COMPACT_ITEMS_PER_LANE" <<'PY'
from pathlib import Path
import os
import sys

(
    path,
    toolchain,
    target,
    torch_device,
    architecture,
    vjp_team_size,
    vjp_items_per_lane,
    compact_team_size,
    compact_items_per_lane,
) = sys.argv[1:]
metadata = {
    "rng_dtype": "float64",
    "toolchain_commit": os.environ.get("QUANTOM_TOOLCHAIN_REV", ""),
    "llvm_commit": os.environ.get("QUANTOM_LLVM_REV", ""),
    "compiler_version": os.environ.get("QUANTOM_SYCL_COMPILER_VERSION", ""),
    "toolchain": toolchain,
    "target": target,
    "torch_device": torch_device,
    "architecture": architecture or None,
    "vjp_team_size": int(vjp_team_size),
    "vjp_items_per_lane": int(vjp_items_per_lane),
    "compact_team_size": int(compact_team_size),
    "compact_items_per_lane": int(compact_items_per_lane),
}
Path(path).write_text("METADATA = " + repr(metadata) + "\n")
PY

echo "built SYCL variant '$VARIANT' in $BUILD"
echo "launch geometry: VJP=${VJP_TEAM_SIZE}x${VJP_ITEMS_PER_LANE} compact=${COMPACT_TEAM_SIZE}x${COMPACT_ITEMS_PER_LANE}"
echo "use it with: export QUANTOM_SYCL_VARIANT='$VARIANT'"
