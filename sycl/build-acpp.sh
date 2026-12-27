#!/usr/bin/env bash
set -e


HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
BUILD_ROOT="$HERE/build"

usage() {
  echo "usage: $0 <variant> <cpu|cuda|hip> [architecture]" >&2
  echo "examples:" >&2
  echo "  $0 acpp-mercury-h200 cuda sm_90" >&2
  echo "  $0 acpp-odyssey-mi300a hip gfx942" >&2
  echo "  $0 acpp-cpu cpu" >&2
}

if [[ $# -lt 2 || $# -gt 3 ]]; then
  usage
  exit 2
fi

VARIANT="$1"
MODE="$2"
ARCH="${3:-}"
if [[ -n "${ACPP_CXX:-}" ]]; then
  CXX="$ACPP_CXX"
elif [[ -n "${ACPP_PREFIX:-}" ]]; then
  CXX="$ACPP_PREFIX/bin/acpp"
elif [[ -n "${ADAPTIVECPP:-}" ]]; then
  CXX="$ADAPTIVECPP"
else
  CXX="acpp"
fi

if [[ ! "$VARIANT" =~ ^[A-Za-z0-9][A-Za-z0-9_.+-]*$ ]]; then
  echo "invalid SYCL variant name: $VARIANT" >&2
  exit 2
fi

BACKEND_FLAGS=()

case "$MODE" in
  cpu)
    [[ -z "$ARCH" ]] || { echo "cpu target does not take an architecture" >&2; exit 2; }
    TARGETS="omp.accelerated"
    TORCH_DEVICE="cpu"
    ;;
  cuda)
    [[ -n "$ARCH" ]] || { echo "CUDA architecture is required, e.g. sm_90" >&2; usage; exit 2; }
    TARGETS="cuda:$ARCH"
    source "$HERE/cuda-includes.sh"
    cuda_isolate_environment
    cuda_include_flags "$CUDA_PATH"
    BACKEND_FLAGS+=("--acpp-cuda-path=$CUDA_PATH" "${CUDA_INCLUDE_FLAGS[@]}")
    BACKEND_FLAGS+=('--acpp-cuda-cxx-flags=-U__FLOAT128__ -U__SIZEOF_FLOAT128__ -isystem $ACPP_PATH/include/AdaptiveCpp/hipSYCL/std/hiplike')
    BACKEND_FLAGS+=("--acpp-cuda-link-line=-L$CUDA_LIBRARY_DIR -Wl,-rpath,$CUDA_LIBRARY_DIR -lcudart")
    TORCH_DEVICE="cuda"
    ;;
  hip)
    [[ -n "$ARCH" ]] || { echo "HIP architecture is required, e.g. gfx942" >&2; usage; exit 2; }
    TARGETS="hip:$ARCH"
    [[ -z "${ROCM_PATH:-}" ]] || BACKEND_FLAGS+=("--acpp-rocm-path=$ROCM_PATH")
    TORCH_DEVICE="cuda"
    ;;
  *)
    usage
    exit 2
    ;;
esac

# Final launch geometry. These are fixed benchmark design choices, not tuning
# knobs. AdaptiveCpp CPU uses the best measured CPU configuration; all GPU
# targets use the fixed GPU configuration selected during tuning.
if [[ "$MODE" == "cpu" ]]; then
  VJP_TEAM_SIZE=1
  VJP_ITEMS_PER_LANE=8
  COMPACT_TEAM_SIZE=16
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

# Remove completeness markers before rebuilding so a failed build is never
# reported as available. Other variants are untouched.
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
if [[ -n "${ACPP_PREFIX:-}" ]]; then
  RPATH_FLAGS+=("-Wl,-rpath,$ACPP_PREFIX/lib" "-Wl,-rpath-link,$ACPP_PREFIX/lib")
fi
if [[ -n "${LLVM_PREFIX:-}" ]]; then
  RPATH_FLAGS+=("-Wl,-rpath,$LLVM_PREFIX/lib" "-Wl,-rpath-link,$LLVM_PREFIX/lib")
fi
if [[ "$MODE" == "cpu" && -n "${LLVM_PREFIX:-}" ]]; then
  LIBOMP="$(find "$LLVM_PREFIX/lib" -name libomp.so -print -quit 2>/dev/null || true)"
  [[ -n "$LIBOMP" ]] || { echo "AdaptiveCpp CPU libomp.so not found under $LLVM_PREFIX/lib" >&2; exit 2; }
  RPATH_FLAGS+=("-Wl,-rpath,$(dirname "$LIBOMP")")
fi

"$CXX" \
  -O3 -std=c++17 -DNDEBUG -DQUANTOM_SYCL_NATIVE=1 \
  -DQUANTOM_SYCL_VJP_TEAM_SIZE="$VJP_TEAM_SIZE" \
  -DQUANTOM_SYCL_VJP_ITEMS_PER_LANE="$VJP_ITEMS_PER_LANE" \
  -DQUANTOM_SYCL_COMPACT_TEAM_SIZE="$COMPACT_TEAM_SIZE" \
  -DQUANTOM_SYCL_COMPACT_ITEMS_PER_LANE="$COMPACT_ITEMS_PER_LANE" \
  -fPIC -shared \
  "${HOST_FLAGS[@]}" \
  --acpp-targets="$TARGETS" \
  "${BACKEND_FLAGS[@]}" \
  -I"$ROOT" \
  "${EXTRA[@]}" \
  "${DIAGNOSTIC_FLAGS[@]}" \
  "${RPATH_FLAGS[@]}" \
  "$HERE/loits_core.cpp" "$HERE/runtime.cpp" \
  -Wl,-soname,libquantom_loits_sycl.so \
  -o "$BUILD/libquantom_loits_sycl.so"

if [[ "$VARIANT" == *-usm-diag ]] && ! grep -aFq 'QUANTOM_USM,' "$BUILD/libquantom_loits_sycl.so"; then
  echo "USM instrumentation missing in $BUILD/libquantom_loits_sycl.so" >&2
  exit 1
fi

rm -f "$BUILD"/quantom_loits_sycl_binding*.so "$BUILD"/bindings.o "$BUILD"/build.ninja "$BUILD"/lock
(cd "$ROOT" && QUANTOM_SYCL_VARIANT="$VARIANT" python -m sycl.build)

QUANTOM_SYCL_COMPILER_VERSION="$("$CXX" --version 2>&1)" python - "$BUILD/variant.py" "acpp" "$MODE" "$TORCH_DEVICE" "$ARCH" \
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
