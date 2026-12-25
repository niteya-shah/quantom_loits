#!/usr/bin/env bash
set -e

PREFIX="${CONDA_PREFIX:?Activate the ROCm Torch environment}"
COMPILER="${1:-$PREFIX/bin/hipcc}"

for required in bin/hipcc include/hip/hip_runtime.h include/hsa/hsa.h \
    include/amd_comgr/amd_comgr.h lib/libamdhip64.so lib/libhiprtc.so \
    lib/libhsa-runtime64.so lib/libamd_comgr.so \
    amdgcn/bitcode/hip.bc amdgcn/bitcode/ockl.bc amdgcn/bitcode/ocml.bc; do
    [[ -e "$PREFIX/$required" ]] || {
        echo "Missing ROCm dependency: $PREFIX/$required" >&2
        exit 2
    }
done
[[ -x "$COMPILER" ]] || { echo "Missing ROCm compiler: $COMPILER" >&2; exit 2; }

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cat > "$WORK/probe.hip" <<'HIP'
#include <hip/hip_runtime.h>
#include <hsa/hsa.h>
#include <amd_comgr/amd_comgr.h>
__global__ void probe() {}
int main() { probe<<<1, 1>>>(); }
HIP

flags=(--rocm-path="$PREFIX" --rocm-device-lib-path="$PREFIX/amdgcn/bitcode" --offload-arch=gfx942)
if [[ $# -eq 0 ]]; then
    HIP_PLATFORM=amd ROCM_PATH="$PREFIX" "$COMPILER" "${flags[@]}" "$WORK/probe.hip" \
        -L"$PREFIX/lib" -Wl,-rpath-link,"$PREFIX/lib" -lhsa-runtime64 -lamd_comgr -o "$WORK/probe"
else
    GCC="$PREFIX/bin/x86_64-conda-linux-gnu-g++"
    "$COMPILER" "${flags[@]}" --gcc-install-dir="$(dirname "$("$GCC" -print-file-name=crtbegin.o)")" \
        --sysroot="$("$GCC" -print-sysroot)" -isystem "$PREFIX/include" \
        -c "$WORK/probe.hip" -o "$WORK/probe.o"
fi
echo "ROCm gfx942 compiler check passed: $COMPILER"
