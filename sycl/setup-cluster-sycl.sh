#!/usr/bin/env bash
set -e


usage() {
    echo "usage: $0 <oregon|odyssey> fetch [all|acpp|dpcpp]" >&2
    echo "       $0 <instinct|pinwheel|mercury|phoenix|odyssey> <install|build> [all|acpp|dpcpp]" >&2
    echo "       $0 aurora build dpcpp" >&2
}

[[ $# -ge 2 && $# -le 3 ]] || {
    usage
    exit 2
}

SITE="$1"
ACTION="$2"
REQUESTED="${3:-all}"

case "$SITE:$ACTION" in
    oregon:fetch|odyssey:fetch|instinct:install|pinwheel:install|mercury:install|phoenix:install|odyssey:install|instinct:build|pinwheel:build|mercury:build|phoenix:build|odyssey:build|aurora:build) ;;
    *) usage; exit 2 ;;
esac

case "$REQUESTED" in
    all|acpp|dpcpp) ;;
    *)
        echo "ERROR: implementation must be all, acpp, or dpcpp" >&2
        usage
        exit 2
        ;;
esac

LLVM_TARGETS=cpu,cuda,hip

case "$SITE" in
    oregon)
        GPU_BACKEND=all
        GPU_ARCH=
        ACPP_TARGET=all
        ;;
    odyssey)
        GPU_BACKEND=hip
        GPU_ARCH=gfx942
        ACPP_TARGET=hip
        ACPP_ARCH=gfx942
        ACPP_VARIANT=acpp-odyssey-mi300a
        DPCPP_VARIANT=dpcpp-odyssey-mi300a
        ;;
    mercury|phoenix)
        GPU_BACKEND=cuda
        GPU_ARCH=sm_90
        ACPP_TARGET=cuda
        ACPP_ARCH=sm_90
        ACPP_VARIANT=acpp-$SITE-h200
        DPCPP_VARIANT=dpcpp-$SITE-h200
        ;;
    instinct|pinwheel)
        GPU_BACKEND=cpu
        GPU_ARCH=
        ACPP_TARGET=cpu
        ACPP_ARCH=
        ACPP_VARIANT=acpp-$SITE-cpu
        DPCPP_VARIANT=dpcpp-$SITE-cpu
        ;;
    aurora)
        GPU_BACKEND=xpu
        GPU_ARCH=
        ACPP_TARGET=
        ACPP_ARCH=
        ACPP_VARIANT=
        DPCPP_VARIANT=dpcpp-aurora-pvc
        if [[ "$REQUESTED" == "acpp" ]]; then
            echo "ERROR: AdaptiveCpp is intentionally disabled for Aurora." >&2
            exit 2
        fi
        REQUESTED=dpcpp
        ;;
    *)
        echo "ERROR: unknown site '$SITE'" >&2
        usage
        exit 2
        ;;
esac

DPCPP_TARGETS="$GPU_BACKEND"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TOOLCHAIN_ROOT="${TOOLCHAIN_ROOT:-$ROOT/.toolchains}"
mkdir -p "$TOOLCHAIN_ROOT"
TOOLCHAIN_ROOT="$(cd "$TOOLCHAIN_ROOT" && pwd)"
TOOLCHAIN_SOURCE_ROOT="$TOOLCHAIN_ROOT/sources"
TOOLCHAIN_WORK_ROOT="$TOOLCHAIN_ROOT/work"
JOBS="${JOBS:-$(nproc)}"
if [[ "$SITE" != "aurora" ]]; then
    source "$ROOT/toolchains.lock"
    if [[ "$GPU_BACKEND" == hip ]]; then
        source "$ROOT/sycl/rocm-toolchains.lock"
        LLVM_TARGETS=cpu,hip
    fi
    export LLVM_REF
    for ref in "$LLVM_REF" "$ACPP_REF" "$DPCPP_REF"; do
        [[ "$ref" =~ ^[[:xdigit:]]{40}$ ]] || { echo "Invalid toolchain commit: $ref" >&2; exit 2; }
    done
else
    LLVM_VERSION=site
    LLVM_REF=site
    ACPP_REF=site
    DPCPP_REF=site
fi
[[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || {
    echo "ERROR: JOBS must be a positive integer" >&2
    exit 2
}

mkdir -p "$TOOLCHAIN_ROOT" "$TOOLCHAIN_SOURCE_ROOT" "$TOOLCHAIN_WORK_ROOT"

SHARED_ROOT="$TOOLCHAIN_ROOT/oregon/conda"
LOCK_ROOT="$SHARED_ROOT"
SHARED_WORK_ROOT="$TOOLCHAIN_WORK_ROOT/oregon/conda"
mkdir -p "$LOCK_ROOT"

set_acpp_paths() {
    local prefix="$1" work="$2"
    LLVM_PREFIX="$prefix/llvm-$LLVM_REF"
    ACPP_PREFIX="$prefix/$GPU_BACKEND/adaptivecpp-$ACPP_REF-llvm-$LLVM_REF"
    export LLVM_WORKDIR="$work/llvm-$LLVM_REF"
    export ACPP_WORKDIR="$work/$GPU_BACKEND/acpp-$ACPP_REF-llvm-$LLVM_REF"
}

set_dpcpp_paths() {
    local prefix="$1" work="$2"
    DPCPP_PREFIX="$prefix/$GPU_BACKEND/dpcpp-$DPCPP_REF"
    export DPCPP_WORKDIR="$work/$GPU_BACKEND/dpcpp-$DPCPP_REF"
}

set_acpp_paths "$SHARED_ROOT" "$SHARED_WORK_ROOT"
set_dpcpp_paths "$SHARED_ROOT" "$SHARED_WORK_ROOT"

export LLVM_SOURCE_DIR="$TOOLCHAIN_SOURCE_ROOT/llvm-$LLVM_REF"
export ACPP_SOURCE_DIR="$TOOLCHAIN_SOURCE_ROOT/adaptivecpp-$ACPP_REF"
export DPCPP_SOURCE_DIR="$TOOLCHAIN_SOURCE_ROOT/intel-llvm-$DPCPP_REF"

configure_environment() {
    if [[ "$SITE" == aurora ]]; then
        case ":${LOADEDMODULES:-}:" in
            *:frameworks:*|*:frameworks/*:*) ;;
            *) echo "Load Aurora's frameworks module: module load frameworks" >&2; exit 2 ;;
        esac
        export DPCPP_XPU_CXX="$(command -v icpx)"
        [[ -x "$DPCPP_XPU_CXX" ]] || { echo "System icpx not found." >&2; exit 2; }
        unset ACPP_GCC_SYSROOT ACPP_GCC_INSTALL_DIR
        return
    fi
    local expected="$ROOT/.envs/$SITE/torch"
    if [[ -z "${CONDA_PREFIX:-}" || ! "$CONDA_PREFIX" -ef "$expected" ]]; then
        echo "Activate the site Torch environment: micromamba activate $expected" >&2
        exit 2
    fi

    export LLVM_C_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
    export LLVM_CXX_COMPILER="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
    export DPCPP_HOST_CC="$LLVM_C_COMPILER" DPCPP_HOST_CXX="$LLVM_CXX_COMPILER"
    export CC="$LLVM_C_COMPILER" CXX="$LLVM_CXX_COMPILER"
    if [[ ! -x "$CC" || ! -x "$CXX" ]]; then
        echo "Conda GCC is missing. Install the Torch environment with scripts/install-env.sh." >&2
        exit 2
    fi
    "$CONDA_PREFIX/bin/python" -c 'import yaml'
    export CMAKE_PREFIX_PATH="$CONDA_PREFIX"
    if [[ "$REQUESTED" != dpcpp ]]; then
        for required in include/numa.h lib/libnuma.so; do
            if [[ ! -e "$CONDA_PREFIX/$required" ]]; then
                echo "Missing Conda dependency: $CONDA_PREFIX/$required. Run scripts/install-env.sh $SITE torch --update." >&2
                exit 2
            fi
        done
    fi
    export ACPP_GCC_INSTALL_DIR="$(dirname "$("$CXX" -print-file-name=crtbegin.o)")"
    export ACPP_GCC_SYSROOT="$("$CXX" -print-sysroot)"
    if [[ ! -f "$ACPP_GCC_INSTALL_DIR/crtbegin.o" || ! -d "$ACPP_GCC_SYSROOT" ]]; then
        echo "Conda GCC sysroot or runtime not found." >&2
        exit 2
    fi

    (
        probe_dir="$(mktemp -d)" || exit
        trap 'rm -rf "$probe_dir"' EXIT
        printf '#include <iostream>\nint main() { return std::cin.bad(); }\n' | \
            "$CXX" -x c++ - -o "$probe_dir/probe" || exit
        "$probe_dir/probe"
    ) || {
        echo "Conda host compiler cannot produce a runnable binary on this system. Check glibc and sysroot_linux-64." >&2
        exit 2
    }

    case "$GPU_BACKEND" in
        cuda)
            source "$ROOT/sycl/cuda-includes.sh"
            cuda_isolate_environment
            cuda_include_flags "$CUDA_PATH"
            ;;
        hip)
            export ROCM_PATH="$CONDA_PREFIX" ROCM_HOME="$CONDA_PREFIX"
            bash "$ROOT/scripts/check-rocm.sh"
            ;;
    esac
}

print_config() {
    echo "============================================================"
    echo "QuantOm SYCL setup"
    echo "============================================================"
    echo "site:                $SITE"
    echo "action:              $ACTION"
    echo "requested:           $REQUESTED"
    echo "backend:             $GPU_BACKEND"
    [[ -z "$GPU_ARCH" ]] || echo "architecture:        $GPU_ARCH"
    [[ -z "${HOST_GLIBC:-}" ]] || echo "host glibc:          $HOST_GLIBC"
    [[ -z "${SYSROOT_GLIBC:-}" ]] || echo "sysroot glibc:       $SYSROOT_GLIBC"
    echo "toolchain root:      $TOOLCHAIN_ROOT"
    echo "source root:         $TOOLCHAIN_SOURCE_ROOT"
    echo "work root:           $TOOLCHAIN_WORK_ROOT"
    if [[ "$REQUESTED" == "acpp" || "$REQUESTED" == "all" ]]; then
        echo "host gcc:            ${LLVM_C_COMPILER:-}"
        echo "host g++:            ${LLVM_CXX_COMPILER:-}"
        echo "GCC install dir:     ${ACPP_GCC_INSTALL_DIR:-}"
        echo "LLVM:                $LLVM_VERSION"
        echo "LLVM targets:        $LLVM_TARGETS"
        echo "LLVM source:         $LLVM_SOURCE_DIR"
        echo "LLVM prefix:         $LLVM_PREFIX"
        echo "AdaptiveCpp ref:     $ACPP_REF"
        echo "AdaptiveCpp target:  $ACPP_TARGET"
        echo "AdaptiveCpp source:  $ACPP_SOURCE_DIR"
        echo "AdaptiveCpp prefix:  $ACPP_PREFIX"
    fi
    if [[ "$REQUESTED" == "dpcpp" || "$REQUESTED" == "all" ]]; then
        if [[ "$SITE" == "aurora" ]]; then
            echo "DPC++:               $DPCPP_XPU_CXX"
        else
            echo "DPC++ ref:           $DPCPP_REF"
            echo "DPC++ targets:       $DPCPP_TARGETS"
            echo "DPC++ source:        $DPCPP_SOURCE_DIR"
            echo "DPC++ prefix:        $DPCPP_PREFIX"
        fi
    fi
    [[ -z "${CUDA_PATH:-}" ]] || echo "CUDA_PATH:           $CUDA_PATH"
    [[ -z "${ROCM_PATH:-}" ]] || echo "ROCM_PATH:           $ROCM_PATH"
    echo "============================================================"
}

fetch_acpp_sources() {
    local llvm_source="$TOOLCHAIN_SOURCE_ROOT/llvm-$LLVM_REF"
    local acpp_source="$TOOLCHAIN_SOURCE_ROOT/adaptivecpp-$ACPP_REF"
    ./sycl/fetch-source.sh https://github.com/llvm/llvm-project.git "$llvm_source" "$LLVM_REF"
    ./sycl/fetch-source.sh https://github.com/AdaptiveCpp/AdaptiveCpp.git "$acpp_source" "$ACPP_REF"
    [[ "$(git -C "$llvm_source" rev-parse HEAD)" == "$LLVM_REF" ]]
    [[ "$(git -C "$acpp_source" rev-parse HEAD)" == "$ACPP_REF" ]]
}

fetch_dpcpp_source() {
    ./sycl/fetch-source.sh https://github.com/intel/llvm.git "$DPCPP_SOURCE_DIR" "$DPCPP_REF"
    [[ "$(git -C "$DPCPP_SOURCE_DIR" rev-parse HEAD)" == "$DPCPP_REF" ]]
}

require_source() {
    local source="$1" ref="$2"
    if [[ "$(git -C "$source" rev-parse HEAD 2>/dev/null)" != "$ref" ]]; then
        echo "Missing pinned source: $source ($ref). Run $0 oregon fetch all." >&2
        exit 2
    fi
}

llvm_link_ready() (
    probe_dir="$(mktemp -d)" || exit 1
    trap 'rm -rf "$probe_dir"' EXIT
    printf '#include <llvm-c/Core.h>\nint main() { LLVMContextDispose(LLVMContextCreate()); }\n' | \
        "$LLVM_PREFIX/bin/clang++" "--gcc-install-dir=$ACPP_GCC_INSTALL_DIR" \
        "--sysroot=$ACPP_GCC_SYSROOT" -isystem "$CONDA_PREFIX/include" \
        -isystem "$LLVM_PREFIX/include" -L"$LLVM_PREFIX/lib" -L"$CONDA_PREFIX/lib" \
        -Wl,-rpath,"$LLVM_PREFIX/lib" -Wl,-rpath-link,"$LLVM_PREFIX/lib" \
        -Wl,-rpath,"$CONDA_PREFIX/lib" -Wl,-rpath-link,"$CONDA_PREFIX/lib" \
        -x c++ - -lLLVM -o "$probe_dir/probe" || exit 1
    "$probe_dir/probe"
)

llvm_ready() {
    local info="$LLVM_PREFIX/quantom-llvm-info.txt"
    [[ -x "$LLVM_PREFIX/bin/clang++" && -x "$LLVM_PREFIX/bin/llvm-config" &&
       -f "$LLVM_PREFIX/lib/libLLVM.so" && -f "$info" ]] &&
        grep -Fxq "build_profile=conda-minimal-v2" "$info" &&
        grep -Fxq "commit=$LLVM_REF" "$info" &&
        grep -Fxq "requested_targets=$LLVM_TARGETS" "$info" &&
        { (( ${LLVM_VERSION%%.*} < 22 )) || grep -Fxq "zlib=FORCE_ON" "$info"; } &&
        "$LLVM_PREFIX/bin/llvm-config" --version >/dev/null 2>&1 &&
        "$LLVM_PREFIX/bin/clang++" --version >/dev/null 2>&1 &&
        "$LLVM_PREFIX/bin/ld.lld" --version >/dev/null 2>&1 &&
        llvm_link_ready >/dev/null 2>&1
}

acpp_ready() {
    llvm_ready && [[ -x "$ACPP_PREFIX/bin/acpp" && -f "$ACPP_PREFIX/quantom-acpp-info.txt" ]] &&
        grep -Fxq "llvm_profile=conda-minimal-v2" "$ACPP_PREFIX/quantom-acpp-info.txt" &&
        grep -Fxq "runtime_profile=conda-libomp-rpath-v1" "$ACPP_PREFIX/quantom-acpp-info.txt" &&
        grep -Fxq "adaptivecpp_commit=$ACPP_REF" "$ACPP_PREFIX/quantom-acpp-info.txt" &&
        grep -Fxq "llvm_prefix=$LLVM_PREFIX" "$ACPP_PREFIX/quantom-acpp-info.txt" &&
        grep -Fxq "target=$GPU_BACKEND" "$ACPP_PREFIX/quantom-acpp-info.txt"
}

dpcpp_ready() {
    [[ -x "$DPCPP_PREFIX/bin/clang++" && -d "$DPCPP_PREFIX/lib" &&
       -f "$DPCPP_PREFIX/quantom-dpcpp-info.txt" ]] &&
        grep -Fxq "build_profile=conda-device-flags-v2" "$DPCPP_PREFIX/quantom-dpcpp-info.txt" &&
        grep -Fxq "commit=$DPCPP_REF" "$DPCPP_PREFIX/quantom-dpcpp-info.txt" &&
        grep -Fxq "targets=$DPCPP_TARGETS" "$DPCPP_PREFIX/quantom-dpcpp-info.txt" &&
        "$DPCPP_PREFIX/bin/clang++" --version >/dev/null 2>&1
}

select_build_root() {
    [[ "$SITE" != aurora ]] || return 0
    HOST_GLIBC="$(getconf GNU_LIBC_VERSION)"
    HOST_GLIBC="${HOST_GLIBC#glibc }"
    SYSROOT_GLIBC="$("$LLVM_C_COMPILER" "--sysroot=$ACPP_GCC_SYSROOT" \
        -dM -E -include features.h -x c /dev/null | awk '
        $2 == "__GLIBC__" { major=$3 }
        $2 == "__GLIBC_MINOR__" { minor=$3 }
        END { if (major != "" && minor != "") print major "." minor }')"
    if [[ ! "$HOST_GLIBC" =~ ^[0-9]+\.[0-9]+$ || ! "$SYSROOT_GLIBC" =~ ^[0-9]+\.[0-9]+$ ]]; then
        echo "Cannot determine the host or Conda sysroot glibc version." >&2
        exit 2
    fi

    local abi="sysroot-$SYSROOT_GLIBC"
    local legacy="glibc-$SYSROOT_GLIBC"
    if [[ "$REQUESTED" != dpcpp ]] && ! llvm_ready; then
        if [[ -x "$LLVM_PREFIX/bin/llvm-config" ]]; then
            echo "Existing LLVM is incompatible with the Conda sysroot or build profile: $LLVM_PREFIX"
        fi
        set_acpp_paths "$LOCK_ROOT/$abi" "$SHARED_WORK_ROOT/$abi"
        if ! llvm_ready; then
            set_acpp_paths "$LOCK_ROOT/$legacy" "$SHARED_WORK_ROOT/$legacy"
            if ! llvm_ready &&
               { [[ -f "$LLVM_PREFIX/quantom-llvm-info.txt" ]] ||
                 [[ ! -f "$LLVM_WORKDIR/build/CMakeCache.txt" ]] ||
                 [[ "$HOST_GLIBC" != "$SYSROOT_GLIBC" ]]; }; then
                set_acpp_paths "$LOCK_ROOT/$abi" "$SHARED_WORK_ROOT/$abi"
            fi
        fi
    fi

    if [[ "$REQUESTED" != acpp ]] && ! dpcpp_ready; then
        local host_abi="glibc-$HOST_GLIBC"
        if [[ -f "$DPCPP_PREFIX/quantom-dpcpp-info.txt" || ! -d "$DPCPP_PREFIX" ]]; then
            set_dpcpp_paths "$LOCK_ROOT/$host_abi" "$SHARED_WORK_ROOT/$host_abi"
        fi
    fi
}

install_llvm_for_acpp() {
    if llvm_ready; then
        echo "Reusing LLVM: $LLVM_PREFIX"
        return
    fi
    require_source "$LLVM_SOURCE_DIR" "$LLVM_REF"
    LLVM_JOBS="$JOBS" ./sycl/install-llvm.sh "$LLVM_PREFIX" "$LLVM_TARGETS" "$LLVM_VERSION"
    if ! llvm_ready; then
        echo "Installed LLVM cannot link against Conda sysroot $ACPP_GCC_SYSROOT." >&2
        llvm_link_ready
        exit 2
    fi
}

install_acpp() {
    if acpp_ready; then
        echo "Reusing AdaptiveCpp: $ACPP_PREFIX"
        return
    fi
    require_source "$ACPP_SOURCE_DIR" "$ACPP_REF"
    ACPP_REF="$ACPP_REF" ACPP_JOBS="$JOBS" ./sycl/install-acpp.sh "$ACPP_PREFIX" "$LLVM_PREFIX" "$GPU_BACKEND" "$ACPP_REF"
    acpp_ready
}

install_dpcpp() {
    if dpcpp_ready; then
        echo "Reusing DPC++: $DPCPP_PREFIX"
        return
    fi
    require_source "$DPCPP_SOURCE_DIR" "$DPCPP_REF"
    DPCPP_REF="$DPCPP_REF" DPCPP_JOBS="$JOBS" ./sycl/install-dpcpp.sh "$DPCPP_PREFIX" "$DPCPP_TARGETS" "$DPCPP_REF"
    dpcpp_ready
}

build_acpp_backend() {
    echo
    echo "=== Building QuantOm AdaptiveCpp backend: $ACPP_VARIANT ==="
    local mask="$GPU_BACKEND"
    if [[ "$GPU_BACKEND" == "cpu" ]]; then mask=omp; fi
    ACPP_VISIBILITY_MASK="$mask" \
    QUANTOM_TOOLCHAIN_REV="$ACPP_REF" \
    QUANTOM_LLVM_REV="$LLVM_REF" \
    ACPP_PREFIX="$ACPP_PREFIX" LLVM_PREFIX="$LLVM_PREFIX" make build-sycl-acpp \
        SYCL_VARIANT="$ACPP_VARIANT" \
        SYCL_TARGET="$ACPP_TARGET" \
        SYCL_ARCH="$ACPP_ARCH"
}

build_dpcpp_backend() {
    echo
    echo "=== Building QuantOm DPC++ backend: $DPCPP_VARIANT ==="

    if [[ "$SITE" == "aurora" ]]; then
        if ! command -v "${DPCPP_XPU_CXX:-${DPCPP_CXX:-icpx}}" >/dev/null 2>&1; then
            echo "ERROR: System DPC++ compiler not found." >&2
            exit 127
        fi
        DPCPP_PREFIX="" QUANTOM_TOOLCHAIN_REV=site ONEAPI_DEVICE_SELECTOR=level_zero:gpu make build-sycl-dpcpp \
            SYCL_VARIANT="$DPCPP_VARIANT" SYCL_TARGET=xpu
    else
        local selector="$GPU_BACKEND:gpu"
        if [[ "$GPU_BACKEND" == "cpu" ]]; then selector=native_cpu:cpu; fi
        ONEAPI_DEVICE_SELECTOR="$selector" QUANTOM_TOOLCHAIN_REV="$DPCPP_REF" DPCPP_PREFIX="$DPCPP_PREFIX" make build-sycl-dpcpp \
            SYCL_VARIANT="$DPCPP_VARIANT" \
            SYCL_TARGET="$GPU_BACKEND" \
            SYCL_ARCH="$GPU_ARCH"
    fi
}

if [[ "$ACTION" == "fetch" ]]; then
    print_config
    if [[ "$REQUESTED" != "dpcpp" ]]; then
        fetch_acpp_sources
        if [[ "$SITE" == oregon ]]; then
            (
                source "$ROOT/sycl/rocm-toolchains.lock"
                fetch_acpp_sources
            )
        fi
    fi
    if [[ "$REQUESTED" != "acpp" ]]; then fetch_dpcpp_source; fi
    echo "Source download complete. Run $0 <site> install $REQUESTED on each target."
    exit 0
fi

configure_environment
if [[ "$ACTION" == "install" ]]; then
    exec 9>"$LOCK_ROOT/.install.lock"
    flock -n 9 || { echo "Waiting for another SYCL installation to finish."; flock 9; }
fi
select_build_root
print_config

if [[ "$ACTION" == "install" ]]; then
    if [[ "$REQUESTED" != "dpcpp" ]]; then
        install_llvm_for_acpp
        install_acpp
    fi
    if [[ "$REQUESTED" != "acpp" ]]; then
        install_dpcpp
    fi
    echo "Shared $GPU_BACKEND toolchains ready."
    exit 0
fi

if [[ "$SITE" != "aurora" ]]; then
    if [[ "$REQUESTED" != "dpcpp" ]] && ! acpp_ready; then
        echo "Shared AdaptiveCpp/LLVM not installed. Run $0 $SITE install acpp." >&2
        exit 2
    fi
    if [[ "$REQUESTED" != "acpp" ]] && ! dpcpp_ready; then
        echo "Shared DPC++ not installed. Run $0 $SITE install dpcpp." >&2
        exit 2
    fi
fi

if [[ "${QUANTOM_SYCL_USM_DIAGNOSTICS:-0}" == 1 ]]; then
    if [[ "$GPU_BACKEND" != cuda ]]; then
        echo "USM diagnostics are supported on the H200 only." >&2
        exit 2
    fi
    ACPP_VARIANT="$ACPP_VARIANT-usm-diag"
    DPCPP_VARIANT="$DPCPP_VARIANT-usm-diag"
    export SYCL_EXTRA_FLAGS="${SYCL_EXTRA_FLAGS:-} -DQUANTOM_SYCL_USM_DIAGNOSTICS=1"
fi

if [[ "$REQUESTED" != "dpcpp" ]]; then build_acpp_backend; fi
if [[ "$REQUESTED" != "acpp" ]]; then build_dpcpp_backend; fi

echo "Available builds:"
make list-sycl-builds
