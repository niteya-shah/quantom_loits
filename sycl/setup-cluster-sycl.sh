#!/usr/bin/env bash
set -e


# Fetch exact pinned sources, then build within the site's toolchain directory.
modules_odyssey() {
       module load gcc/13.2
       module load cmake/3.31.1
       module load boost/1.75
       module load hwloc/2.4.0
       module load rocm/7.2.4
   :
}

modules_h200() {
    modules_instinct
    module load cuda/12.9
}

modules_instinct() {
    # Instinct is used only for CPU scaling. No CUDA/ROCm modules are loaded.
    module load gcc/13.2
    module load cmake/3.31.1
    module load boost/1.75
    module load hwloc/2.4.0
    :
}

modules_aurora() {
    # Aurora provides PyTorch/XPU and DPC++ through this module. AdaptiveCpp is
    # intentionally disabled there.
    module load frameworks
}

usage() {
    echo "usage: $0 <instinct|pinwheel|mercury|phoenix|odyssey|aurora> <fetch|build> [all|acpp|dpcpp]" >&2
    echo "Run scripts/pin-toolchains.sh once before fetch/build (except Aurora)." >&2
}

[[ $# -ge 2 && $# -le 3 ]] || {
    usage
    exit 2
}

SITE="$1"
ACTION="$2"
REQUESTED="${3:-all}"

case "$ACTION" in
    fetch|build) ;;
    *)
        echo "ERROR: action must be fetch or build" >&2
        usage
        exit 2
        ;;
esac

case "$REQUESTED" in
    all|acpp|dpcpp) ;;
    *)
        echo "ERROR: implementation must be all, acpp, or dpcpp" >&2
        usage
        exit 2
        ;;
esac

case "$SITE" in
    odyssey)
        GPU_BACKEND=hip
        GPU_ARCH=gfx942
        ACPP_TARGET=hip
        ACPP_ARCH=gfx942
        LLVM_TARGETS=cpu,hip
        DPCPP_TARGETS=hip
        ACPP_VARIANT=acpp-odyssey-mi300a
        DPCPP_VARIANT=dpcpp-odyssey-mi300a
        ;;
    mercury|phoenix)
        GPU_BACKEND=cuda
        GPU_ARCH=sm_90
        ACPP_TARGET=cuda
        ACPP_ARCH=sm_90
        LLVM_TARGETS=cpu,cuda
        DPCPP_TARGETS=cuda
        ACPP_VARIANT=acpp-$SITE-h200
        DPCPP_VARIANT=dpcpp-$SITE-h200
        ;;
    instinct|pinwheel)
        GPU_BACKEND=cpu
        GPU_ARCH=
        ACPP_TARGET=cpu
        ACPP_ARCH=
        LLVM_TARGETS=cpu
        DPCPP_TARGETS=cpu
        ACPP_VARIANT=acpp-$SITE-cpu
        DPCPP_VARIANT=dpcpp-$SITE-cpu
        ;;
    aurora)
        GPU_BACKEND=xpu
        GPU_ARCH=
        ACPP_TARGET=
        ACPP_ARCH=
        LLVM_TARGETS=
        DPCPP_TARGETS=xpu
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

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TOOLCHAIN_ROOT="${TOOLCHAIN_ROOT:-$ROOT/.toolchains}"
TOOLCHAIN_SOURCE_ROOT="$TOOLCHAIN_ROOT/sources"
TOOLCHAIN_WORK_ROOT="$TOOLCHAIN_ROOT/work"
JOBS="${JOBS:-$(nproc)}"
if [[ "$SITE" != "aurora" ]]; then
    source "$ROOT/toolchains.lock"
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

SITE_ROOT="$TOOLCHAIN_ROOT/$SITE"
mkdir -p "$SITE_ROOT"

LLVM_PREFIX="$SITE_ROOT/llvm-$LLVM_REF"
ACPP_PREFIX="$SITE_ROOT/adaptivecpp-$ACPP_REF-llvm-$LLVM_REF"
DPCPP_PREFIX="$SITE_ROOT/dpcpp-$DPCPP_REF"

export LLVM_WORKDIR="$TOOLCHAIN_WORK_ROOT/$SITE/llvm-$LLVM_REF"
export ACPP_WORKDIR="$TOOLCHAIN_WORK_ROOT/$SITE/acpp-$ACPP_REF-llvm-$LLVM_REF"
export DPCPP_WORKDIR="$TOOLCHAIN_WORK_ROOT/$SITE/dpcpp-$DPCPP_REF"

export LLVM_SOURCE_DIR="$TOOLCHAIN_SOURCE_ROOT/llvm-$LLVM_REF"
export ACPP_SOURCE_DIR="$TOOLCHAIN_SOURCE_ROOT/adaptivecpp-$ACPP_REF"
export DPCPP_SOURCE_DIR="$TOOLCHAIN_SOURCE_ROOT/intel-llvm-$DPCPP_REF"

configure_host_gcc() {
    local host_cc host_cxx gcc_crt gcc_libstdcpp gcc_libdir

    host_cc="${LLVM_C_COMPILER:-$(command -v gcc || true)}"
    host_cxx="${LLVM_CXX_COMPILER:-$(command -v g++ || true)}"

    [[ -n "$host_cc" && -x "$host_cc" ]] || {
        echo "ERROR: gcc not found after loading the site modules." >&2
        exit 127
    }
    [[ -n "$host_cxx" && -x "$host_cxx" ]] || {
        echo "ERROR: g++ not found after loading the site modules." >&2
        exit 127
    }

    gcc_crt="$("$host_cxx" -print-file-name=crtbegin.o)"
    gcc_libstdcpp="$("$host_cxx" -print-file-name=libstdc++.so.6)"

    [[ "$gcc_crt" = /* && -f "$gcc_crt" ]] || {
        echo "ERROR: could not resolve crtbegin.o from $host_cxx" >&2
        exit 2
    }
    [[ "$gcc_libstdcpp" = /* && -f "$gcc_libstdcpp" ]] || {
        echo "ERROR: could not resolve libstdc++.so.6 from $host_cxx" >&2
        exit 2
    }

    export LLVM_C_COMPILER="${LLVM_C_COMPILER:-$host_cc}"
    export LLVM_CXX_COMPILER="${LLVM_CXX_COMPILER:-$host_cxx}"
    export DPCPP_HOST_CC="${DPCPP_HOST_CC:-$host_cc}"
    export DPCPP_HOST_CXX="${DPCPP_HOST_CXX:-$host_cxx}"
    export ACPP_GCC_INSTALL_DIR="${ACPP_GCC_INSTALL_DIR:-$(dirname "$gcc_crt")}"

    gcc_libdir="$(dirname "$gcc_libstdcpp")"
    case ":${LD_LIBRARY_PATH:-}:" in
        *":$gcc_libdir:"*) ;;
        *) export LD_LIBRARY_PATH="$gcc_libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
    esac
}

resolve_vendor_paths() {
    if [[ "$GPU_BACKEND" == "cuda" ]]; then
        if [[ -z "${CUDA_PATH:-}" ]]; then
            if [[ -n "${CUDA_HOME:-}" ]]; then
                export CUDA_PATH="$CUDA_HOME"
            elif [[ -n "${CUDA_ROOT:-}" ]]; then
                export CUDA_PATH="$CUDA_ROOT"
            elif command -v nvcc >/dev/null 2>&1; then
                export CUDA_PATH="$(cd "$(dirname "$(readlink -f "$(command -v nvcc)")")/.." && pwd)"
            fi
        fi
        [[ -n "${CUDA_PATH:-}" && -d "$CUDA_PATH" ]] || {
            echo "ERROR: CUDA_PATH could not be resolved; update modules_${SITE}()." >&2
            exit 2
        }
    elif [[ "$GPU_BACKEND" == "hip" ]]; then
        if [[ -z "${ROCM_PATH:-}" ]]; then
            if [[ -n "${ROCM_HOME:-}" ]]; then
                export ROCM_PATH="$ROCM_HOME"
            elif command -v hipcc >/dev/null 2>&1; then
                export ROCM_PATH="$(cd "$(dirname "$(readlink -f "$(command -v hipcc)")")/.." && pwd)"
            fi
        fi
        [[ -n "${ROCM_PATH:-}" && -d "$ROCM_PATH" ]] || {
            echo "ERROR: ROCM_PATH could not be resolved; update modules_odyssey()." >&2
            exit 2
        }
    fi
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
            echo "DPC++:               site-provided"
        else
            echo "DPC++ ref:           $DPCPP_REF"
            echo "DPC++ source:        $DPCPP_SOURCE_DIR"
            echo "DPC++ prefix:        $DPCPP_PREFIX"
        fi
    fi
    [[ -z "${CUDA_PATH:-}" ]] || echo "CUDA_PATH:           $CUDA_PATH"
    [[ -z "${ROCM_PATH:-}" ]] || echo "ROCM_PATH:           $ROCM_PATH"
    echo "============================================================"
}

fetch_acpp_sources() {
    ./sycl/fetch-source.sh https://github.com/llvm/llvm-project.git "$LLVM_SOURCE_DIR" "$LLVM_REF"
    ./sycl/fetch-source.sh https://github.com/AdaptiveCpp/AdaptiveCpp.git "$ACPP_SOURCE_DIR" "$ACPP_REF"
    [[ "$(git -C "$LLVM_SOURCE_DIR" rev-parse HEAD)" == "$LLVM_REF" ]]
    [[ "$(git -C "$ACPP_SOURCE_DIR" rev-parse HEAD)" == "$ACPP_REF" ]]
}

fetch_dpcpp_source() {
    ./sycl/fetch-source.sh https://github.com/intel/llvm.git "$DPCPP_SOURCE_DIR" "$DPCPP_REF"
    [[ "$(git -C "$DPCPP_SOURCE_DIR" rev-parse HEAD)" == "$DPCPP_REF" ]]
}

install_llvm_for_acpp() {
    if [[ -f "$LLVM_PREFIX/quantom-llvm-info.txt" && -x "$LLVM_PREFIX/bin/clang++" && -x "$LLVM_PREFIX/bin/llvm-config" ]]; then
        echo "LLVM already installed: $LLVM_PREFIX"
        return
    fi

    echo
    echo "=== Building/resuming LLVM $LLVM_VERSION for AdaptiveCpp ==="
    LLVM_JOBS="$JOBS" ./sycl/install-llvm.sh \
        "$LLVM_PREFIX" "$LLVM_TARGETS" "$LLVM_VERSION"
}

install_acpp() {
    if [[ -f "$ACPP_PREFIX/quantom-acpp-info.txt" && -x "$ACPP_PREFIX/bin/acpp" ]]; then
        echo "AdaptiveCpp already installed: $ACPP_PREFIX"
        return
    fi

    echo
    echo "=== Building/resuming AdaptiveCpp $ACPP_REF ==="
    if [[ "$GPU_BACKEND" == "cpu" ]]; then
        ACPP_CPU_ONLY=1 ACPP_REF="$ACPP_REF" ACPP_JOBS="$JOBS" ./sycl/install-acpp.sh \
            "$ACPP_PREFIX" "$LLVM_PREFIX" "$ACPP_REF"
    else
        ACPP_REF="$ACPP_REF" ACPP_JOBS="$JOBS" ./sycl/install-acpp.sh \
            "$ACPP_PREFIX" "$LLVM_PREFIX" "$ACPP_REF"
    fi
}

install_dpcpp() {
    if [[ -f "$DPCPP_PREFIX/quantom-dpcpp-info.txt" && -x "$DPCPP_PREFIX/bin/clang++" && -d "$DPCPP_PREFIX/lib" ]]; then
        echo "DPC++ already built: $DPCPP_PREFIX"
        return
    fi

    echo
    echo "=== Building/resuming DPC++ ($DPCPP_TARGETS) ==="
    DPCPP_REF="$DPCPP_REF" DPCPP_JOBS="$JOBS" ./sycl/install-dpcpp.sh \
        "$DPCPP_PREFIX" "$DPCPP_TARGETS" "$DPCPP_REF"
}

build_acpp_backend() {
    echo
    echo "=== Building QuantOm AdaptiveCpp backend: $ACPP_VARIANT ==="
    QUANTOM_TOOLCHAIN_REV="$(git -C "$ACPP_SOURCE_DIR" rev-parse HEAD)" \
    QUANTOM_LLVM_REV="$(git -C "$LLVM_SOURCE_DIR" rev-parse HEAD)" \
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
            echo "ERROR: Aurora DPC++ compiler not found; update modules_aurora()." >&2
            exit 127
        fi
        make build-sycl-dpcpp \
            SYCL_VARIANT="$DPCPP_VARIANT" SYCL_TARGET=xpu
    else
        QUANTOM_TOOLCHAIN_REV="$DPCPP_REF" DPCPP_PREFIX="$DPCPP_PREFIX" make build-sycl-dpcpp \
            SYCL_VARIANT="$DPCPP_VARIANT" \
            SYCL_TARGET="$GPU_BACKEND" \
            SYCL_ARCH="$GPU_ARCH"
    fi
}

if [[ "$ACTION" == "fetch" ]]; then
    command -v git >/dev/null 2>&1 || { echo "ERROR: git is required for fetch mode" >&2; exit 127; }
    print_config

    case "$REQUESTED" in
        acpp)
            fetch_acpp_sources
            ;;
        dpcpp)
            if [[ "$SITE" == "aurora" ]]; then
                echo "Aurora uses the site DPC++ installation; there is no DPC++ source to fetch."
            else
                fetch_dpcpp_source
            fi
            ;;
        all)
            fetch_acpp_sources
            if [[ "$SITE" == "aurora" ]]; then
                echo "Aurora uses the site DPC++ installation; there is no DPC++ source to fetch."
            else
                fetch_dpcpp_source
            fi
            ;;
    esac

    echo
    echo "Source download complete. Build later with:"
    echo "  ./sycl/setup-cluster-sycl.sh $SITE build $REQUESTED"
    exit 0
fi

# Build mode starts here. There are deliberately no git clone/fetch operations
# below this point.
if [[ "${SKIP_SITE_MODULES:-0}" != "1" ]]; then
case "$SITE" in
    odyssey) modules_odyssey ;;
    mercury|phoenix) modules_h200 ;;
    instinct|pinwheel) modules_instinct ;;
    aurora)   modules_aurora ;;
esac
fi

if [[ "$SITE" != "aurora" ]]; then
    configure_host_gcc
fi
if [[ "$SITE" != "aurora" ]]; then
    resolve_vendor_paths
fi

if [[ "$SITE" != "aurora" && "$REQUESTED" != "dpcpp" ]]; then
    [[ "$(git -C "$LLVM_SOURCE_DIR" rev-parse HEAD)" == "$LLVM_REF" ]]
    [[ "$(git -C "$ACPP_SOURCE_DIR" rev-parse HEAD)" == "$ACPP_REF" ]]
fi
if [[ "$SITE" != "aurora" && "$REQUESTED" != "acpp" ]]; then
    [[ "$(git -C "$DPCPP_SOURCE_DIR" rev-parse HEAD)" == "$DPCPP_REF" ]]
fi
print_config

case "$REQUESTED" in
    acpp)
        install_llvm_for_acpp
        install_acpp
        build_acpp_backend
        ;;
    dpcpp)
        if [[ "$SITE" != "aurora" ]]; then
            install_dpcpp
        fi
        build_dpcpp_backend
        ;;
    all)
        install_llvm_for_acpp
        install_acpp
        build_acpp_backend
        if [[ "$SITE" != "aurora" ]]; then
            install_dpcpp
        fi
        build_dpcpp_backend
        ;;
esac

echo
echo "============================================================"
echo "Completed"
echo "============================================================"
if [[ "$REQUESTED" == "acpp" || "$REQUESTED" == "all" ]]; then
    echo "AdaptiveCpp variant: $ACPP_VARIANT"
    echo "  export QUANTOM_SYCL_VARIANT=$ACPP_VARIANT"
fi
if [[ "$REQUESTED" == "dpcpp" || "$REQUESTED" == "all" ]]; then
    echo "DPC++ variant:       $DPCPP_VARIANT"
    echo "  export QUANTOM_SYCL_VARIANT=$DPCPP_VARIANT"
fi

echo
echo "Available builds:"
make list-sycl-builds
