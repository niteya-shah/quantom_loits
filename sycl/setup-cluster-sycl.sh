#!/usr/bin/env bash
set -e


modules_host() {
    module load gcc/13.2 cmake/3.31.1 boost/1.75 hwloc/2.4.0
}

load_modules() {
    [[ "${SKIP_SITE_MODULES:-0}" != "1" ]] || return 0
    if [[ "$SITE" == "aurora" ]]; then
        module load frameworks
        return
    fi
    modules_host || {
        echo "Host module loading failed; load the modules manually and use SKIP_SITE_MODULES=1." >&2
        exit 2
    }
    case "$SITE" in
        mercury|phoenix) module load cuda/12.9 ;;
        odyssey) module load rocm/7.2.4 ;;
    esac
}

usage() {
    echo "usage: $0 oregon fetch [all|acpp|dpcpp]" >&2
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
    oregon:fetch|instinct:install|pinwheel:install|mercury:install|phoenix:install|odyssey:install|instinct:build|pinwheel:build|mercury:build|phoenix:build|odyssey:build|aurora:build) ;;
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

SHARED_ROOT="$TOOLCHAIN_ROOT/oregon"
mkdir -p "$SHARED_ROOT"

LLVM_PREFIX="$SHARED_ROOT/llvm-$LLVM_REF"
ACPP_PREFIX="$SHARED_ROOT/$GPU_BACKEND/adaptivecpp-$ACPP_REF-llvm-$LLVM_REF"
DPCPP_PREFIX="$SHARED_ROOT/$GPU_BACKEND/dpcpp-$DPCPP_REF"

export LLVM_WORKDIR="$TOOLCHAIN_WORK_ROOT/oregon/llvm-$LLVM_REF"
export ACPP_WORKDIR="$TOOLCHAIN_WORK_ROOT/oregon/$GPU_BACKEND/acpp-$ACPP_REF-llvm-$LLVM_REF"
export DPCPP_WORKDIR="$TOOLCHAIN_WORK_ROOT/oregon/$GPU_BACKEND/dpcpp-$DPCPP_REF"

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
            echo "ERROR: set CUDA_PATH to the installed CUDA toolkit." >&2
            exit 2
        }
    fi
    if [[ "$GPU_BACKEND" == "hip" ]]; then
        if [[ -z "${ROCM_PATH:-}" ]]; then
            if [[ -n "${ROCM_HOME:-}" ]]; then
                export ROCM_PATH="$ROCM_HOME"
            elif command -v hipcc >/dev/null 2>&1; then
                export ROCM_PATH="$(cd "$(dirname "$(readlink -f "$(command -v hipcc)")")/.." && pwd)"
            fi
        fi
        [[ -n "${ROCM_PATH:-}" && -d "$ROCM_PATH" ]] || {
            echo "ERROR: set ROCM_PATH to the installed ROCm toolkit." >&2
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
    ./sycl/fetch-source.sh https://github.com/llvm/llvm-project.git "$LLVM_SOURCE_DIR" "$LLVM_REF"
    ./sycl/fetch-source.sh https://github.com/AdaptiveCpp/AdaptiveCpp.git "$ACPP_SOURCE_DIR" "$ACPP_REF"
    [[ "$(git -C "$LLVM_SOURCE_DIR" rev-parse HEAD)" == "$LLVM_REF" ]]
    [[ "$(git -C "$ACPP_SOURCE_DIR" rev-parse HEAD)" == "$ACPP_REF" ]]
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

llvm_ready() {
    [[ -x "$LLVM_PREFIX/bin/clang++" && -x "$LLVM_PREFIX/bin/llvm-config" &&
       -f "$LLVM_PREFIX/quantom-llvm-info.txt" ]] &&
        grep -Fxq "commit=$LLVM_REF" "$LLVM_PREFIX/quantom-llvm-info.txt" &&
        grep -Fxq "requested_targets=$LLVM_TARGETS" "$LLVM_PREFIX/quantom-llvm-info.txt"
}

acpp_ready() {
    llvm_ready && [[ -x "$ACPP_PREFIX/bin/acpp" && -f "$ACPP_PREFIX/quantom-acpp-info.txt" ]] &&
        grep -Fxq "adaptivecpp_commit=$ACPP_REF" "$ACPP_PREFIX/quantom-acpp-info.txt" &&
        grep -Fxq "llvm_prefix=$LLVM_PREFIX" "$ACPP_PREFIX/quantom-acpp-info.txt" &&
        grep -Fxq "target=$GPU_BACKEND" "$ACPP_PREFIX/quantom-acpp-info.txt"
}

dpcpp_ready() {
    [[ -x "$DPCPP_PREFIX/bin/clang++" && -d "$DPCPP_PREFIX/lib" &&
       -f "$DPCPP_PREFIX/quantom-dpcpp-info.txt" ]] &&
        grep -Fxq "commit=$DPCPP_REF" "$DPCPP_PREFIX/quantom-dpcpp-info.txt" &&
        grep -Fxq "targets=$DPCPP_TARGETS" "$DPCPP_PREFIX/quantom-dpcpp-info.txt"
}

install_llvm_for_acpp() {
    if llvm_ready; then
        echo "Reusing LLVM: $LLVM_PREFIX"
        return
    fi
    require_source "$LLVM_SOURCE_DIR" "$LLVM_REF"
    LLVM_JOBS="$JOBS" ./sycl/install-llvm.sh "$LLVM_PREFIX" "$LLVM_TARGETS" "$LLVM_VERSION"
    llvm_ready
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
            echo "ERROR: Aurora DPC++ compiler not found; update modules_aurora()." >&2
            exit 127
        fi
        make build-sycl-dpcpp \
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
    if [[ "$REQUESTED" != "dpcpp" ]]; then fetch_acpp_sources; fi
    if [[ "$REQUESTED" != "acpp" ]]; then fetch_dpcpp_source; fi
    echo "Source download complete. Run $0 <site> install $REQUESTED on each target."
    exit 0
fi

load_modules
if [[ "$SITE" != "aurora" ]]; then
    configure_host_gcc
    resolve_vendor_paths
fi
print_config

if [[ "$ACTION" == "install" ]]; then
    # Serialize shared builds across Oregon nodes.
    exec 9>"$SHARED_ROOT/.install.lock"
    flock 9
    if [[ "$REQUESTED" != "dpcpp" ]]; then
        install_llvm_for_acpp
        install_acpp
    fi
    if [[ "$REQUESTED" != "acpp" ]]; then
        install_dpcpp
    fi
    echo "Shared $GPU_BACKEND toolchains ready: $SHARED_ROOT/$GPU_BACKEND"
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

if [[ "$REQUESTED" != "dpcpp" ]]; then build_acpp_backend; fi
if [[ "$REQUESTED" != "acpp" ]]; then build_dpcpp_backend; fi

echo "Available builds:"
make list-sycl-builds
