#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SITE="${1:?Usage: install-env.sh <site> <torch|jax|metrics> [--update]}"
KIND="${2:?Specify torch, jax, or metrics}"
MODE="${3:-}"
if [[ $# -gt 3 || ( -n "$MODE" && "$MODE" != --update ) ]]; then
    echo "Usage: $0 <site> <torch|jax|metrics> [--update]" >&2
    exit 2
fi
TORCH_VERSION="${TORCH_VERSION:-2.13.0}"
JAX_VERSION="${JAX_VERSION:-0.12.2}"
DPCPP_VERSION="${DPCPP_VERSION:-2026.1.1}"
case "$SITE" in
    pinwheel|instinct|cpu) TARGET=cpu ;;
    mercury|phoenix) TARGET=cuda ;;
    odyssey) TARGET=hip ;;
    aurora) TARGET=xpu ;;
    *) echo "Unknown site: $SITE" >&2; exit 2 ;;
esac

case "$KIND" in
    torch|jax) PREFIX="$ROOT/.envs/$SITE/$KIND" ;;
    metrics) PREFIX="$ROOT/.envs/metrics" ;;
    *) echo "Unknown environment: $KIND" >&2; exit 2 ;;
esac

if [[ "$MODE" == --update ]]; then
    if [[ ! -d "$PREFIX/conda-meta" || -n "${CONDA_LOCK:-}" || -n "${PIP_LOCK:-}" ]]; then
        echo "--update requires an existing environment and cannot be used with lock files." >&2
        exit 2
    fi
elif [[ -e "$PREFIX" ]]; then
    echo "Environment already exists: $PREFIX. Specify --update or use a fresh directory." >&2
    exit 2
fi

mkdir -p "$(dirname "$PREFIX")"
eval "$(micromamba shell hook --shell bash)"
packages=(python=3.12 pip setuptools wheel ninja cmake=3.31 pytest matplotlib)
channels=(-c conda-forge)
if [[ "$KIND" == "torch" ]]; then
    packages+=(
        gcc_linux-64=13 gxx_linux-64=13 gcc=13 gxx=13 sysroot_linux-64=2.28
        make git pkg-config libboost-devel=1.88 'libhwloc=*=*default*'
        libnuma=2.0.18 zlib zstd libxml2-devel libffi pyyaml jinja2
    )
    case "$TARGET" in
        cuda)
            channels=(-c nvidia/label/cuda-12.9.0 -c nvidia/label/cuda-12.9.2 -c conda-forge)
            packages+=(
                cuda-nvcc=12.9.41 cuda-cudart-dev=12.9.37
                cuda-crt-dev_linux-64=12.9.41
                cuda-driver-dev_linux-64=12.9.37
                cuda-cupti-dev=12.9.19 cuda-nvrtc-dev=12.9.41
                cuda-nvtx=12.9.19 cuda-nvml-dev=12.9.40
                cuda-cccl=12.9.27 libcurand-dev=10.3.10.19
            )
            ;;
        hip)
            packages+=(
                hipcc=7.2.4 hip-devel=7.2.4 hip-runtime-amd=7.2.4
                hip-rocm-clang_linux-64=7.2.4 rocm-device-libs=7.2.4
                rocm-core=7.2.4 rocm-cmake=7.2.4
                rocr-runtime=7.2.4 rocm-comgr=7.2.4
            )
            ;;
        xpu) packages+=("dpcpp_impl_linux-64=$DPCPP_VERSION") ;;
    esac
fi
if [[ "$MODE" == --update ]]; then
    micromamba install -y -p "$PREFIX" --override-channels --strict-channel-priority "${channels[@]}" "${packages[@]}"
elif [[ -n "${CONDA_LOCK:-}" ]]; then
    micromamba create -y -p "$PREFIX" --file "$CONDA_LOCK"
else
    micromamba create -y -p "$PREFIX" --override-channels --strict-channel-priority "${channels[@]}" "${packages[@]}"
fi
micromamba activate "$PREFIX"
export PYTHONNOUSERSITE=1

case "$KIND" in
    torch)
        for required in bin/x86_64-conda-linux-gnu-gcc bin/x86_64-conda-linux-gnu-g++ include/numa.h lib/libnuma.so; do
            if [[ ! -e "$CONDA_PREFIX/$required" ]]; then
                echo "Missing Conda dependency: $CONDA_PREFIX/$required" >&2
                exit 2
            fi
        done
        if [[ "$TARGET" == cuda ]]; then
            source "$ROOT/sycl/cuda-includes.sh"
            cuda_include_flags "$CONDA_PREFIX"
        elif [[ "$TARGET" == hip ]]; then
            bash "$ROOT/scripts/check-rocm.sh"
        fi
        case "$TARGET" in
            cpu) INDEX=https://download.pytorch.org/whl/cpu ;;
            cuda) INDEX=https://download.pytorch.org/whl/cu129 ;;
            hip) INDEX=https://download.pytorch.org/whl/rocm7.2 ;;
            xpu) INDEX=https://download.pytorch.org/whl/xpu ;;
        esac
        INDEX="${TORCH_INDEX_URL:-$INDEX}"
        if [[ -n "${PIP_LOCK:-}" ]]; then
            python -m pip install --extra-index-url "$INDEX" -r "$PIP_LOCK"
        elif [[ -n "${TORCH_WHEEL:-}" ]]; then
            python -m pip install --extra-index-url "$INDEX" "$TORCH_WHEEL"
        else
            python -m pip install --index-url "$INDEX" "torch==$TORCH_VERSION"
        fi
        # Keep the Triton distribution selected by PyTorch. Only override with
        # an explicitly selected compatible wheel.
        if [[ -n "${TRITON_WHEEL:-}" ]]; then
            python -m pip install "$TRITON_WHEEL"
        fi
        python -c 'import torch, yaml; print(torch.__version__, torch.version.cuda, torch.version.hip)'
        test -x "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
        test -x "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
        case "$TARGET" in
            cuda) test -x "$CONDA_PREFIX/bin/nvcc" ;;
            hip) test -x "$CONDA_PREFIX/bin/hipcc" ;;
            xpu) test -x "$CONDA_PREFIX/bin/icpx" ;;
        esac
        ;;
    jax)
        case "$TARGET" in
            cpu) SPEC="jax==$JAX_VERSION" ;;
            cuda) SPEC="jax[cuda12]==$JAX_VERSION" ;;
            hip) SPEC="jax[rocm7-device-gfx942]==$JAX_VERSION" ;;
            xpu) SPEC="jax[oneapi]==$JAX_VERSION" ;;
        esac
        INDEX_ARGS=()
        if [[ "$TARGET" == hip ]]; then
            INDEX_ARGS+=(--extra-index-url https://repo.amd.com/rocm/whl-multi-arch/)
        fi
        if [[ -n "${JAX_INDEX_URL:-}" ]]; then
            INDEX_ARGS+=(--extra-index-url "$JAX_INDEX_URL")
        fi
        if [[ -n "${PIP_LOCK:-}" ]]; then
            python -m pip install "${INDEX_ARGS[@]}" -r "$PIP_LOCK"
        else
            python -m pip install "${INDEX_ARGS[@]}" "${JAX_SPEC:-$SPEC}"
        fi
        python -c 'import jax; print(jax.__version__)'
        if [[ "$TARGET" == "hip" ]]; then
            python -c 'import importlib.metadata as m; print(m.version("jax-rocm7-plugin")); print(m.version("jax-rocm7-pjrt"))'
        fi
        ;;
    metrics)
        if [[ -n "${PIP_LOCK:-}" ]]; then
            python -m pip install -r "$PIP_LOCK"
        else
            python -m pip install black==25.11.0 clang-format==20.1.8 libclang==18.1.1
        fi
        ;;
esac

python -m pip check
micromamba list --explicit > "$CONDA_PREFIX/quantom-conda-lock.txt"
python -m pip freeze > "$CONDA_PREFIX/quantom-pip-lock.txt"
printf '%s\n' "SITE=$SITE" "KIND=$KIND" "TARGET=$TARGET" "TORCH_VERSION=$TORCH_VERSION" \
    "JAX_VERSION=$JAX_VERSION" "DPCPP_VERSION=$DPCPP_VERSION" "TORCH_INDEX_URL=${TORCH_INDEX_URL:-${INDEX:-}}" \
    "JAX_SPEC=${JAX_SPEC:-${SPEC:-}}" > "$CONDA_PREFIX/quantom-install.txt"
echo "Environment: $PREFIX"
