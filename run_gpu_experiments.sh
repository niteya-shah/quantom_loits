#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

HOST="$(hostname -s)"
SITE="${SITE:?Set SITE to mercury, phoenix, odyssey, or aurora}"

case "$SITE" in
    odyssey)
        DEVICE=cuda; GPU_NAME="AMD MI300A"; TARGET=mi300a; SYCL_BACKEND=hip
        ;;
    mercury|phoenix)
        DEVICE=cuda; GPU_NAME="NVIDIA H200"; TARGET=h200; SYCL_BACKEND=cuda
        ;;
    aurora)
        DEVICE=xpu; GPU_NAME="Intel PVC"; TARGET=pvc; SYCL_BACKEND=level_zero
        export ZE_FLAT_DEVICE_HIERARCHY=FLAT
        export ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK:-0}"
        ;;
    *) echo "Unsupported SITE=$SITE" >&2; exit 2 ;;
esac

if [[ "$SITE" == "aurora" ]]; then
    BACKENDS="${BACKENDS:-torch dpcpp triton jax}"
else
    BACKENDS="${BACKENDS:-torch acpp dpcpp triton jax}"
fi
TORCH_ENV="$ROOT/.envs/$SITE/torch"
if [[ "$SITE" == aurora ]]; then
    case ":${LOADEDMODULES:-}:" in
        *:frameworks:*|*:frameworks/*:*) ;;
        *) echo "Load Aurora's frameworks module: module load frameworks" >&2; exit 2 ;;
    esac
elif [[ -z "${CONDA_PREFIX:-}" || ! "$CONDA_PREFIX" -ef "$TORCH_ENV" ]]; then
    echo "Activate the site Torch environment: micromamba activate $TORCH_ENV" >&2
    exit 2
fi
case "$SITE" in
    mercury|phoenix) export CUDA_HOME="$CONDA_PREFIX" CUDA_PATH="$CONDA_PREFIX" ;;
    odyssey) export ROCM_HOME="$CONDA_PREFIX" ROCM_PATH="$CONDA_PREFIX" ;;
esac
JAX_ENV="$ROOT/.envs/$SITE/jax"
if [[ "$SITE" == aurora ]]; then JAX_ENV="$ROOT/.envs/aurora/frameworks"; fi
export TRITON_HOME="$ROOT/.cache/$SITE/triton"
export TRITON_CACHE_DIR="$TRITON_HOME/cache"
DIAGNOSTICS="${DIAGNOSTICS:-1}"
PLOT="${PLOT:-0}"
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export XLA_PYTHON_CLIENT_ALLOCATOR=default
export XLA_PYTHON_CLIENT_PREALLOCATE=true
export XLA_CLIENT_MEM_FRACTION=0.99

enabled() { [[ " $BACKENDS " == *" $1 "* ]]; }

SYCL_VARIANTS=()
if enabled acpp; then
    if [[ "$SITE" == "aurora" ]]; then
        echo "AdaptiveCpp is not supported on Aurora." >&2
        exit 2
    fi
    SYCL_VARIANTS+=("acpp-$SITE-$TARGET")
fi
if enabled dpcpp; then SYCL_VARIANTS+=("dpcpp-$SITE-$TARGET"); fi

GRID="${GRID:-100}"
WARMUP="${WARMUP:-5}"
ITERS="${ITERS:-20}"
SEED="${SEED:-0}"
REGIONS="${REGIONS:-1}"
CHARACTERIZE="${CHARACTERIZE:-$REGIONS}"
INDUCTOR="${INDUCTOR:-$DIAGNOSTICS}"
STATUS_ONLY="${STATUS_ONLY:-0}"
resume_flags=()
if [[ "${RESUME:-1}" == 1 ]]; then resume_flags+=(--resume); fi
if [[ "${RETRY_OOM:-0}" == 1 ]]; then resume_flags+=(--retry-oom); fi
if [[ "$STATUS_ONLY" == 1 ]]; then resume_flags+=(--status-only); fi
read -r -a FIXED_EVENTS <<< "${FIXED_EVENTS:-10000 100000 1000000 10000000}"
INDUCTOR_EVENTS="${INDUCTOR_EVENTS:-${FIXED_EVENTS[-1]}}"

OUTPUT_ROOT="${OUTPUT_ROOT:-results/training}"
if [[ "$OUTPUT_ROOT" == results/training ]]; then
    WORKLOAD_ROOT="${WORKLOAD_ROOT:-results/workload}"
    INDUCTOR_ROOT="${INDUCTOR_ROOT:-results/inductor_inspection}"
else
    WORKLOAD_ROOT="${WORKLOAD_ROOT:-$OUTPUT_ROOT/workload}"
    INDUCTOR_ROOT="${INDUCTOR_ROOT:-$OUTPUT_ROOT/inductor_inspection}"
fi
SITE_PLOTS="${SITE_PLOTS:-results/plots/${SITE}}"
GPU_PLOTS="${GPU_PLOTS:-results/plots/gpu}"

verify_sycl_variant() {
    local variant="$1"

    if [[ ! -f "sycl/build/$variant/variant.py" || ! -f "sycl/build/$variant/libquantom_loits_sycl.so" ]]; then
        echo "ERROR: SYCL variant '$variant' is not built." >&2
        echo "Build the required GPU SYCL backend before running this script." >&2
        return 2
    fi

    if ! python - "$variant" <<'PY'
from pathlib import Path
import sys

variant = sys.argv[1]
expected = (64, 2, 64, 2)
namespace = {}
exec((Path("sycl/build") / variant / "variant.py").read_text(), namespace)
metadata = namespace["METADATA"]
keys = (
    "vjp_team_size",
    "vjp_items_per_lane",
    "compact_team_size",
    "compact_items_per_lane",
)
actual = tuple(int(metadata.get(key, -1)) for key in keys)
if metadata.get("rng_dtype") != "float64":
    raise SystemExit(f"{variant}: rebuild for FP64 RNG")
if actual != expected:
    raise SystemExit(
        f"{variant}: stale/non-final launch geometry {actual}; expected {expected}"
    )
PY
    then
        echo "ERROR: rebuild '$variant' with the finalized SYCL build scripts." >&2
        return 2
    fi
}

if [[ "$STATUS_ONLY" != 1 ]] && { enabled torch || enabled triton || enabled acpp || enabled dpcpp || enabled openmp; }; then
    python - "$SITE" "$DEVICE" <<'PYTHON'
import sys
import torch

site, device = sys.argv[1:]
if device == "cuda":
    name = torch.cuda.get_device_name(0)
    if site in ("mercury", "phoenix") and ("H200" not in name or torch.version.hip):
        raise SystemExit(f"{site}: expected H200, found {name}")
    if site == "odyssey" and ("MI300A" not in name or not torch.version.hip):
        raise SystemExit(f"{site}: expected MI300A, found {name}")
else:
    if torch.xpu.device_count() != 1:
        raise SystemExit("Aurora: expose exactly one PVC tile with ZE_FLAT_DEVICE_HIERARCHY=FLAT and ZE_AFFINITY_MASK")
    name = torch.xpu.get_device_name(0)
print("Device:", name)
PYTHON
fi

if enabled openmp && [[ "$STATUS_ONLY" != 1 ]]; then
    if [[ "$SITE" == aurora ]]; then
        echo "OpenMP offload on PVC is not yet enabled." >&2
        exit 2
    fi
    (
        source "$ROOT/openmp/offload-env.sh"
        openmp_offload_environment "$SITE" || exit 2
        if [[ "$SITE" == mercury || "$SITE" == phoenix ]]; then
            openmp_cuda_verify_runtime "$ROOT/openmp/build/offload-$SITE/libquantom_loits_openmp.so" || exit 2
        fi
        QUANTOM_SITE="$SITE" python -c 'from openmp.backend import prepare_extension; prepare_extension("cuda"); print("OpenMP/PyTorch GPU interop: PASS")'
    )
fi

if [[ "$STATUS_ONLY" != 1 ]]; then mkdir -p "$OUTPUT_ROOT" "$SITE_PLOTS" "$GPU_PLOTS"; fi

echo "============================================================"
echo "$SITE GPU experimental campaign"
echo "Host:             $HOST"
echo "GPU:              $GPU_NAME"
echo "Torch device:     $DEVICE"
echo "Event counts:     ${FIXED_EVENTS[*]}"
echo "Grid:             $GRID"
echo "Warmups:          $WARMUP"
echo "Iterations:       $ITERS"
echo "Seed:             $SEED"
echo "Region profiling: $REGIONS"
if [[ "$SITE" == "aurora" ]]; then
    echo "ZE hierarchy:     $ZE_FLAT_DEVICE_HIERARCHY"
fi
echo "SYCL variants:    ${SYCL_VARIANTS[*]}"
echo "============================================================"

run_benchmark() {
    local backend="$1"
    local events="$2"
    local variant="${3:-}"
    local mode="${4:-compiled}"
    local flags=("${resume_flags[@]}")
    local runner=(python benchmark_training.py --backend "$backend")
    if [[ "$backend" == "jax" ]]; then
        if [[ "$SITE" == aurora ]]; then
            runner=(env "LD_LIBRARY_PATH=$JAX_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                "$JAX_ENV/bin/python" benchmark_training.py --backend jax)
        else
            runner=(env -u CUDA_HOME -u CUDA_PATH -u ROCM_HOME -u ROCM_PATH micromamba run -p "$JAX_ENV" python benchmark_training.py --backend jax)
        fi
    fi
    if [[ "$mode" == "eager" ]]; then flags+=(--no-compile); fi
    if [[ "$REGIONS" == "1" && "$backend" != "jax" && "$mode" != "eager" ]]; then flags+=(--regions); fi
    if [[ "$DIAGNOSTICS" == "1" && ( "$backend" == "torch" || "$backend" == "jax" ) ]]; then flags+=(--diagnostics); fi

    echo
    echo "------------------------------------------------------------"
    if [[ -n "$variant" ]]; then
        echo "backend=$backend variant=$variant events=$events"
    else
        echo "backend=$backend events=$events"
    fi
    echo "------------------------------------------------------------"

    (
        export QUANTOM_SITE="$SITE"
        if [[ "$backend" == openmp ]]; then
            source "$ROOT/openmp/offload-env.sh"
            openmp_offload_environment "$SITE" || exit 2
        fi
        if [[ -n "$variant" ]]; then
            export QUANTOM_SYCL_VARIANT="$variant"
            if [[ "$variant" == acpp-* ]]; then
                export ACPP_VISIBILITY_MASK="$SYCL_BACKEND"
            elif [[ "$variant" == dpcpp-* ]]; then
                export ONEAPI_DEVICE_SELECTOR="$SYCL_BACKEND:gpu"
            fi
        else
            unset QUANTOM_SYCL_VARIANT || true
        fi

        "${runner[@]}" \
            --device "$DEVICE" \
            --events "$events" \
            --grid-size "$GRID" \
            --warmup "$WARMUP" \
            --iterations "$ITERS" \
            --seed "$SEED" \
            --site "$SITE" \
            --experiment fixed \
            --output "$OUTPUT_ROOT" \
            "${flags[@]}"
    )
}

failures=0
attempt() {
    if ! "$@"; then
        echo "FAILED: $*" >&2
        failures=$((failures + 1))
    fi
}

if [[ "$STATUS_ONLY" != 1 ]]; then
    valid_variants=()
    for variant in "${SYCL_VARIANTS[@]}"; do
        if verify_sycl_variant "$variant"; then
            valid_variants+=("$variant")
        else
            failures=$((failures + 1))
        fi
    done
    SYCL_VARIANTS=("${valid_variants[@]}")
fi

for events in "${FIXED_EVENTS[@]}"; do
    if enabled torch; then
        attempt run_benchmark torch "$events"
        attempt run_benchmark torch "$events" "" eager
    fi
    if enabled triton; then attempt run_benchmark triton "$events"; fi
    if enabled openmp; then attempt run_benchmark openmp "$events"; fi
    if enabled jax; then
        attempt run_benchmark jax "$events"
        attempt run_benchmark jax "$events" "" eager
    fi
    for variant in "${SYCL_VARIANTS[@]}"; do
        attempt run_benchmark sycl "$events" "$variant"
    done
done

if enabled torch && [[ "$CHARACTERIZE" == 1 ]]; then
    for events in "${FIXED_EVENTS[@]}"; do
        attempt python characterize_loits.py --site "$SITE" --device "$DEVICE" \
            --events "$events" --grid-size "$GRID" --warmup "$WARMUP" --iterations "$ITERS" \
            --seed "$SEED" --output "$WORKLOAD_ROOT" "${resume_flags[@]}"
    done
fi

if enabled torch && [[ "$INDUCTOR" == 1 ]]; then
    attempt python benchmark_training.py --backend torch --site "$SITE" --device "$DEVICE" \
        --events "$INDUCTOR_EVENTS" --grid-size "$GRID" --warmup 2 --iterations 2 \
        --seed "$SEED" --output "$INDUCTOR_ROOT" --inductor-inspection "${resume_flags[@]}"
fi

if [[ "$STATUS_ONLY" == 1 ]]; then exit "$((failures != 0))"; fi

if [[ "$PLOT" == "1" ]]; then
    echo
    echo "============================================================"
    echo "Generate GPU fixed-resource plots"
    echo "============================================================"

    attempt python - <<PY
from plotting.plot_fixed_resource import generate

generate(
    ["$OUTPUT_ROOT"],
    "$SITE_PLOTS/fixed.png",
    cpu=False,
    site="$SITE",
)

# The filesystem is shared across sites, so refresh the aggregate GPU plot from
# whatever complete GPU datasets are currently present.
generate(
    ["$OUTPUT_ROOT"],
    "$GPU_PLOTS/fixed.png",
    cpu=False,
)
PY
fi

echo
echo "Campaign finished: $failures unexpected failure(s)."
echo "Results: $OUTPUT_ROOT/$SITE/fixed/"
if [[ "$PLOT" == "1" ]]; then
    echo "Plot:    $SITE_PLOTS/fixed.png"
    echo "GPU plot:$GPU_PLOTS/fixed.png"
fi

exit "$((failures != 0))"
