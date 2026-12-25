#!/usr/bin/env bash
set -e

# Run from inside an allocated CPU compute node/job.
# By default all logical CPUs visible to the allocation are used, including
# SMT siblings. Override the maximum explicitly with, for example:
#   NTHREADS=64 ./run_cpu_experiments.sh

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SITE="${SITE:?Set SITE explicitly, e.g. SITE=instinct or SITE=pinwheel}"
case "$SITE" in instinct|pinwheel) ;; *) echo "Unsupported CPU site: $SITE" >&2; exit 2 ;; esac
BACKENDS="${BACKENDS:-cpp openmp torch acpp dpcpp triton jax}"
EXPERIMENTS="${EXPERIMENTS:-fixed strong weak}"
TRITON_CPU_ENV="$ROOT/.envs/$SITE/triton-cpu"
JAX_ENV="$ROOT/.envs/$SITE/jax"
export TRITON_HOME="$ROOT/.cache/$SITE/triton"
export TRITON_CACHE_DIR="$TRITON_HOME/cache"
REGIONS="${REGIONS:-1}"
DIAGNOSTICS="${DIAGNOSTICS:-1}"
PLOT="${PLOT:-1}"

enabled() { [[ " $BACKENDS " == *" $1 "* ]]; }
experiment_enabled() { [[ " $EXPERIMENTS " == *" $1 "* ]]; }
GRID="${GRID:-100}"
WARMUP="${WARMUP:-5}"
ITERS="${ITERS:-20}"
SEED="${SEED:-0}"

STRONG_EVENTS="${STRONG_EVENTS:-100000}"
EVENTS_PER_THREAD="${EVENTS_PER_THREAD:-10000}"
read -r -a FIXED_EVENTS <<< "${FIXED_EVENTS:-10000 100000 1000000 10000000}"

ACPP_VARIANT="acpp-${SITE}-cpu"
DPCPP_VARIANT="dpcpp-${SITE}-cpu"

OUTPUT_ROOT="${OUTPUT_ROOT:-results/training}"
PLOTS="${PLOTS:-results/plots/${SITE}}"

command -v taskset >/dev/null 2>&1 || {
    echo "ERROR: taskset is required for CPU scaling affinity." >&2
    exit 2
}
command -v lscpu >/dev/null 2>&1 || {
    echo "ERROR: lscpu is required to identify CPU topology." >&2
    exit 2
}

# Use every logical CPU granted to the job. Order them by SMT layer so scaling
# fills physical cores before adding sibling hardware threads.
mapfile -t LOGICAL_CPUS < <(
    python - <<'PY'
import os
import subprocess

allowed = os.sched_getaffinity(0)
text = subprocess.check_output(
    ["lscpu", "-p=CPU,CORE,SOCKET,ONLINE"], text=True
)
by_core = {}
for line in text.splitlines():
    if not line or line.startswith("#"):
        continue
    cpu_s, core_s, socket_s, online = line.split(",")
    cpu = int(cpu_s)
    if cpu not in allowed or online != "Y":
        continue
    key = (int(socket_s), int(core_s))
    by_core.setdefault(key, []).append(cpu)

cores = sorted(
    (sorted(cpus) for cpus in by_core.values()),
    key=lambda cpus: cpus[0],
)
print(len(cores))
max_siblings = max((len(cpus) for cpus in cores), default=0)
for sibling in range(max_siblings):
    for cpus in cores:
        if sibling < len(cpus):
            print(cpus[sibling])
PY
)

PHYSICAL_THREADS="${LOGICAL_CPUS[0]:-0}"
LOGICAL_CPUS=("${LOGICAL_CPUS[@]:1}")
AVAILABLE_THREADS="${#LOGICAL_CPUS[@]}"
if (( AVAILABLE_THREADS == 0 )); then
    echo "ERROR: no logical CPUs are visible to this process." >&2
    exit 2
fi

NTHREADS="${NTHREADS:-$AVAILABLE_THREADS}"
if ! [[ "$NTHREADS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NTHREADS must be a positive integer." >&2
    exit 2
fi
if (( NTHREADS > AVAILABLE_THREADS )); then
    echo "ERROR: requested NTHREADS=$NTHREADS but only $AVAILABLE_THREADS logical CPUs are visible." >&2
    exit 2
fi

if (( PHYSICAL_THREADS < NTHREADS )); then
    DEFAULT_FIXED_THREADS="$PHYSICAL_THREADS $NTHREADS"
else
    DEFAULT_FIXED_THREADS="$NTHREADS"
fi
read -r -a FIXED_THREAD_COUNTS <<< "${FIXED_THREADS:-$DEFAULT_FIXED_THREADS}"
for t in "${FIXED_THREAD_COUNTS[@]}"; do
    [[ "$t" =~ ^[1-9][0-9]*$ ]] && (( t <= NTHREADS )) || { echo "Invalid FIXED_THREADS=$t" >&2; exit 2; }
done

THREADS=()
t=1
while (( t <= NTHREADS )); do
    THREADS+=("$t")
    t=$((t * 2))
done
if (( THREADS[${#THREADS[@]} - 1] != NTHREADS )); then
    THREADS+=("$NTHREADS")
fi

cpu_list_for_threads() {
    local threads="$1"
    local selected=("${LOGICAL_CPUS[@]:0:threads}")
    local IFS=,
    echo "${selected[*]}"
}

verify_sycl_variant() {
    local variant="$1"
    shift

    if [[ ! -f "sycl/build/$variant/variant.py" || ! -f "sycl/build/$variant/libquantom_loits_sycl.so" ]]; then
        echo "ERROR: SYCL variant '$variant' is not built." >&2
        echo "Build the final CPU SYCL backends before running this script." >&2
        exit 2
    fi

    if ! python - "$variant" "$@" <<'PY'
from pathlib import Path
import sys

variant = sys.argv[1]
expected = tuple(map(int, sys.argv[2:]))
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
        exit 2
    fi
}

# Final CPU launch geometry:
#   AdaptiveCpp: VJP 1x8, compaction 16x4
#   DPC++:       VJP 8x4, compaction 8x4
if enabled acpp; then verify_sycl_variant "$ACPP_VARIANT" 1 8 16 4; fi
if enabled dpcpp; then verify_sycl_variant "$DPCPP_VARIANT" 8 4 8 4; fi

export OMP_PLACES=threads
export OMP_PROC_BIND=spread
export OMP_DYNAMIC=FALSE
export QUANTOM_SITE="$SITE"

mkdir -p "$OUTPUT_ROOT" "$PLOTS"

echo "============================================================"
echo "$SITE CPU scaling study"
echo "Logical CPUs visible:    $AVAILABLE_THREADS"
echo "Maximum threads used:    $NTHREADS"
echo "Scaling points:          ${THREADS[*]}"
echo "Strong workload:         $STRONG_EVENTS events"
echo "Weak workload:           $EVENTS_PER_THREAD events/thread"
echo "AdaptiveCpp:             $ACPP_VARIANT"
echo "DPC++:                   $DPCPP_VARIANT"
echo "============================================================"

echo
echo "Building C++ and OpenMP backends"
if enabled cpp; then make build-cpp; fi
if enabled openmp; then make build-openmp; fi

run_benchmark() {
    local backend="$1"
    local events="$2"
    local threads="$3"
    local experiment="$4"
    local variant="${5:-}"
    local mode="${6:-compiled}"
    local cpus
    cpus="$(cpu_list_for_threads "$threads")"

    echo
    echo "------------------------------------------------------------"
    if [[ -n "$variant" ]]; then
        echo "experiment=$experiment backend=$backend variant=$variant events=$events threads=$threads cpus=$cpus"
    else
        echo "experiment=$experiment backend=$backend events=$events threads=$threads cpus=$cpus"
    fi
    echo "------------------------------------------------------------"

    local env_args=(
        "OMP_NUM_THREADS=$threads"
        "MKL_NUM_THREADS=$threads"
        "OPENBLAS_NUM_THREADS=$threads"
        "NUMEXPR_NUM_THREADS=$threads"
        "QUANTOM_CPU_THREADS=$threads"
        "QUANTOM_SITE=$SITE"
    )

    if [[ "$variant" == "$ACPP_VARIANT" ]]; then
        env_args+=(
            "QUANTOM_SYCL_VARIANT=$variant"
            "ACPP_VISIBILITY_MASK=omp"
        )
    elif [[ "$variant" == "$DPCPP_VARIANT" ]]; then
        env_args+=(
            "QUANTOM_SYCL_VARIANT=$variant"
            "ONEAPI_DEVICE_SELECTOR=native_cpu:cpu"
            "SYCL_NATIVE_CPU_HOST_THREADS=$threads"
        )
    fi

    local flags=()
    local runner=(python benchmark_training.py --backend "$backend")
    if [[ "$backend" == "triton" ]]; then
        runner=(micromamba run -p "$TRITON_CPU_ENV" bash -c
            'export TRITON_HOME="$CONDA_PREFIX/.triton" TRITON_CACHE_DIR="$CONDA_PREFIX/.triton/cache" TRITON_DEFAULT_BACKEND=cpu; exec python "$@"'
            _ benchmark_training.py --backend triton)
    elif [[ "$backend" == "jax" ]]; then
        runner=(micromamba run -p "$JAX_ENV" python benchmark_training.py --backend jax)
    fi
    if [[ "$mode" == "eager" ]]; then flags+=(--no-compile); fi
    if [[ "$experiment" == "fixed" ]]; then
        if [[ "$REGIONS" == "1" && "$backend" != "jax" && "$mode" != "eager" ]]; then
            flags+=(--regions)
        fi
        if [[ "$DIAGNOSTICS" == "1" && ( "$backend" == "torch" || "$backend" == "jax" ) ]]; then
            flags+=(--diagnostics)
        fi
    fi

    taskset -c "$cpus" env "${env_args[@]}" PYTHONNOUSERSITE=1 \
        "${runner[@]}" --device cpu --events "$events" --grid-size "$GRID" \
        --warmup "$WARMUP" --iterations "$ITERS" --seed "$SEED" --site "$SITE" \
        --experiment "$experiment" --output "$OUTPUT_ROOT" "${flags[@]}"

}

run_parallel_backends() {
    local events="$1"
    local threads="$2"
    local experiment="$3"

    if enabled openmp; then run_benchmark openmp "$events" "$threads" "$experiment"; fi
    if enabled torch; then run_benchmark torch "$events" "$threads" "$experiment"; fi
    if enabled acpp; then run_benchmark sycl "$events" "$threads" "$experiment" "$ACPP_VARIANT"; fi
    if enabled dpcpp; then run_benchmark sycl "$events" "$threads" "$experiment" "$DPCPP_VARIANT"; fi
    if enabled triton; then run_benchmark triton "$events" "$threads" "$experiment"; fi
    if enabled jax; then run_benchmark jax "$events" "$threads" "$experiment"; fi
    if [[ "$experiment" == "fixed" ]]; then
        if enabled torch; then run_benchmark torch "$events" "$threads" "$experiment" "" eager; fi
        if enabled jax; then run_benchmark jax "$events" "$threads" "$experiment" "" eager; fi
    fi
}

if experiment_enabled fixed; then
    for events in "${FIXED_EVENTS[@]}"; do
        if enabled cpp; then run_benchmark cpp "$events" 1 fixed; fi
        for threads in "${FIXED_THREAD_COUNTS[@]}"; do
            run_parallel_backends "$events" "$threads" fixed
        done
    done
fi

if experiment_enabled strong; then
    if enabled cpp; then run_benchmark cpp "$STRONG_EVENTS" 1 strong; fi
    for threads in "${THREADS[@]}"; do
        run_parallel_backends "$STRONG_EVENTS" "$threads" strong
    done
fi

if experiment_enabled weak; then
    for threads in "${THREADS[@]}"; do
        events=$((threads * EVENTS_PER_THREAD))
        run_parallel_backends "$events" "$threads" weak
    done
fi

if [[ "$PLOT" == "1" ]]; then
    python - "$OUTPUT_ROOT" "$PLOTS" "$SITE" "${FIXED_THREAD_COUNTS[@]}" <<'PYTHON'
import sys
from plotting.plot_ss import generate as strong
from plotting.plot_ws import generate as weak
from plotting.plot_fixed_resource import generate as fixed
root, plots, site, *threads = sys.argv[1:]
strong(root, f"{plots}/strong.png", site=site)
weak(root, f"{plots}/weak.png", site=site)
fixed([root], f"{plots}/fixed.png", cpu=True, site=site)
for count in threads:
    fixed([root], f"{plots}/fixed_t{count}.png", cpu=True, site=site, threads=count)
PYTHON
fi

echo
echo "Done."
echo "Results: $OUTPUT_ROOT/$SITE/{fixed,strong,weak}/"
echo "Plots:   $PLOTS/"
