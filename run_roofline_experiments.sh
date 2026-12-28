#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SITE="${SITE:?Set SITE to pinwheel, mercury, phoenix, odyssey, or aurora}"
BACKEND="${BACKEND:-torch}"
case "$BACKEND" in
    torch|triton) ;;
    *) echo "Unsupported BACKEND=$BACKEND (expected torch or triton)" >&2; exit 2 ;;
esac
GRID="${GRID:-100}"
WARMUP="${WARMUP:-5}"
ITERS="${ITERS:-3}"
SEED="${SEED:-0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/empirical_roofline}"
OUT="$OUTPUT_ROOT/$SITE"
TORCH_ENV="$ROOT/.envs/$SITE/torch"
TRITON_CPU_ENV="$ROOT/.envs/$SITE/triton-cpu"
export QUANTOM_SITE="$SITE"
export TRITON_HOME="$ROOT/.cache/$SITE/triton"
export TRITON_CACHE_DIR="$TRITON_HOME/cache"

runner=(python)
workload_flags=()
ceiling_flags=()
profiler_flags=()

case "$SITE" in
    pinwheel)
        PLATFORM=cpu
        DEVICE=cpu
        if [[ -x "$HOME/local/perf/usr/bin/perf" ]]; then
            export PATH="$HOME/local/perf/usr/bin:$PATH"
            export LD_LIBRARY_PATH="$HOME/local/perf/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
        CPUSET="$(python - <<'PYCPU'
import os
import subprocess

allowed = os.sched_getaffinity(0)
cores = {}
for line in subprocess.check_output(
    ["lscpu", "-p=CPU,CORE,SOCKET,ONLINE"], text=True
).splitlines():
    if not line or line.startswith("#"):
        continue
    cpu, core, socket, online = line.split(",")
    if online == "Y" and int(cpu) in allowed:
        cores.setdefault((socket, core), []).append(int(cpu))

if len(cores) != 64:
    raise SystemExit(f"Pinwheel: expected 64 available physical cores, found {len(cores)}")
print(",".join(map(str, sorted(min(cpus) for cpus in cores.values()))))
PYCPU
)"
        runner=(taskset -c "$CPUSET" python)
        workload_flags+=(--threads 64)
        ceiling_flags+=(--threads 64)
        export OMP_NUM_THREADS=64 MKL_NUM_THREADS=64
        export OPENBLAS_NUM_THREADS=64 NUMEXPR_NUM_THREADS=64
        export OMP_DYNAMIC=FALSE OMP_PLACES=threads OMP_PROC_BIND=spread
        ;;
    mercury|phoenix)
        PLATFORM=nvidia
        DEVICE=cuda
        export CUDA_HOME="${CONDA_PREFIX:?Activate $TORCH_ENV}" CUDA_PATH="$CONDA_PREFIX"
        ;;
    odyssey)
        PLATFORM=amd
        DEVICE=cuda
        export ROCM_HOME="${CONDA_PREFIX:?Activate $TORCH_ENV}" ROCM_PATH="$CONDA_PREFIX"
        PROFILER_ROOT="${PROFILER_ROOT:-/opt/rocm-7.2.4}"
        export LOITS_ROCPROFV3="$PROFILER_ROOT/bin/rocprofv3"
        if [[ ! -x "$LOITS_ROCPROFV3" ]]; then
            echo "Missing ROCm profiler: $LOITS_ROCPROFV3" >&2
            exit 2
        fi
        if [[ -z "${LOITS_ROCTX:-}" ]]; then
            for lib in "$PROFILER_ROOT"/lib{,64}/librocprofiler-sdk-roctx.so{,.1}; do
                if [[ -f "$lib" ]]; then
                    export LOITS_ROCTX="$lib"
                    break
                fi
            done
        fi
        if [[ ! -f "${LOITS_ROCTX:-}" ]]; then
            echo "Missing matching ROCTx library; set LOITS_ROCTX" >&2
            exit 2
        fi
        ;;
    aurora)
        PLATFORM=intel
        DEVICE=xpu
        export ZE_FLAT_DEVICE_HIERARCHY=FLAT
        export ZE_AFFINITY_MASK="${ZE_AFFINITY_MASK:-0}"
        export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-1}"
        if [[ -n "${ADVISOR_ROOT:-}" ]]; then
            profiler_flags+=(--advisor-root "$ADVISOR_ROOT")
        fi
        ;;
    *)
        echo "Unsupported SITE=$SITE" >&2
        exit 2
        ;;
esac

if [[ "$SITE" == aurora ]]; then
    case ":${LOADEDMODULES:-}:" in
        *:frameworks:*|*:frameworks/*:*) ;;
        *) echo "Load Aurora's frameworks module: module load frameworks" >&2; exit 2 ;;
    esac
elif [[ "$SITE" != pinwheel && ( -z "${CONDA_PREFIX:-}" || ! "$CONDA_PREFIX" -ef "$TORCH_ENV" ) ]]; then
    echo "Activate the site Torch environment: micromamba activate $TORCH_ENV" >&2
    exit 2
fi

"${runner[@]}" - "$SITE" "$DEVICE" <<'PY'
import os
import sys

site, device = sys.argv[1:]
if device == "cpu":
    cpus = os.sched_getaffinity(0)
    if len(cpus) != 64:
        raise SystemExit(f"Pinwheel: expected 64 pinned CPUs, found {len(cpus)}")
    print("CPU affinity:", ",".join(map(str, sorted(cpus))))
    raise SystemExit(0)

import torch

if device == "cuda":
    name = torch.cuda.get_device_name(0)
    if site in ("mercury", "phoenix") and ("H200" not in name or torch.version.hip):
        raise SystemExit(f"{site}: expected H200, found {name}")
    if site == "odyssey" and ("MI300A" not in name or not torch.version.hip):
        raise SystemExit(f"{site}: expected MI300A, found {name}")
    print("Device:", name)
else:
    if torch.xpu.device_count() != 1:
        raise SystemExit("Aurora: expose exactly one PVC tile")
    print("Device:", torch.xpu.get_device_name(0))
PY

workload_runner=("${runner[@]}")
if [[ "$SITE" == pinwheel && "$BACKEND" == triton ]]; then
    workload_runner=(taskset -c "$CPUSET" micromamba run -p "$TRITON_CPU_ENV"
        bash "$ROOT/triton_backend/run-cpu.sh" python)
fi

if [[ "${RESUME:-0}" == 1 ]]; then
    profiler_flags+=(--resume)
elif [[ -e "$OUT/$BACKEND" ]]; then
    echo "Output already exists in $OUT/$BACKEND; use RESUME=1 after a failure or a fresh OUTPUT_ROOT." >&2
    exit 2
fi

echo "$SITE: $BACKEND, 10000000 events, grid=$GRID, warmups=$WARMUP, iterations=$ITERS"
"${workload_runner[@]}" -m empirical_roofline.run \
    --platform "$PLATFORM" \
    --out "$OUT/$BACKEND" \
    "${profiler_flags[@]}" -- \
    --backend "$BACKEND" \
    --events 10000000 \
    --grid "$GRID" \
    --warmup "$WARMUP" \
    --iterations "$ITERS" \
    --seed "$SEED" \
    "${workload_flags[@]}"

if [[ -s "$OUT/ceiling.csv" ]]; then
    echo "Reusing ceiling: $OUT/ceiling.csv"
else
    "${runner[@]}" -m empirical_roofline.ceiling \
        --platform "$PLATFORM" \
        --out "$OUT/ceiling.csv" \
        "${ceiling_flags[@]}"
fi
