#!/usr/bin/env bash
set -e

cd "$(dirname "${BASH_SOURCE[0]}")/.."
SITE="${SITE:-mercury}"
case "$SITE" in
    mercury|phoenix) ;;
    *) echo "Set SITE=mercury or SITE=phoenix." >&2; exit 2 ;;
esac

if [[ -z "${CONDA_PREFIX:-}" ]]; then
    echo "Activate the site Torch environment first." >&2
    exit 2
fi

export QUANTOM_SITE="$SITE"
export CUDA_PATH="$CONDA_PREFIX" CUDA_HOME="$CONDA_PREFIX"
OUTPUT="${OUTPUT_ROOT:-results/diagnostics/h200-usm}"
WARMUP="${WARMUP:-5}"
ITERS="${ITERS:-20}"
mkdir -p "$OUTPUT"

QUANTOM_SYCL_USM_DIAGNOSTICS=1 bash sycl/setup-cluster-sycl.sh "$SITE" build all

for backend in dpcpp acpp; do
    for events in 10000 10000000; do
        (
            unset ONEAPI_DEVICE_SELECTOR ACPP_VISIBILITY_MASK
            export QUANTOM_SYCL_VARIANT="$backend-$SITE-h200-usm-diag"
            if [[ "$backend" == dpcpp ]]; then
                export ONEAPI_DEVICE_SELECTOR=cuda:gpu
            else
                export ACPP_VISIBILITY_MASK=cuda
            fi
            python benchmark_training.py --backend sycl --device cuda \
                --events "$events" --grid-size 100 --seed 0 \
                --warmup "$WARMUP" --iterations "$ITERS" \
                --site "$SITE" --experiment fixed --output "$OUTPUT/profiles" \
                --phase regions
        ) > "$OUTPUT/${backend}_e${events}.log" 2>&1 || {
            cat "$OUTPUT/${backend}_e${events}.log" >&2
            exit 1
        }
        log="$OUTPUT/${backend}_e${events}.log"
        expected=$((1 + 2 * (WARMUP + ITERS)))
        for region in allocation compaction; do
            actual=$(grep -c "^QUANTOM_USM,$region," "$log" || true)
            if [[ "$actual" != "$expected" ]]; then
                echo "$log: $region: expected $expected calls, got $actual" >&2
                exit 1
            fi
        done
    done
done

python - "$OUTPUT" "$WARMUP" "$ITERS" <<'PY'
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

root, warmup, iterations = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
with (root / "summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["backend", "events", "region", "operation",
                     "mean_ms_per_iteration", "std_ms_per_iteration"])
    for backend in ("dpcpp", "acpp"):
        for events in (10000, 10000000):
            path = root / f"{backend}_e{events}.log"
            calls = defaultdict(list)
            for line in path.read_text().splitlines():
                if line.startswith("QUANTOM_USM,"):
                    _, region, *values = line.split(",")
                    calls[region].append(dict(zip(values[::2], map(float, values[1::2]))))
            for region in ("allocation", "compaction"):
                samples = calls[region]
                expected = 1 + 2 * (warmup + iterations)
                if len(samples) != expected:
                    raise RuntimeError(f"{path}: {region}: expected {expected} calls, got {len(samples)}")
                samples = samples[-2 * iterations:]
                for name in (*samples[0], "total"):
                    values = [sum(row.values()) if name == "total" else row[name] for row in samples]
                    pairs = [sum(values[i:i+2]) for i in range(0, len(values), 2)]
                    writer.writerow([backend, events, region, name, st.mean(pairs),
                                     st.stdev(pairs) if len(pairs) > 1 else 0])
print(root / "summary.csv")
PY
