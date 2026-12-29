# Empirical LOITS roofline

Run from the repository root in the same built environment and allocation as
the training benchmark. The driver imports the existing LOITS backends; it
does not replace their RNG, compaction, VJP, or implementation.

Each iteration contains one no-gradient forward, one differentiable forward,
and its VJP. The theory tensors are prepared at the initial generator state
(default 0.45, 0.35, 0.35, 0.55, 0.35); other states can be supplied with
`--params`. The output gradient is an array of ones, prepared outside the
measured regions. The problem is fixed during warmup and measurement. The
standalone compiled Torch sampler is used with its full core, not individually
compiled stages. This is an **operator-level** roofline, not a measurement of
the original fused GAN graph. JAX uses its existing dynamic implementation.

All initialization, theory, gradient preparation, compilation warmup, and
non-LOITS work are excluded. The denominator is separately timed synchronous
wall-clock execution of the three LOITS calls, not replay time or the sum of
kernel durations. A timing run and counter runs use the same parameters, seed,
warmup, and iteration count; generated output counts are checked across all
runs. All raw counter files, commands, package versions, environment, measured
regions and counts are retained. Use a new output directory for each case.

## Counter collection

Run the site runner with `BACKEND=triton` to collect the same whole-LOITS
roofline for hand-written Triton. The default backend remains compiled
PyTorch. Results are written to `$OUTPUT_ROOT/$SITE/$BACKEND/`; both
implementations share the existing site-level `ceiling.csv`.

```bash
SITE=pinwheel BACKEND=triton bash run_roofline_experiments.sh
SITE=mercury BACKEND=triton bash run_roofline_experiments.sh
SITE=odyssey BACKEND=triton bash run_roofline_experiments.sh
SITE=aurora BACKEND=triton OUTPUT_ROOT=results/empirical_roofline_gtpin bash run_roofline_experiments.sh
```

Use the same output root, device allocation, grid, seed, warmups and
iterations as the PyTorch run. Pinwheel automatically uses its installed
Triton CPU environment and launcher with the same 64 physical cores.

Use `--events 10000 --iterations 1` for a first pilot before using the default
10^7 events and three iterations. The output directory must not already exist.

Pinwheel (EPYC 7513; exclusive node, perf already installed locally):

```bash
export PATH="$HOME/local/perf/usr/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/local/perf/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"

taskset -c 0-63 python -m empirical_roofline.run --platform cpu \
    --out results/empirical_roofline/pinwheel/torch -- \
    --backend torch --threads 64
```

The four working DRAM channels (2, 3, 4, 5 on each socket) are the ones
validated on Pinwheel, not a universal Zen 3 assumption. Revalidate the
channel population on a different machine before changing the event list.
Counts must not be multiplexed. The FLOP and data-fabric counters are system
wide; use an exclusive allocation. For 128T use the full CPU affinity and
`--threads 128`. For serial C++ the driver pins one thread. Use the installed
Triton CPU environment and its existing launcher if profiling Triton CPU.

Mercury (H200, CUDA module and Nsight Compute):

```bash
python -m empirical_roofline.run --platform nvidia \
    --out results/empirical_roofline/mercury/torch -- --backend torch
```

Odyssey (MI300A, ROCm and rocprofv3):

```bash
python -m empirical_roofline.run --platform amd \
    --out results/empirical_roofline/odyssey/torch -- --backend torch
```

Aurora (one PVC tile, same tile visibility and affinity as the training run):

```bash
module load frameworks
module load pti-gpu
export GTPIN_ROOT="$HOME/local/gtpin"
SITE=aurora bash run_roofline_experiments.sh
```

The PVC runner uses unitrace and GTPin 4.7. It builds a modified copy of
the installed SIMDProf example with maximum thread buckets, verifies a
`2**20`-element Triton FP64 add,
and loads the tool directly before importing PyTorch. The original GTPin
installation is unchanged. Use `RESUME=1` to reuse the unprofiled timing
after a failed collection. An explicitly supplied `ADVISOR_ROOT` selects
the legacy Advisor path instead.
Export `LOITS_CUDART` or `LOITS_ROCTX` to
an absolute shared-library path if the respective GPU library is not visible
to the dynamic loader.

Replace `--backend torch` with cpp, openmp, sycl, triton or jax as supported
by the device. For SYCL, use the existing AdaptiveCpp or DPC++ runtime
environment and set `QUANTOM_SYCL_VARIANT` as in the regular campaign;
use distinct output directories for the two variants. Run JAX in its
separate existing environment. `--eager` is optional for Torch/JAX.
OOM or profiling failures are errors, never zero-valued measurements.

## Counter definitions

- CPU: retired SSE/AVX FP operations (including 2 per FMA), and 64 bytes
  per DRAM transaction from the four active Data Fabric counters per socket.
- H200: predicated-on scalar FP32/FP64 add, multiply, and FMA thread
  instructions (FMA weighted by two); device DRAM read and write bytes.
  Nsight Compute uses application replay with cache flushing disabled.
- MI300A (gfx942): FP32/FP64 VALU add, multiply, FMA and transcendental
  wave instructions, using 64 lanes per wave (an estimate for partially
  active waves). HBM traffic uses the gfx942 weighted 32/64/128-byte
  TCC request formula. ROCTx timestamps select complete dispatches within
  LOITS ranges, including dispatches on other host threads. One counter
  per pass avoids incompatible PMC groups; this can be slow. Raw output
  includes warmup dispatches but aggregation excludes them.
- PVC: unitrace ComputeBasic HBM read/write bytes and GTPin active-lane
  counts for FP32/FP64 add, multiply, and multiply-accumulate instructions
  (two FLOPs per multiply-accumulate). Both passes select the same
  synchronized LOITS regions. Raw reports and build logs are retained.


FLOP definitions are profiler-specific; the CPU hardware event combines
FP precisions. GPU counts measure kernel activity, not CPU-side operations
or DMA. Integer/RNG operations do not contribute to floating-point throughput.
The sampler is predominantly FP64, and no tensor-matrix operations are
included in these counter formulas. Validate the vendor counters with a
known-workload pilot; the parsers reject missing or inconsistent data rather
than treating it as zero. AMD wave slots are not exact active-lane FLOPs.

References for counter definitions / tool control:

- https://docs.nvidia.com/nsight-compute/ProfilingGuide/
- https://github.com/AMD-HPC/rooflineExtractor/blob/main/METRICS_DETAILED.md
- https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/docs-7.2.2/how-to/using-rocprofv3.html
- https://www.intel.com/content/www/us/en/docs/advisor/cookbook/2024-1/use-cli-to-analyze-dpcpp-with-gpu-roofline.html
- https://docs.alcf.anl.gov/aurora/performance-tools/advisor/

## Measured ceilings and plots

Use the same device allocation, affinity, power state, and clock policy as
the LOITS runs. The included microbenchmarks measure sustained FP64 vector
FMA throughput and large-buffer streaming copy bandwidth (useful read/write
bytes). CPU uses GCC/OpenMP/AVX2 FMA and non-temporal stores; NVIDIA and AMD
use Triton, and PVC uses native DPC++/SYCL, with the same block/grid sweeps.
These are measured
achieved calibration rates, not theoretical peaks; check them against device
specifications.

```bash
taskset -c 0-63 python -m empirical_roofline.ceiling --platform cpu \
    --threads 64 --out results/empirical_roofline/pinwheel/ceiling.csv

python -m empirical_roofline.ceiling --platform nvidia \
    --out results/empirical_roofline/mercury/ceiling.csv

python -m empirical_roofline.ceiling --platform amd \
    --out results/empirical_roofline/odyssey/ceiling.csv

python -m empirical_roofline.ceiling --platform intel \
    --out results/empirical_roofline/aurora/ceiling.csv
```

The measured PyTorch and Triton points at 10^7 events and their four
hardware ceilings are included in `empirical_roofline/data/points.csv` and
`empirical_roofline/data/ceilings.csv`. The rows preserve the measured
FLOP counts, memory traffic and timings over three iterations. PVC uses one
tile, and EPYC uses 64 physical cores.

Regenerate the overlay and four-panel plots (PDF and PNG) from these data:

```bash
python -m empirical_roofline.plot
python -m empirical_roofline.plot --layout panels
```

Use `--backend torch` or `--backend triton` to plot just one implementation.
For new measurements, supply the corresponding point and ceiling files:

```bash
python -m empirical_roofline.plot \
    --points results/empirical_roofline/*/*/point.csv \
    --ceilings results/empirical_roofline/*/ceiling.csv \
    --out results/empirical_roofline/roofline.pdf
```

Each point is `sum(FLOP)/sum(bytes)` and `sum(FLOP)/sum(seconds)` over all
three calls and all measured repetitions. Do not average per-kernel ratios.

Parser regression tests (synthetic vendor-format fixtures):

```bash
python -m unittest empirical_roofline.test_counters
```
