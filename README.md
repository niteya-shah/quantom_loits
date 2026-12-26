# QuantOm LOITS

Differentiable FP64 LOITS sampling in an evolving GAN training loop. CPU
backends: PyTorch, C++, OpenMP, AdaptiveCpp, DPC++, Triton CPU and JAX.
GPU backends: PyTorch, AdaptiveCpp, DPC++, Triton and JAX (where supported).

## 1. Fresh installation

Run all commands from the repository root, using micromamba without cluster
modules. Install on a network-enabled node and run benchmarks in an
allocated compute job. GPU drivers remain site-provided. Python environments are
isolated in `.envs/<site>/`; compiler sources and builds are in
`.toolchains/`. These directories, compiler caches in `.cache/`, and `results/` are Git-ignored.

Pin the compiler sources **once**, before building on any site:

```bash
bash scripts/pin-toolchains.sh
```

This resolves LLVM 20.1.8, AdaptiveCpp v25.10.0, the Intel LLVM SYCL branch
and Triton CPU HEAD to exact commits in `toolchains.lock`. Use the same lock
on all machines. If choosing a specific DPC++ or Triton CPU commit, set
`DPCPP_REF` or `TRITON_CPU_REF` when generating the lock. The selected
commits must pass the correctness tests before the campaign. Commit the lock
with the source.

The installers default to Torch 2.13.0 and JAX 0.12.2, with GCC 13, a glibc 2.28 sysroot,
and native development dependencies (including libnuma) in each Torch environment. CUDA 12.9
and ROCm 7.2.4 development packages are installed only on the corresponding
GPU sites. The CUDA environment installs the pinned compiler, runtime and
development components rather than the full toolkit metapackage (which pulls
in OpenCL). Aurora instead uses the site frameworks module and system DPC++.
For existing Oregon environments, run
`bash scripts/install-env.sh "$SITE" torch --update` to install the same
declared dependencies and refresh the recorded locks. Use `TORCH_VERSION`, `JAX_VERSION`,
`TORCH_INDEX_URL`, `TORCH_WHEEL`, `TRITON_WHEEL`, `JAX_SPEC` and
`JAX_INDEX_URL` to select supported, exact platform builds where needed.
Each environment records its package manifests. To reproduce an installation,
supply its `CONDA_LOCK` and `PIP_LOCK` to the main installer in a new
checkout.

### Shared Oregon SYCL sources and compiler installations

Fetch pinned sources once:

```bash
bash sycl/setup-cluster-sycl.sh oregon fetch all
```

LLVM is built once with CPU, NVPTX and AMDGPU targets, without requiring
CUDA or ROCm. Its standalone build disables optional XML, editline,
compression and libpfm support to avoid host-specific library dependencies.
The build profile is checked before reusing a toolchain. AdaptiveCpp and DPC++ are built once per backend (CPU, CUDA,
HIP) under `.toolchains/oregon/conda/<backend>/`, using only the relevant
SDK from the active Torch environment.
Instinct and Pinwheel share CPU toolchains; Mercury and Phoenix share CUDA
toolchains. DPC++ keeps Conda host compiler flags separate from its SPIR-V and
GPU runtime builds, and validates the SPIR-V builtins bitcode before deploying
the toolchain. Use the same absolute shared `TOOLCHAIN_ROOT` on each system.
The `install` step reuses completed toolchains only if their compiler
executables run on the current host. New installations use a host-glibc
subdirectory; incompatible cached binaries are rebuilt there without touching
existing installations. The `build` step compiles only LOITS and its PyTorch
bindings. Pinned source downloads remain shared.

### CPU: Instinct or Pinwheel

```bash
export SITE=instinct

bash scripts/install-env.sh "$SITE" torch
bash scripts/install-env.sh "$SITE" jax
bash triton_backend/install-cpu.sh "$SITE"

micromamba activate "$PWD/.envs/$SITE/torch"
JOBS=32 bash sycl/setup-cluster-sycl.sh "$SITE" install all
bash sycl/setup-cluster-sycl.sh "$SITE" build all
```

Use `SITE=pinwheel` if that is the CPU system. Triton CPU is installed in a
separate environment and uses the pinned fork with its own compiler cache.

### NVIDIA H200: Mercury or Phoenix

```bash
export SITE=mercury

bash scripts/install-env.sh "$SITE" torch
bash scripts/install-env.sh "$SITE" jax

micromamba activate "$PWD/.envs/$SITE/torch"
JOBS=32 bash sycl/setup-cluster-sycl.sh "$SITE" install all
bash sycl/setup-cluster-sycl.sh "$SITE" build all
```

Choose Mercury or Phoenix. Both use `sm_90`.

### AMD MI300A: Odyssey

```bash
export SITE=odyssey

bash scripts/install-env.sh "$SITE" torch
bash scripts/install-env.sh "$SITE" jax

micromamba activate "$PWD/.envs/$SITE/torch"
JOBS=32 bash sycl/setup-cluster-sycl.sh "$SITE" install all
bash sycl/setup-cluster-sycl.sh "$SITE" build all
```

Odyssey uses `gfx942` and PyTorch's `cuda` device API. The Conda
ROCm installation pins HIP, ROCr, COMGR and device libraries at 7.2.4.
A compile-only HIP probe checks the SDK before SYCL installation and
the shared LLVM before building AdaptiveCpp; no GPU execution is required.
JAX uses a
ROCm device wheel in its separate environment; verify the selected JAX
release provides the gfx942 extra, or set an explicit `JAX_SPEC`.

### Intel PVC: Aurora

```bash
export SITE=aurora
export ZE_FLAT_DEVICE_HIERARCHY=FLAT
export ZE_AFFINITY_MASK=0

module load frameworks
icpx --version
bash scripts/capture-env.sh results/environment/aurora
bash sycl/setup-cluster-sycl.sh aurora build dpcpp
```

The site compiler builds only the LOITS extension. PyTorch and Triton use
the site frameworks environment. JAX uses the custom frameworks environment
at `.envs/aurora/frameworks`, with its own oneAPI runtime libraries in
`lib/`. The GPU launcher prepends this directory to the library search path
only for JAX subprocesses, including diagnostics. Do not export that path
globally or activate the custom environment before launching a mixed-backend
campaign. Use the allocation's actual single-tile mask.
AdaptiveCpp is unavailable.

## 2. Correctness

CPU in the main Torch environment:

```bash
make build-cpp build-openmp
make test-pytorch test-cpp test-openmp test-rng
ACPP_VISIBILITY_MASK=omp QUANTOM_SYCL_VARIANT="acpp-$SITE-cpu" make test-sycl
ONEAPI_DEVICE_SELECTOR=native_cpu:cpu QUANTOM_SYCL_VARIANT="dpcpp-$SITE-cpu" make test-sycl
micromamba run -p "$PWD/.envs/$SITE/jax" python -m pytest -q tests/test_jax_loits.py
micromamba run -p "$PWD/.envs/$SITE/triton-cpu" make test-triton-cpu
```

GPU in the site's Torch environment:

```bash
export TARGET=h200       # mi300a on Odyssey; pvc on Aurora
export SYCL_BACKEND=cuda # hip on Odyssey; level_zero on Aurora
ONEAPI_DEVICE_SELECTOR="$SYCL_BACKEND:gpu" QUANTOM_SYCL_VARIANT="dpcpp-$SITE-$TARGET" make test-sycl
ACPP_VISIBILITY_MASK="$SYCL_BACKEND" QUANTOM_SYCL_VARIANT="acpp-$SITE-$TARGET" make test-sycl  # except Aurora
make test-triton
micromamba run -p "$PWD/.envs/$SITE/jax" python -c 'import jax; print(jax.devices())'
```

Native and Triton RNGs use 53-bit Philox FP64 uniforms. PyTorch and JAX
use their native FP64 uniform generators. Correctness tests compare outputs
and VJPs using identical samples where applicable.

## 3. Benchmarks

All implementations use `benchmark_training.py --backend <backend>`. Run
JAX in its own environment; use `--no-compile` for the eager baseline.

CPU smoke test and full run:

```bash
SITE=pinwheel NTHREADS=8 FIXED_THREADS=8 FIXED_EVENTS=10000 EXPERIMENTS=fixed WARMUP=1 ITERS=2 REGIONS=0 DIAGNOSTICS=0 PLOT=0 OUTPUT_ROOT=results/smoke bash run_cpu_experiments.sh

SITE=pinwheel bash run_cpu_experiments.sh
```

GPU smoke test and full run (repeat on each GPU system after activating the
correct environment):

```bash
SITE=mercury FIXED_EVENTS=10000 WARMUP=1 ITERS=2 REGIONS=0 DIAGNOSTICS=0 PLOT=0 OUTPUT_ROOT=results/smoke bash run_gpu_experiments.sh

SITE=mercury bash run_gpu_experiments.sh
SITE=odyssey bash run_gpu_experiments.sh
SITE=aurora bash run_gpu_experiments.sh
```

If JAX cannot use the allocated PVC tile:

```bash
SITE=aurora BACKENDS="torch dpcpp triton" bash run_gpu_experiments.sh
```

Select individual backends with `BACKENDS`, event counts with
`FIXED_EVENTS`, and CPU experiments with `EXPERIMENTS`.
All runs evolve the generator. Fixed-resource experiments compare PyTorch
eager/compiled and JAX eager/regional-JIT, alongside native backends.
CPU serial C++ uses one thread for both LOITS and the surrounding GAN.
Fixed-resource CPU runs include physical cores and the full SMT allocation;
scaling fills physical cores before SMT siblings. Pinwheel defaults to 128
threads (64 physical cores plus SMT), with fixed-resource runs at 64 and
128 threads. Run on a full CPU node.

The default grid is 100, CDF resolution 10, event counts 10^4–10^7, warmups
5 and measured iterations 20. Each timing, profiling and diagnostic phase
runs in a fresh process; no framework retains device allocations between
phases or configurations. GPU JAX runs request the default allocator with
99% preallocation (`XLA_CLIENT_MEM_FRACTION=0.99`,
`XLA_PYTHON_CLIENT_PREALLOCATE=true`). Profiles synchronize at semantic
region boundaries and therefore do not represent the unprofiled compiled
iteration. Explicit OOM failures are recorded in `oom_*.json`; other
configurations continue and `paper_metrics.py` reports OOMs in `oom.csv`.
A failed timing phase skips profiling and diagnostics for that case.
Unexpected errors are reported separately; both launchers continue with
other configurations and exit nonzero if any fail.

Both launchers run timing, region profiling, compilation diagnostics,
workload characterization at all requested event counts, and Inductor
generated-code inspection. They resume automatically, checking CSV iteration
counts, metadata, framework versions, runtime settings and phase completion.
Changing the JAX allocator setting invalidates earlier JAX results only.
Existing compatible JAX results and recorded OOMs are reused. To inspect
the remaining work without executing benchmark kernels:

```bash
SITE=pinwheel STATUS_ONLY=1 bash run_cpu_experiments.sh
SITE=mercury STATUS_ONLY=1 bash run_gpu_experiments.sh

SITE=mercury RETRY_OOM=1 bash run_gpu_experiments.sh
```

`COMPLETE` is reusable, `PENDING` needs execution, `OOM` is a recorded
allocation failure, and `BLOCKED` is a phase whose timing failed with OOM.
Use `RESUME=0` to replace existing results. After changing scientific code,
remove affected results before resuming. The launchers never delete a
complete campaign. Set `CHARACTERIZE=0` or `INDUCTOR=0` to omit those analyses.
Their defaults follow `REGIONS` and `DIAGNOSTICS`, respectively. Inductor
inspection defaults to the last requested fixed event count (10^7 in the
full campaign); override with `INDUCTOR_EVENTS`. CPU characterization and
inspection use physical cores only. Plot generation is opt-in (`PLOT=1`)
so concurrent campaigns do not overwrite shared figures.

### Workload characterization and generated code

Both analyses run automatically. Workload files are under
`results/workload/$SITE/`; the generated code is in
`results/inductor_inspection/$SITE/fixed/inductor_*.log`.

PyTorch retains ATen FP64 RNG under Inductor. JAX explicit regional JIT leaves
data-dependent allocation and boolean compaction outside the jitted region.
JAX eager still compiles primitives internally.

## 4. Analysis

```bash
bash scripts/install-env.sh cpu metrics
micromamba activate "$PWD/.envs/metrics"

python paper_metrics.py --sites pinwheel mercury odyssey aurora
python -m plotting.plot_all
python roofline.py --h200 nvl
```

Choose the measured CPU/H200 site and use `--h200 nvl` if the device is NVL.

| Directory | Contents |
|---|---|
| `results/training/` | Runtime CSVs, profiles, compilation logs and JSON provenance |
| `results/workload/` | Allocation, imbalance and compaction characteristics |
| `results/plots/` | Fixed-resource and scaling figures |
| `results/paper_metrics/` | Runtime tables, compilation statistics, SLOC, tokens, theoretical roofline, LaTeX macros |

Compilation diagnostics count Dynamo guard-triggered recompilation events
and JAX XLA compilation events separately. Repeated named JAX region
compilation is a proxy for repeat specialization, not an identical metric
to Dynamo guard failures. Raw logs distinguish warmup and measurement.

SLOC uses Black 25.11.0 and clang-format 20.1.8 on temporary copies, with
88-column formatting. Tokens use original sources, Python 3.12 tokenize
and libclang 18.1.1, excluding whitespace and comments. Core, interface
and support are disjoint; the total includes shared RNG once per
implementation. GAN, theory, testing and installation are excluded from
the LOITS source comparison.

The theoretical roofline uses advertised vector FP64 throughput and memory
bandwidth; PVC is modeled as one half of the full package. The interpolation
model counts 7 FP64 operations per observable and 18 useful bytes with
cached cell data. The VJP model counts approximately 15 FP64 operations
and 26 useful bytes. Separate no-cell-reuse estimates include endpoint
loads. These omit padded slots, launch cost, integer search and reduction
overhead; they are not empirical bandwidth or achieved throughput.
