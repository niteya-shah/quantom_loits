# SYCL LOITS

The SYCL core provides FP64 forward and reverse-mode kernels. PyTorch
interoperability uses the native queue/stream and shared tensor allocations.

Fetch the pinned sources once:

```bash
bash scripts/pin-toolchains.sh
bash sycl/setup-cluster-sycl.sh oregon fetch all
```

On each Oregon system, activate its Torch environment, install the shared
toolchains for its backend, and build LOITS:

```bash
JOBS=32 bash sycl/setup-cluster-sycl.sh "$SITE" install all
bash sycl/setup-cluster-sycl.sh "$SITE" build all
```

Install the required toolchain dependencies with `scripts/install-env.sh`
and activate the site Torch environment before install/build. CPU and CUDA
retain LLVM 20.1.8 and AdaptiveCpp 25.10.0. Odyssey uses LLVM 22.1.8 and
AdaptiveCpp 26.10.0, pinned in `sycl/rocm-toolchains.lock`, to read the ROCm
7.2.4 device libraries. Installations are reused only when compatible with
the host glibc and pinned compiler configuration. DPC++ is unchanged.

On Aurora, load the site frameworks environment and build LOITS using the system DPC++ compiler:

```bash
module load frameworks
icpx --version
bash sycl/setup-cluster-sycl.sh aurora build dpcpp
```

| Site | Variant suffix | Target |
|---|---|---|
| Instinct / Pinwheel | cpu | OpenMP / Native CPU |
| Mercury / Phoenix | h200 | sm_90 |
| Odyssey | mi300a | gfx942 |
| Aurora | pvc | XPU (DPC++ only) |

Libraries and metadata are in `sycl/build/<variant>/`. For example:

```bash
export ACPP_VISIBILITY_MASK=cuda
export QUANTOM_SYCL_VARIANT=acpp-mercury-h200
make test-sycl
```

Fetch and build are separate so toolchain compilation can run offline.
The shared installations are in `.toolchains/oregon/conda/`. If setting
`TOOLCHAIN_ROOT`, use the same absolute shared path on all Oregon systems.
Compiler builds can resume within the same pinned configuration.
See the top-level [README](../README.md) for module and environment setup.
