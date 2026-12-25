# SYCL LOITS

The SYCL core provides FP64 forward and reverse-mode kernels. PyTorch
interoperability uses the native queue/stream and shared tensor allocations.

Use the exact revisions in the repository's `toolchains.lock`:

```bash
bash scripts/pin-toolchains.sh
bash sycl/setup-cluster-sycl.sh "$SITE" fetch all
bash sycl/setup-cluster-sycl.sh "$SITE" build all
```

Use the site DPC++ compiler on Aurora:

```bash
module load frameworks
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
export QUANTOM_SYCL_VARIANT=acpp-mercury-h200
make test-sycl
```

Fetch and build are separate so toolchain compilation can run offline.
The repository-local toolchain directory can be relocated using
`TOOLCHAIN_ROOT` for the compute allocation's scratch filesystem.
Compiler builds can resume within the same pinned configuration.
See the top-level [README](../README.md) for module and environment setup.
