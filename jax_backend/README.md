# JAX LOITS

- `jax-eager`: original dense, data-dependent allocation and Boolean compaction, without whole-function JIT.
- `jax-jit`: prefix sums of per-cell counts map event slots to cells. The static buffer has `n_events` entries per batch item (a valid upper bound for normalized nonnegative weights). Unoccupied or invalid entries are masked out of the discriminator and loss. No truncation of valid events is required for this theory.
- Both use FP64 numerical computation and FP32 uniforms, automatic differentiation, two sampler invocations per GAN iteration, the same discriminator structure and Adam settings.

Run from the repository root with the appropriate JAX device package installed. For example:

```bash
python benchmark_jax.py --backend jax-eager --device cpu --site instinct --events 10000
python benchmark_jax.py --backend jax-jit --device cpu --site instinct --events 10000
python -m unittest discover -s tests -p test_jax_loits.py
```

For a controlled CPU experiment, apply `taskset` before starting Python, as in the existing CPU driver. The CSV records the number of visible logical CPUs, not a measured XLA thread-pool size. Select `cuda` for NVIDIA/ROCm and `xpu` for the Intel oneAPI plugin. GPU installations and tile/device exposure must be verified on each cluster.

The variants use separate JAX random array layouts in normal training. Tests inject identical uniform samples to check valid compacted events and VJPs. The static formulation changes the layout and masks the loss, rather than returning a dynamically sized result; padded discriminator evaluation and packed event indexing are intentional consequences of the reformulation. Requested-event counts are upper bounds, not necessarily the number of returned valid events. The optimizer moments and discriminator state are retained while the generator parameters are restored before each iteration, matching the existing benchmark.
