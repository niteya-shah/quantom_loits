# JAX LOITS

Two shape formulations:

- `jax-dynamic`: original dense allocation sized by the observed maximum per-cell count, then Boolean compaction into a dynamically sized array. By default, theory, count computation, dense sampling, loss evaluation and optimizer updates are JIT-compiled in regions. The data-dependent allocation size and Boolean compaction remain outside JIT; changes in concrete array shapes can cause recompilation.
- `jax-static`: prefix sums map event slots to cells in a fixed buffer of `n_events` entries per batch item, a valid upper bound for the normalized nonnegative weights produced by the theory. Invalid and unused entries are excluded from the loss. The entire training step is JIT-compiled by default.

Use `--no-compile` with either variant to disable explicit JIT compilation independently of shape formulation.

```bash
python benchmark_jax.py --backend jax-dynamic --device cpu --site instinct --events 10000
python benchmark_jax.py --backend jax-static --device cpu --site instinct --events 10000
python benchmark_jax.py --backend jax-dynamic --no-compile --device cpu --site instinct --events 10000
python benchmark_jax.py --backend jax-static --no-compile --device cpu --site instinct --events 10000
python -m unittest discover -s tests -p test_jax_loits.py
```

Both use FP64 scientific arithmetic, FP32 uniforms, autodiff, the same discriminator architecture and Adam settings. Tests inject identical samples to check valid events and VJPs across formulations. The static formulation uses packed indexing and a masked loss instead of dynamically sized compaction. It may evaluate padded discriminator entries. The random array layouts differ during normal training. Use the original CPU driver's affinity policy; CSV thread counts reflect allowed logical CPUs, not measured XLA worker-pool size. GPU device selection and execution still require cluster-specific validation.

Use `--evolve-generator` to retain generator updates throughout warmup and measurement instead of restoring its initial parameters each iteration. Evolving runs use separate CSV filenames; `generated_events` records the number of valid fake events used in the discriminator update.
