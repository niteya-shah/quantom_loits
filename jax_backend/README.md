# JAX LOITS

The benchmark uses only dynamic event allocation and Boolean compaction. The
default regional-JIT version compiles theory, count computation, dense sampling,
loss evaluation and Adam updates. The data-dependent allocation and compaction
remain outside explicit JIT. `--no-compile` disables explicit JIT but not JAX's
internal primitive compilation. Both modes generate FP64 uniforms and evolve the
generator throughout.

```bash
python benchmark_training.py --backend jax --device cpu --site instinct --events 10000 --diagnostics
python benchmark_training.py --backend jax --device cpu --site instinct --events 10000 --no-compile --diagnostics
python -m pytest -q tests/test_jax_loits.py
```

Each iteration synchronizes the losses and complete updated training state.
The separate compilation diagnostic records warmup and measurement logs.
The documented comparison is in [README.md](../README.md).
