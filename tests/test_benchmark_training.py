from types import SimpleNamespace

from benchmark_training import measure, result_directory, result_stem, row_metadata, timing_rows


def _args(**overrides):
    values = {
        "output": "results/training",
        "site": "odyssey",
        "experiment": "fixed",
        "backend": "sycl",
        "device": "cuda",
        "events": 100000,
        "grid_size": 100,
        "warmup": 5,
        "iterations": 20,
        "seed": 0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_canonical_result_path_and_stem():
    args = _args()
    assert str(result_directory(args)) == "results/training/odyssey/fixed"
    assert result_stem("training", "acpp-odyssey-mi300a", "cuda", 100000) == (
        "training_acpp-odyssey-mi300a_cuda_e100000"
    )


def test_metadata_contains_reproducibility_fields():
    args = _args()
    metadata = row_metadata(args, "dpcpp-odyssey-mi300a", "")
    assert metadata["site"] == "odyssey"
    assert metadata["experiment"] == "fixed"
    assert metadata["grid_size"] == 100
    assert metadata["warmup"] == 5
    assert metadata["iterations"] == 20
    assert metadata["seed"] == 0
    assert metadata["generator_discriminator_gradients"] == "disabled"
    assert "generator_discriminator_gradients" not in row_metadata(_args(backend="jax"), "jax", "")


def test_common_timing_loop_synchronizes_every_step():
    calls = []

    class Trainer:
        generated_events = 0

        def step(self):
            self.generated_events += 1
            calls.append("step")
            return self.generated_events

        def synchronize(self, losses=None):
            calls.append(losses)

    samples = measure(Trainer(), warmup=2, iterations=3)
    assert calls == [None, "step", 1, "step", 2, "step", 3, "step", 4, "step", 5]
    assert [count for _, count in samples] == [3, 4, 5]
    assert all(elapsed >= 0 for elapsed, _ in samples)

    rows = timing_rows(samples, {"backend": "jax"})
    assert [row["occurrence"] for row in rows] == [0, 1, 2]
    assert all(row["region"] == "gan::training_iteration" for row in rows)
