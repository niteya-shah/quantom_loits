import pytest
import torch
from torch import nn

from pytorch.loits import StreamCompaction
from pytorch.profiler import RegionHooks, TrainingProfiler


class Model(nn.Module):
    region_names = ("compute",)

    def __init__(self, compiled):
        super().__init__()
        self.compute = nn.Linear(32, 32, bias=False)
        if compiled:
            self.compute = torch.compile(self.compute, backend="aot_eager")

    def forward(self, x):
        return self.compute(x).square().mean()


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda", "xpu"])
def test_backward_region(compiled, device):
    if device != "cpu" and (not hasattr(torch, device) or not getattr(torch, device).is_available()):
        pytest.skip(f"{device} unavailable")

    model = Model(compiled).to(device)
    x = torch.randn(128, 32, device=device, requires_grad=True)
    hooks = RegionHooks(model, device=device)
    profiler = TrainingProfiler(device)

    class Trainer:
        def step(self):
            torch.autograd.grad(model(x), x)

    prof = profiler.run(Trainer(), warmup=1, iterations=3, hooks=hooks)
    hooks.close()
    rows = profiler.rows(prof, {}, hooks)
    backward = [row for row in rows if row["region"] == "loits::backward::compute"]
    roots = [row for row in rows if row["region"] == "gan::training_iteration"]
    assert len(backward) == len(roots) == 3
    assert [row["parent_event_id"] for row in backward] == [row["event_id"] for row in roots]
    assert all(0 < row["cpu_ms"] < root["cpu_ms"] for row, root in zip(backward, roots))
    assert all(row["device_ms"] == "" for row in backward)


@pytest.mark.parametrize("compiled", [False, True])
def test_dynamic_stream_compaction_backward(compiled):
    class Core(nn.Module):
        region_names = ("stream_compaction",)

        def __init__(self):
            super().__init__()
            self.stream_compaction = StreamCompaction()
            if compiled:
                self.stream_compaction = torch.compile(self.stream_compaction, backend="aot_eager")

    core = Core()
    hooks = RegionHooks(core)
    profiler = TrainingProfiler("cpu")
    x = torch.ones(32, requires_grad=True)
    q2 = torch.ones(32, requires_grad=True)

    class Trainer:
        count = 8

        def step(self):
            mask = torch.arange(32) < self.count
            events = core.stream_compaction(x, q2, mask)
            torch.autograd.grad(events.square().mean(), (x, q2))
            self.count += 1

    prof = profiler.run(Trainer(), warmup=1, iterations=3, hooks=hooks)
    hooks.close()
    rows = profiler.rows(prof, {}, hooks)
    backward = [row for row in rows if row["region"] == "loits::backward::stream_compaction"]
    roots = [row for row in rows if row["region"] == "gan::training_iteration"]
    assert len(backward) == len(roots) == 3
    assert [row["parent_event_id"] for row in backward] == [row["event_id"] for row in roots]
    assert all(0 < row["cpu_ms"] < root["cpu_ms"] for row, root in zip(backward, roots))


@pytest.mark.parametrize("compiled", [False, True])
def test_pruned_autograd_nodes(compiled):
    class Core(nn.Module):
        region_names = ("first", "second")

        def __init__(self):
            super().__init__()
            self.first = nn.GELU()
            self.second = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.second.weight.copy_(torch.eye(4))
            if compiled:
                self.first = torch.compile(self.first, backend="aot_eager")
                self.second = torch.compile(self.second, backend="aot_eager")

    core = Core()
    x = torch.ones(4, requires_grad=True)
    hooks = RegionHooks(core)
    profiler = TrainingProfiler("cpu")

    class Trainer:
        def step(self):
            intermediate = core.first(x)
            output = core.second(intermediate)
            grad = torch.autograd.grad(output.sum(), intermediate)[0]
            torch.testing.assert_close(grad, torch.ones_like(intermediate))

    prof = profiler.run(Trainer(), warmup=1, iterations=3, hooks=hooks)
    hooks.close()
    rows = profiler.rows(prof, {}, hooks)
    backward = [row for row in rows if row["region"].startswith("loits::backward::")]
    assert len(backward) == 3
    assert all(row["region"] == "loits::backward::second" for row in backward)


@pytest.mark.parametrize("device", ["cpu", "cuda", "xpu"])
def test_gan_regions(device):
    if device != "cpu" and (not hasattr(torch, device) or not getattr(torch, device).is_available()):
        pytest.skip(f"{device} unavailable")

    from pytorch.gan import GANTrainer

    trainer = GANTrainer(
        backend="torch", device=device, n_events=1000, grid_size=8,
        compile=True, profile_regions=True,
    )
    hooks = RegionHooks(trainer.sampler.impl, device=device)
    profiler = TrainingProfiler(device)
    prof = profiler.run(trainer, warmup=2, iterations=2, hooks=hooks)
    hooks.close()
    rows = profiler.rows(prof, {}, hooks)
    roots = {row["event_id"] for row in rows if row["region"] == "gan::training_iteration"}
    assert len(roots) == 2
    for name in ("stream_compaction", "interpolation_x", "interpolation_q2",
                 "cdf_x", "cdf_q2", "rho_x", "rho_q2"):
        backward = [row for row in rows if row["region"] == f"loits::backward::{name}"]
        assert {row["parent_event_id"] for row in backward} == roots
        assert all(row["cpu_ms"] > 0 for row in backward)
    assert torch.isfinite(trainer.params.grad).all()
