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
