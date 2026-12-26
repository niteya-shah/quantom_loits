import pytest
import torch
from torch import nn
from torch.profiler import record_function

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

    torch.autograd.grad(model(x), x)
    profiler.synchronize()

    with torch.profiler.profile(activities=profiler.activities()) as prof:
        with record_function("gan::training_iteration"):
            torch.autograd.grad(model(x), x)
            profiler.synchronize()

    hooks.close()
    rows = profiler.rows(prof, {})
    backward = [row for row in rows if row["region"] == "loits::backward::compute"]
    assert len(backward) == 1
    assert backward[0]["cpu_ms"] > 0
    if device != "cpu":
        assert backward[0]["device_ms"] > 0
