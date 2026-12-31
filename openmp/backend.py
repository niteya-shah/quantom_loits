import os
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.profiler import record_function
from torch.utils.cpp_extension import load


_EXTENSION = None


def _offload_build():
    return Path(__file__).resolve().parent / "build" / ("offload-" + os.environ.get("QUANTOM_SITE", os.environ.get("SITE", "")))


def availability(device):
    device = torch.device(device)
    if device.type == "cpu":
        return True, ""
    if device.type not in ("cuda", "xpu"):
        return False, "OpenMP offload supports CUDA, HIP and XPU"
    if not (_offload_build() / "libquantom_loits_openmp.so").is_file():
        return False, "Run openmp/build-offload.sh for this site"
    runtime = getattr(torch, device.type, None)
    if runtime is None or not runtime.is_available():
        return False, f"{device.type} is unavailable"
    return True, ""


_OFFLOAD_EXTENSION = None
_PROBED = set()


def load_extension(verbose=False, device="cpu"):
    global _OFFLOAD_EXTENSION
    if device != "cpu" and torch.device(device).type != "cpu":
        ok, reason = availability(device)
        if not ok:
            raise RuntimeError(reason)
        if _OFFLOAD_EXTENSION is None:
            root = Path(__file__).resolve().parent
            build = _offload_build()
            _OFFLOAD_EXTENSION = load(
                name="quantom_loits_openmp_offload",
                sources=[str(root / "bindings.cpp")],
                build_directory=str(build),
                extra_cflags=["-O3", "-DNDEBUG", "-DQUANTOM_OPENMP_OFFLOAD"],
                extra_ldflags=[f"-L{build}", "-lquantom_loits_openmp", f"-Wl,-rpath,{build}"],
                verbose=verbose,
            )
        return _OFFLOAD_EXTENSION
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    root = Path(__file__).resolve().parent
    build = root / "build"
    build.mkdir(exist_ok=True)
    _EXTENSION = load(
        name="quantom_loits_openmp",
        sources=[str(root / "bindings.cpp"), str(root / "loits_core.cpp")],
        build_directory=str(build),
        extra_cflags=["-O3", "-march=native", "-DNDEBUG", "-fno-math-errno", "-fopenmp"],
        extra_ldflags=["-fopenmp"],
        verbose=verbose,
    )
    return _EXTENSION


def prepare_extension(device, verbose=False):
    device = torch.device(device)
    extension = load_extension(verbose=verbose, device=device)
    if device.type != "cpu":
        runtime = getattr(torch, device.type)
        if device.type == "xpu" and runtime.device_count() != 1:
            raise RuntimeError("OpenMP on PVC requires exactly one visible XPU tile")
        index = runtime.current_device() if device.index is None else device.index
        extension.set_device(index)
        if index not in _PROBED:
            x = torch.arange(1024, dtype=torch.float64, device=device)
            y = torch.empty_like(x)
            runtime.synchronize(device)
            if not extension.interop_probe(x, y):
                raise RuntimeError("OpenMP target ran on the host")
            if not torch.equal(y, 2 * x + 1):
                raise RuntimeError("OpenMP/PyTorch device pointer interoperability failed")
            _PROBED.add(index)
        runtime.synchronize(device)
    return extension


def _region(enabled, name):
    return record_function(name) if enabled else nullcontext()


class _OpenMPLOITSFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_bins, xsec_x, q2_bins, xsec_q2, weights, acceptance, n_events, seed, sequence, profile_regions):
        profile_regions = bool(profile_regions)
        with _region(profile_regions, "loits::binding::forward"):
            extension = load_extension() if x_bins.device.type == "cpu" else prepare_extension(x_bins.device)
            state = extension.forward(
                x_bins,
                xsec_x,
                q2_bins,
                xsec_q2,
                weights,
                acceptance,
                int(n_events),
                int(seed),
                int(sequence),
                profile_regions,
            )
        events, *saved = state
        ctx.profile_regions = profile_regions
        ctx.save_for_backward(x_bins, xsec_x, q2_bins, xsec_q2, acceptance, *saved)
        return events

    @staticmethod
    def backward(ctx, grad_events):
        with _region(ctx.profile_regions, "loits::autograd::backward"):
            x_bins, xsec_x, q2_bins, xsec_q2, acceptance, *saved = ctx.saved_tensors
            with _region(ctx.profile_regions, "loits::binding::backward"):
                grad_events = grad_events.contiguous()
                extension = load_extension() if grad_events.device.type == "cpu" else prepare_extension(grad_events.device)
                grad_xsec_x, grad_xsec_q2 = extension.backward(
                    grad_events,
                    x_bins,
                    xsec_x,
                    q2_bins,
                    xsec_q2,
                    acceptance,
                    *saved,
                    ctx.profile_regions,
                )
            return None, grad_xsec_x, None, grad_xsec_q2, None, None, None, None, None, None


class OpenMPLOITS(nn.Module):
    def __init__(self, device="cpu", compile=False, profile_regions=False, epsilon=1e-5):
        super().__init__()
        self.device = torch.device(device)
        if epsilon != 1e-5:
            raise ValueError("The OpenMP backend currently uses the LOITS epsilon 1e-5")
        self.profile_regions = profile_regions
        self.seed = torch.initial_seed()
        self.sequence = 0
        if self.device.type == "cpu":
            load_extension()
        else:
            prepare_extension(self.device)

    def forward(self, theory_outputs, n_events):
        x_bins, xsec_x, q2_bins, xsec_q2, weights, acceptance = theory_outputs[:6]
        sequence = self.sequence
        self.sequence += 1
        with _region(self.profile_regions, "loits::autograd::forward"):
            return _OpenMPLOITSFunction.apply(
                x_bins,
                xsec_x,
                q2_bins,
                xsec_q2,
                weights,
                acceptance,
                n_events,
                self.seed,
                sequence,
                self.profile_regions,
            )
