import argparse
import ctypes
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path


class Region:
    def __init__(self, platform):
        self.platform = platform
        self.times = []
        if platform == "cpu":
            self.control = open(os.environ["LOITS_PERF_CTL"], "w", buffering=1)
            self.ack = open(os.environ["LOITS_PERF_ACK"], "r")
        elif platform == "nvidia":
            self.lib = ctypes.CDLL(os.environ.get("LOITS_CUDART", "libcudart.so.12"))
        elif platform == "amd":
            # The external profiler is already initialized; avoid reinitializing the bundled SDK.
            os.environ["ROCPROFILER_LIBRARY_CTOR"] = "0"
            self.lib = ctypes.CDLL(os.environ.get("LOITS_ROCTX", "librocprofiler-sdk-roctx.so"))
            self.lib.roctxRangeStartA.argtypes = [ctypes.c_char_p]
            self.lib.roctxRangeStartA.restype = ctypes.c_uint64
            self.lib.roctxRangeStop.argtypes = [ctypes.c_uint64]
            self.lib.roctxRangeStop.restype = None
        elif platform == "intel":
            import ittapi.compat as itt
            self.itt = itt
        elif platform == "intel-memory":
            os.environ["PTI_ENABLE_COLLECTION"] = "0"
        elif platform == "intel-flops":
            core = os.environ.get("LOITS_GTPIN_LIB", "")
            tool = os.environ.get("LOITS_GTPIN_TOOL", "")
            for library in (core, tool):
                if not library or not Path(library).is_file():
                    raise FileNotFoundError(f"Missing GTPin library: {library!r}; use the roofline runner")
            self.core = ctypes.CDLL(core, mode=ctypes.RTLD_GLOBAL)
            self.lib = ctypes.CDLL(tool, mode=ctypes.RTLD_GLOBAL)
            self.lib.GTPin_Entry.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            self.lib.GTPin_Entry.restype = None
            self.lib.GTPin_Entry(0, (ctypes.c_char_p * 1)(None))
            self.lib.LOITS_GTPin_SetEnabled.argtypes = [ctypes.c_int]
            self.lib.LOITS_GTPin_SetEnabled.restype = None

    def switch(self, enabled):
        if self.platform == "cpu":
            self.control.write(("enable" if enabled else "disable") + "\n")
            response = self.ack.readline()
            if response.strip("\x00\r\n\t ") != "ack":
                raise RuntimeError(f"perf control acknowledgement failed: {response!r}")
        elif self.platform == "nvidia":
            fn = self.lib.cudaProfilerStart if enabled else self.lib.cudaProfilerStop
            if fn() != 0:
                raise RuntimeError("CUDA profiler control failed")
        elif self.platform == "amd":
            if enabled:
                self.range_id = self.lib.roctxRangeStartA(b"LOITS_MEASURE")
            else:
                self.lib.roctxRangeStop(self.range_id)
        elif self.platform == "intel":
            (self.itt.resume if enabled else self.itt.pause)()
        elif self.platform == "intel-memory":
            os.environ["PTI_ENABLE_COLLECTION"] = str(int(enabled))
        elif self.platform == "intel-flops":
            self.lib.LOITS_GTPin_SetEnabled(int(enabled))

    @contextmanager
    def measure(self, name, enabled):
        if enabled:
            self.switch(True)
        start = time.perf_counter_ns()
        try:
            yield
        finally:
            elapsed = time.perf_counter_ns() - start
            if enabled:
                self.switch(False)
                self.times.append((name, elapsed))


def torch_sampler(args, region):
    import torch
    from loits import LOITS
    from pytorch.theory import TorchProxyTheoryLite


    if region.platform == "intel":
        region.switch(False)
    device = torch.device(args.device)
    if device.type == "cpu":
        if args.backend == "cpp":
            os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
            torch.set_num_threads(1)
        else:
            torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    theory = TorchProxyTheoryLite({
        "n_points_x": args.grid, "n_points_y": args.grid,
        "n_cdf_points_x": 10, "n_cdf_points_y": 10, "average": False,
    }, device)
    with torch.no_grad():
        p = torch.tensor([args.params], device=device, dtype=torch.float64)
        outputs = tuple(t.detach().contiguous() for t in theory(p))
    outputs[1].requires_grad_(True)
    outputs[3].requires_grad_(True)
    sampler = LOITS(backend=args.backend, device=device,
                    compile=args.backend == "torch" and not args.eager,
                    profile_regions=False)

    def sync():
        if device.type != "cpu":
            getattr(torch, device.type).synchronize(device)

    def step(enabled):
        sync()
        with region.measure("forward_no_grad", enabled), torch.no_grad():
            fake = sampler(outputs, args.events)
            sync()
        count = fake.shape[0]
        del fake
        with region.measure("forward_grad", enabled):
            fake = sampler(outputs, args.events)
            sync()
        upstream = torch.ones_like(fake)
        sync()
        with region.measure("reverse", enabled):
            gradients = torch.autograd.grad(fake, (outputs[1], outputs[3]), upstream)
            sync()
        return [count, fake.shape[0]]

    return step


def jax_sampler(args, region):
    import jax
    import jax.numpy as jnp
    from jax_backend.gan import select_device
    from jax_backend.loits import loits_dynamic
    from jax_backend.theory import JAXProxyTheoryLite

    jax.config.update("jax_enable_x64", True)
    device = select_device(args.device)
    with jax.default_device(device):
        params = jnp.array([args.params], dtype=jnp.float64)
        outputs = tuple(JAXProxyTheoryLite(args.grid, 10)(params))
        key = jax.random.key(args.seed)

    def step(enabled):
        nonlocal key
        key, k1, k2 = jax.random.split(key, 3)
        jax.block_until_ready((outputs, key, k1, k2))
        with region.measure("forward_no_grad", enabled):
            fake = loits_dynamic(outputs, args.events, k1, compile=not args.eager)
            jax.block_until_ready(fake)
        count = fake.shape[0]
        del fake

        def generate(x, q):
            return loits_dynamic((outputs[0], x, outputs[2], q, *outputs[4:]),
                                 args.events, k2, compile=not args.eager)

        with region.measure("forward_grad", enabled):
            fake, pullback = jax.vjp(generate, outputs[1], outputs[3])
            jax.block_until_ready(fake)
        upstream = jnp.ones_like(fake)
        jax.block_until_ready(upstream)
        with region.measure("reverse", enabled):
            jax.block_until_ready(pullback(upstream))
        return [count, fake.shape[0]]

    return step


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["torch","cpp","openmp","sycl","triton","jax"], required=True)
    p.add_argument("--device", choices=["cpu","cuda","xpu"], required=True)
    p.add_argument("--events", type=int, default=10**7)
    p.add_argument("--grid", type=int, default=100)
    p.add_argument("--params", type=float, nargs=5, default=[.45,.35,.35,.55,.35])
    p.add_argument("--threads", type=int, default=len(os.sched_getaffinity(0)))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--platform", choices=["timing","cpu","nvidia","amd","intel","intel-memory","intel-flops"], default="timing")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if min(a.events, a.grid-1, a.threads, a.warmup, a.iterations) < 1:
        p.error("positive events, threads, warmup, iterations and grid >= 2 required")
    if a.device == "cpu":
        if a.backend == "cpp":
            a.threads = 1
        os.environ.update(OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), OMP_DYNAMIC="FALSE")
    region = Region(a.platform)
    step = jax_sampler(a, region) if a.backend == "jax" else torch_sampler(a, region)
    for _ in range(a.warmup):
        step(False)
    counts = [step(True) for _ in range(a.iterations)]
    record = json.dumps({"backend": a.backend, "device": a.device,
        "implementation": os.environ.get("QUANTOM_SYCL_VARIANT", a.backend) if a.backend == "sycl" else a.backend,
        "events": a.events, "grid": a.grid, "params": a.params, "threads": a.threads,
        "seed": a.seed, "warmup": a.warmup, "iterations": a.iterations,
        "eager": a.eager, "counts": counts, "regions_ns": region.times}, indent=2)
    a.output.write_text(record)
    if a.platform != "timing":
        a.output.with_name(f"profile.{os.getpid()}.json").write_text(record)


if __name__ == "__main__":
    main()
