import argparse
import csv
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from experiment_utils import diagnostic_run, phase, write_provenance


BACKENDS = ("torch", "cpp", "openmp", "sycl", "triton", "jax")


def safe_component(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-") or "run"


def implementation_metadata(backend):
    if backend != "sycl":
        return backend
    from sycl.backend import selected_variant

    return selected_variant()


def native_threads(backend, device):
    if device != "cpu":
        return ""
    if backend == "cpp":
        return "1"
    if backend == "jax":
        return str(len(os.sched_getaffinity(0)))
    explicit = os.environ.get("QUANTOM_CPU_THREADS", "")
    if explicit:
        return explicit
    if backend == "openmp" and os.environ.get("OMP_NUM_THREADS"):
        return os.environ["OMP_NUM_THREADS"]
    return str(len(os.sched_getaffinity(0)))


def result_directory(args):
    return Path(args.output) / safe_component(args.site) / safe_component(args.experiment)


def result_stem(kind, implementation, device, events, threads=""):
    return "_".join(
        part
        for part in [
            kind,
            safe_component(implementation),
            safe_component(str(device).replace(":", "-")),
            f"e{events}",
            f"t{threads}" if threads else "",
        ]
        if part
    )


def row_metadata(args, implementation, threads):
    return {
        "site": args.site,
        "experiment": args.experiment,
        "backend": args.backend,
        "implementation": implementation,
        "device": str(args.device),
        "events": args.events,
        "threads": threads,
        "grid_size": args.grid_size,
        "cdf_points": 10,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "seed": args.seed,
    }


def measure(trainer, warmup, iterations, diagnostics=False):
    trainer.synchronize()
    if diagnostics:
        phase("warmup")
    for _ in range(warmup):
        trainer.synchronize(trainer.step())

    if diagnostics:
        phase("measurement")
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        trainer.synchronize(trainer.step())
        elapsed_ms = (time.perf_counter() - start) * 1000
        samples.append((elapsed_ms, int(trainer.generated_events)))
    return samples


def timing_rows(samples, metadata):
    return [
        dict(metadata, region="gan::training_iteration", occurrence=i, wall_ms=elapsed, generated_events=count)
        for i, (elapsed, count) in enumerate(samples)
    ]


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def run(args, profile_regions=False):
    if args.diagnostic_only:
        phase("initialization")

    framework = "jax" if args.backend == "jax" else "torch"
    compiled = args.backend in ("torch", "jax") and not args.no_compile
    threads = native_threads(args.backend, args.device)
    if framework == "jax":
        from jax_backend.gan import JAXGANTrainer

        trainer = JAXGANTrainer(args.events, args.grid_size, args.seed, compile=compiled)
    else:
        import torch
        from pytorch.gan import GANTrainer

        if args.device == "cpu":
            if args.backend == "cpp":
                os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
            torch.set_num_threads(int(threads))
        trainer = GANTrainer(
            backend=args.backend,
            device=args.device,
            n_events=args.events,
            grid_size=args.grid_size,
            compile=compiled,
            profile_regions=profile_regions,
            seed=args.seed,
        )

    implementation = implementation_metadata(args.backend)
    if args.no_compile and args.backend in ("torch", "jax"):
        implementation += "-eager"
    metadata = row_metadata(args, implementation, threads)
    metadata["compilation"] = ("regions" if profile_regions else "regional") if compiled else "eager"
    metadata["rng_dtype"] = "float64"
    output = result_directory(args)
    output.mkdir(parents=True, exist_ok=True)
    kind = "regions" if profile_regions else "training"
    stem = result_stem(kind, implementation, args.device, args.events, threads)

    if profile_regions:
        from pytorch.profiler import RegionHooks, TrainingProfiler

        hooks = RegionHooks(trainer.sampler.impl, device=trainer.device) if args.backend == "torch" else None
        profiler = TrainingProfiler(trainer.device)
        trace = output / f"{result_stem('trace', implementation, args.device, args.events, threads)}.json" if args.trace else None
        rows = profiler.rows(profiler.run(trainer, args.warmup, args.iterations, trace), metadata)
        if hooks:
            hooks.close()
    else:
        samples = measure(trainer, args.warmup, args.iterations, args.diagnostic_only)
        rows = timing_rows(samples, metadata)

    if args.diagnostic_only:
        phase("complete")
        return
    write_csv(output / f"{stem}.csv", rows)
    write_provenance(output / f"{stem}.json", trainer.device, framework)


def print_backends(device):
    for backend in BACKENDS:
        try:
            if backend == "jax":
                from jax_backend.gan import select_device

                select_device(device)
                ok, reason = True, ""
            else:
                from loits import backend_status

                ok, reason = backend_status(backend, device)
        except Exception as exc:
            ok, reason = False, str(exc)
        state = "available" if ok else "unavailable"
        suffix = "" if ok or not reason else f": {reason}"
        print(f"{backend:8s} {state}{suffix}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="torch", choices=BACKENDS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--events", type=int, default=10000)
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/training")
    parser.add_argument("--site", default=os.environ.get("QUANTOM_SITE", ""))
    parser.add_argument("--experiment", default="fixed", choices=("fixed", "strong", "weak"))
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--diagnostic-only", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--regions", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--list-backends", action="store_true")
    args = parser.parse_args()

    if args.list_backends:
        print_backends(args.device)
        return

    if not args.site:
        parser.error("--site is required for benchmark output (or set QUANTOM_SITE)")

    if args.events < 1 or args.grid_size < 2 or args.warmup < 0 or args.iterations < 1:
        parser.error("positive events/iterations, nonnegative warmup, and at least two grid points are required")

    if args.diagnostics and not args.diagnostic_only and args.backend in ("torch", "jax"):
        timing_argv = [arg for arg in sys.argv if arg != "--diagnostics"]
        subprocess.run([sys.executable, *timing_argv], check=True)
        implementation = args.backend + ("-eager" if args.no_compile else "")
        stem = result_stem("diagnostics", implementation, args.device, args.events,
                           native_threads(args.backend, args.device))
        diagnostic_run(result_directory(args) / f"{stem}.log", args.backend)
        return

    if args.backend == "jax":
        if args.regions or args.trace:
            parser.error("region profiling is not supported for JAX")
        import jax
        from jax_backend.gan import select_device

        jax.config.update("jax_enable_compilation_cache", False)
        try:
            device = select_device(args.device)
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        with jax.default_device(device):
            run(args)
        return

    from loits import backend_status

    ok, reason = backend_status(args.backend, args.device)
    if not ok:
        message = f"backend={args.backend!r} unavailable for device={args.device!r}: {reason}"
        parser.error(message)

    def execute():
        run(args, False)
        if args.regions and not args.diagnostic_only:
            run(args, True)

    if args.backend == "torch" and not args.no_compile and "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
        with tempfile.TemporaryDirectory(prefix="quantom-inductor-") as cache:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache
            execute()
    else:
        execute()


if __name__ == "__main__":
    main()
