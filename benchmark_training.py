import argparse
import os
import re
import tempfile
from pathlib import Path

import torch

from experiment_utils import diagnostic_run, phase, write_provenance
from loits import backend_status, registered_backends
from pytorch.gan import GANTrainer
from pytorch.profiler import RegionHooks, TrainingProfiler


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


def run(args, profile_regions=False):
    if args.device == "cpu":
        if args.backend == "cpp":
            os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
        threads = native_threads(args.backend, args.device)
        if threads:
            torch.set_num_threads(int(threads))

    if args.diagnostic_only:
        phase("initialization")
    trainer = GANTrainer(
        backend=args.backend,
        device=args.device,
        n_events=args.events,
        grid_size=args.grid_size,
        compile=not args.no_compile,
        profile_regions=profile_regions,
        seed=args.seed,
    )
    hooks = None
    if profile_regions and args.backend == "torch":
        hooks = RegionHooks(trainer.sampler.impl, device=trainer.device)

    implementation = implementation_metadata(args.backend)
    if args.no_compile and args.backend == "torch":
        implementation += "-eager"
    threads = native_threads(args.backend, args.device)
    metadata = row_metadata(args, implementation, threads)
    metadata["compilation"] = ("regions" if profile_regions else "regional") if args.backend == "torch" and not args.no_compile else "eager"
    metadata["rng_dtype"] = "float64"
    output = result_directory(args)
    output.mkdir(parents=True, exist_ok=True)
    profiler = TrainingProfiler(args.device)

    if profile_regions:
        stem = result_stem("regions", implementation, args.device, args.events, threads)
        trace = None
        if args.trace:
            trace = output / f"{result_stem('trace', implementation, args.device, args.events, threads)}.json"
        prof = profiler.run(trainer, args.warmup, args.iterations, trace)
        rows = profiler.rows(prof, metadata)
    else:
        stem = result_stem("training", implementation, args.device, args.events, threads)
        samples = profiler.measure(trainer, args.warmup, args.iterations, diagnostics=args.diagnostic_only)
        rows = profiler.timing_rows(samples, metadata)

    if args.diagnostic_only:
        phase("complete")
        return
    profiler.write_csv(output / f"{stem}.csv", rows)
    write_provenance(output / f"{stem}.json", trainer.device, "torch")
    if args.diagnostics and not profile_regions and args.backend == "torch":
        diagnostic_run(output / f"{stem.replace('training_', 'diagnostics_', 1)}.log", "torch")
    if hooks:
        hooks.close()


def print_backends(device):
    for backend in registered_backends():
        ok, reason = backend_status(backend, device)
        state = "available" if ok else "unavailable"
        suffix = "" if ok or not reason else f": {reason}"
        print(f"{backend:8s} {state}{suffix}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="torch", choices=registered_backends())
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
