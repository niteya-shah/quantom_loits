import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from experiment_utils import (compatible, complete_csv, diagnostic_run, matches,
                              package_versions, phase, read_json, status, write_provenance)


BACKENDS = ("torch", "cpp", "openmp", "sycl", "triton", "jax")
OOM_EXIT_CODE = 86


def safe_component(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-") or "run"


def implementation_metadata(backend):
    if backend != "sycl":
        return backend
    variant = os.environ.get("QUANTOM_SYCL_VARIANT")
    if not variant:
        raise RuntimeError("QUANTOM_SYCL_VARIANT must be set explicitly for the SYCL backend")
    return variant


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
    metadata = {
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
    if args.backend != "jax":
        metadata["generator_discriminator_gradients"] = "disabled"
    return metadata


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
    if profile_regions and args.backend == "torch":
        metadata["backward_region_timing"] = "synchronized_autograd_nodes"
    output = result_directory(args)
    output.mkdir(parents=True, exist_ok=True)
    kind = "regions" if profile_regions else "training"
    stem = result_stem(kind, implementation, args.device, args.events, threads)

    if profile_regions:
        from pytorch.profiler import RegionHooks, TrainingProfiler

        hooks = RegionHooks(trainer.sampler.impl, device=trainer.device) if args.backend == "torch" else None
        profiler = TrainingProfiler(trainer.device)
        trace = output / f"{result_stem('trace', implementation, args.device, args.events, threads)}.json" if args.trace else None
        prof = profiler.run(trainer, args.warmup, args.iterations, trace, hooks)
        rows = profiler.rows(prof, metadata, hooks)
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


def case_metadata(args):
    implementation = implementation_metadata(args.backend)
    if args.no_compile and args.backend in ("torch", "jax"):
        implementation += "-eager"
    return row_metadata(args, implementation, native_threads(args.backend, args.device))


def case_stem(args, kind):
    metadata = case_metadata(args)
    return result_stem(kind, metadata["implementation"], args.device, args.events, metadata["threads"])


def oom_error(exc):
    message = f"{type(exc).__name__}: {exc}".lower()
    return isinstance(exc, MemoryError) or bool(re.search(
        r"out[ _-]*of[ _-]*(?:(?:device|host)[ _-]*)?memory|std::bad_alloc|cannot allocate memory",
        message,
    ))


def record_oom(args, kind, exc):
    result = result_directory(args)
    result.mkdir(parents=True, exist_ok=True)
    stem = case_stem(args, kind)
    for suffix in (".csv", ".json"):
        (result / f"{stem}{suffix}").unlink(missing_ok=True)
    if kind == "regions":
        (result / f"{case_stem(args, 'trace')}.json").unlink(missing_ok=True)
    metadata = case_metadata(args)
    metadata.update(phase=kind, status="OOM", error=str(exc),
                    xla_preallocate=os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", ""),
                    xla_mem_fraction=os.environ.get("XLA_CLIENT_MEM_FRACTION", ""),
                    packages=package_versions(), modules=os.environ.get("LOADEDMODULES", ""),
                    runtime_env={key: os.environ[key] for key in os.environ
                                 if key.startswith(("XLA_", "ZE_", "ACPP_", "ONEAPI_"))})
    if args.backend == "sycl":
        from sycl.backend import _read_metadata
        metadata["sycl"] = _read_metadata()
    path = result / f"oom_{stem}.json"
    path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"OOM: {metadata['implementation']} {args.events} events ({kind}); {path}", file=sys.stderr)


def phase_state(args, kind):
    result = result_directory(args)
    stem = case_stem(args, kind)
    metadata = case_metadata(args)
    oom = read_json(result / f"oom_{stem}.json")
    if (matches(oom, metadata) and oom.get("status") == "OOM"
            and compatible(oom, args.backend, args.device)):
        return "OOM" if not args.retry_oom else "PENDING"
    if kind == "diagnostics":
        log = result / f"{stem}.log"
        try:
            timing = result / f"{case_stem(args, 'training')}.json"
            if (log.stat().st_mtime_ns >= timing.stat().st_mtime_ns
                    and "QUANTOM_PHASE complete" in log.read_text().splitlines()):
                return "COMPLETE"
            return "PENDING"
        except OSError:
            return "PENDING"
    provenance = read_json(result / f"{stem}.json")
    if not compatible(provenance, args.backend, args.device):
        return "PENDING"
    compiled = args.backend in ("torch", "jax") and not args.no_compile
    metadata.update(compilation=("regions" if kind == "regions" else "regional") if compiled else "eager",
                    rng_dtype="float64")
    if kind == "regions" and args.backend == "torch":
        metadata["backward_region_timing"] = "synchronized_autograd_nodes"
    metric = "cpu_ms" if kind == "regions" else "wall_ms"
    if not complete_csv(result / f"{stem}.csv", metadata, args.iterations, "occurrence",
                        metric, "gan::training_iteration"):
        return "PENDING"
    if kind == "regions" and args.trace and not (result / f"{case_stem(args, 'trace')}.json").is_file():
        return "PENDING"
    if args.inductor_inspection:
        try:
            if "Output code" not in inspection_log(args).read_text():
                return "PENDING"
        except OSError:
            return "PENDING"
    return "COMPLETE"


def inspection_log(args):
    return result_directory(args) / f"{case_stem(args, 'inductor')}.log"


def clear_phase(args, kind):
    result = result_directory(args)
    stem = case_stem(args, kind)
    for suffix in (".csv", ".json", ".log"):
        (result / f"{stem}{suffix}").unlink(missing_ok=True)
    (result / f"oom_{stem}.json").unlink(missing_ok=True)
    if kind == "regions":
        (result / f"{case_stem(args, 'trace')}.json").unlink(missing_ok=True)
    if args.inductor_inspection:
        inspection_log(args).unlink(missing_ok=True)


def run_phases(args):
    result = result_directory(args)
    kinds = ["training"]
    if args.regions:
        kinds.append("regions")
    if args.diagnostics and args.backend in ("torch", "jax"):
        kinds.append("diagnostics")

    states = {kind: phase_state(args, kind) if args.resume or args.status_only else "PENDING"
              for kind in kinds}
    if states["training"] == "PENDING" and "diagnostics" in states:
        states["diagnostics"] = "PENDING"
    metadata = case_metadata(args)
    argv = [arg for arg in sys.argv if arg not in ("--diagnostics", "--regions", "--trace",
                                                    "--resume", "--status-only", "--retry-oom", "--inductor-inspection")]
    failures = []
    for kind in kinds:
        state = states[kind]
        if kind != "training" and states["training"] in ("OOM", "FAILED"):
            state = "BLOCKED"
        label = "inductor" if args.inductor_inspection else kind
        status(args.site, metadata["implementation"], args.events, label, state)
        if args.status_only or state != "PENDING":
            continue
        result.mkdir(parents=True, exist_ok=True)
        clear_phase(args, kind)
        if kind == "training" and not args.inductor_inspection:
            clear_phase(args, "diagnostics")
            if phase_state(args, "regions") != "COMPLETE" or not args.resume:
                clear_phase(args, "regions")
        stem = case_stem(args, kind)
        if kind == "diagnostics":
            code = diagnostic_run(result / f"{stem}.log", args.backend)
        else:
            command = [sys.executable, *argv, "--phase", kind]
            if kind == "regions" and args.trace:
                command.append("--trace")
            if args.inductor_inspection:
                env = os.environ.copy()
                env.pop("TORCHINDUCTOR_CACHE_DIR", None)
                env["TORCH_LOGS"] = "output_code,graph_breaks,recompiles"
                with inspection_log(args).open("w") as log:
                    code = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            else:
                code = subprocess.run(command).returncode
        if code == OOM_EXIT_CODE:
            if not (result / f"oom_{stem}.json").is_file():
                raise RuntimeError(f"{kind} returned OOM without a failure record")
            states[kind] = "OOM"
            if kind == "training" and not args.inductor_inspection:
                clear_phase(args, "regions")
                clear_phase(args, "diagnostics")
        elif code:
            for suffix in (".csv", ".json"):
                (result / f"{stem}{suffix}").unlink(missing_ok=True)
            states[kind] = "FAILED"
            failures.append(f"{kind} failed (exit {code}): {result / stem}")
        else:
            states[kind] = phase_state(args, kind)
            if states[kind] != "COMPLETE":
                states[kind] = "FAILED"
                failures.append(f"{kind}: missing or incomplete output: {result / stem}")
        status(args.site, metadata["implementation"], args.events, label, states[kind])
    if failures:
        raise RuntimeError("; ".join(failures))


def run_worker(args, parser):
    if args.backend == "jax":
        import jax
        from jax_backend.gan import select_device

        jax.config.update("jax_enable_compilation_cache", False)
        try:
            device = select_device(args.device)
        except (ValueError, RuntimeError) as exc:
            if oom_error(exc):
                raise
            parser.error(str(exc))
        with jax.default_device(device):
            run(args)
        return

    from loits import backend_status

    ok, reason = backend_status(args.backend, args.device)
    if not ok:
        message = f"backend={args.backend!r} unavailable for device={args.device!r}: {reason}"
        if oom_error(RuntimeError(message)):
            raise RuntimeError(message)
        parser.error(message)

    def execute():
        run(args, args.phase == "regions")

    if args.backend == "torch" and not args.no_compile and "TORCHINDUCTOR_CACHE_DIR" not in os.environ:
        with tempfile.TemporaryDirectory(prefix="quantom-inductor-") as cache:
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache
            execute()
    else:
        execute()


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
    parser.add_argument("--phase", choices=("training", "regions"), help=argparse.SUPPRESS)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--regions", action="store_true")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--retry-oom", action="store_true")
    parser.add_argument("--inductor-inspection", action="store_true")
    parser.add_argument("--list-backends", action="store_true")
    args = parser.parse_args()

    if args.list_backends:
        print_backends(args.device)
        return

    if not args.site:
        parser.error("--site is required for benchmark output (or set QUANTOM_SITE)")

    if args.events < 1 or args.grid_size < 2 or args.warmup < 0 or args.iterations < 1:
        parser.error("positive events/iterations, nonnegative warmup, and at least two grid points are required")

    if args.backend == "jax" and (args.regions or args.trace or args.phase == "regions"):
        parser.error("region profiling is not supported for JAX")

    if args.inductor_inspection and (args.backend != "torch" or args.no_compile or args.regions or args.diagnostics):
        parser.error("Inductor inspection requires compiled Torch without profiling or diagnostics")

    if not args.phase and not args.diagnostic_only:
        run_phases(args)
        return

    kind = "diagnostics" if args.diagnostic_only else args.phase
    marker = result_directory(args) / f"oom_{case_stem(args, kind)}.json"
    marker.unlink(missing_ok=True)
    try:
        run_worker(args, parser)
    except Exception as exc:
        if not oom_error(exc):
            raise
        record_oom(args, kind, exc)
        return OOM_EXIT_CODE


if __name__ == "__main__":
    sys.exit(main())
