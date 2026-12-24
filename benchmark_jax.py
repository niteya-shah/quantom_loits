import argparse
import csv
import os
import time
from pathlib import Path

import jax

from jax_backend.gan import JAXGANTrainer


def select_device(name):
    if name == "cpu":
        return jax.devices("cpu")[0]
    if name == "xpu":
        return jax.devices("oneapi")[0]
    return jax.devices("gpu")[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("jax-dynamic", "jax-static"), required=True)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--evolve-generator", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda", "xpu"), default="cpu")
    parser.add_argument("--events", type=int, default=10000)
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument("--cdf-points", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--site", default=os.environ.get("QUANTOM_SITE", ""))
    parser.add_argument("--experiment", choices=("fixed", "strong", "weak"), default="fixed")
    parser.add_argument("--output", default="results/training")
    args = parser.parse_args()
    if not args.site:
        parser.error("--site is required")
    if args.events < 1 or args.grid_size < 2 or args.cdf_points < 2 or args.iterations < 1 or args.warmup < 0:
        parser.error("positive events/iterations, nonnegative warmup, and at least two grid/CDF points are required")

    device = select_device(args.device)
    threads = len(os.sched_getaffinity(0)) if args.device == "cpu" else ""
    with jax.default_device(device):
        trainer = JAXGANTrainer(args.backend, args.events, args.grid_size, args.seed, args.cdf_points, compile=not args.no_compile)
        params = trainer.snapshot_generator_params()
        trainer.synchronize()
        samples = []
        for i in range(args.warmup + args.iterations):
            if not args.evolve_generator:
                trainer.restore_generator_params(params)
            trainer.synchronize()
            start = time.perf_counter()
            losses = trainer.step()
            jax.block_until_ready((losses, trainer.generated_events))
            trainer.synchronize()
            elapsed_ms = (time.perf_counter() - start) * 1000
            if i >= args.warmup:
                samples.append((elapsed_ms, int(trainer.generated_events)))

    output = Path(args.output) / args.site / args.experiment
    output.mkdir(parents=True, exist_ok=True)
    suffix = f"_t{threads}" if threads else ""
    implementation = args.backend + ("-eager" if args.no_compile else "")
    if args.evolve_generator:
        implementation += "-evolving"
    path = output / f"training_{implementation}_{args.device}_e{args.events}{suffix}.csv"
    metadata = dict(site=args.site, experiment=args.experiment, backend=args.backend,
                    implementation=implementation, generator_mode="evolving" if args.evolve_generator else "fixed", compilation="eager" if args.no_compile else ("regional" if args.backend == "jax-dynamic" else "full"), device=args.device, events=args.events,
                    threads=threads, grid_size=args.grid_size, warmup=args.warmup,
                    iterations=args.iterations, seed=args.seed, cdf_points=args.cdf_points, jax_version=jax.__version__)
    rows = [dict(metadata, region="gan::training_iteration", occurrence=i, wall_ms=t, generated_events=n)
            for i, (t, n) in enumerate(samples)]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
