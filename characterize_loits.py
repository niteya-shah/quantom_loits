import argparse
import csv
import json
import os
from pathlib import Path

from benchmark_training import native_threads, oom_error
from experiment_utils import (compatible, complete_csv, matches, package_versions,
                              read_json, status, write_provenance)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--events", type=int, default=100000)
    parser.add_argument("--grid-size", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="results/workload")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--status-only", action="store_true")
    parser.add_argument("--retry-oom", action="store_true")
    args = parser.parse_args()
    metadata = dict(site=args.site, device=args.device, requested_events=args.events,
                    grid_size=args.grid_size, seed=args.seed, warmup=args.warmup, iterations=args.iterations,
                    generator_discriminator_gradients="disabled")
    if args.device == "cpu":
        metadata["threads"] = native_threads("torch", args.device)
    output = Path(args.output) / args.site / f"workload_e{args.events}.csv"
    provenance = output.with_suffix(".json")
    marker = output.with_name(f"oom_{output.stem}.json")
    state = "PENDING"
    if args.resume or args.status_only:
        oom = read_json(marker)
        if (matches(oom, metadata) and oom.get("status") == "OOM"
                and compatible(oom, "torch", args.device) and not args.retry_oom):
            state = "OOM"
        elif (compatible(read_json(provenance), "torch", args.device)
              and complete_csv(output, metadata, args.iterations, "iteration", "allocated_events")):
            state = "COMPLETE"
    status(args.site, "torch", args.events, "workload", state)
    if args.status_only or state != "PENDING":
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    for path in (output, provenance, marker):
        path.unlink(missing_ok=True)
    try:
        run(args, metadata, output)
    except Exception as exc:
        if not oom_error(exc):
            raise
        marker.write_text(json.dumps(dict(metadata, status="OOM", error=str(exc),
                            packages=package_versions(), modules=os.environ.get("LOADEDMODULES", ""),
                            runtime_env={key: os.environ[key] for key in os.environ if key.startswith("ZE_")}),
                            indent=2) + "\n")
        status(args.site, "torch", args.events, "workload", "OOM")
        return
    status(args.site, "torch", args.events, "workload", "COMPLETE")


def run(args, metadata, output):
    import torch
    from pytorch.gan import GANTrainer

    if args.device == "cpu":
        torch.set_num_threads(int(metadata["threads"]))
    trainer = GANTrainer("torch", args.device, args.events, args.grid_size, compile=False, seed=args.seed)
    rows = []
    for i in range(args.warmup + args.iterations):
        with torch.no_grad():
            weights = trainer.theory(trainer.params)[4]
            counts = (weights.abs() * args.events).to(torch.int64).flatten()
            allocated = int(counts.sum())
            maximum = int(counts.max())
            cells = counts.numel()
            padded = cells * maximum
            work = dict(cells=cells, nonempty_cells=int((counts > 0).sum()), allocated_events=allocated,
                        max_cell_events=maximum, mean_cell_events=allocated / cells,
                        cell_count_cv=float(counts.double().std(unbiased=False)) / (allocated / cells) if allocated else 0,
                        padded_slots=padded, padding_amplification=padded / allocated if allocated else 0)
        trainer.synchronize(trainer.step())
        if i >= args.warmup:
            rows.append(dict(metadata, iteration=i - args.warmup,
                             **work, generated_events=int(trainer.generated_events)))
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    write_provenance(output.with_suffix(".json"), trainer.device, "torch")


if __name__ == "__main__":
    main()
