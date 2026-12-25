import argparse
import csv
from pathlib import Path

import torch

from pytorch.gan import GANTrainer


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
    args = parser.parse_args()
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
        trainer.step()
        if i >= args.warmup:
            rows.append(dict(site=args.site, device=args.device, requested_events=args.events,
                             grid_size=args.grid_size, seed=args.seed, iteration=i - args.warmup,
                             **work, generated_events=int(trainer.generated_events)))
    output = Path(args.output) / args.site / f"workload_e{args.events}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
