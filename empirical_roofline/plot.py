import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--points", type=Path, nargs="+", required=True)
    p.add_argument("--ceilings", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    rows=defaultdict(list)
    for path in a.points:
        for row in csv.DictReader(path.open()):
            rows[row["platform"]].append(row)
    roofs={r["platform"]:r for file in a.ceilings for r in csv.DictReader(file.open())}
    fig, axes = plt.subplots(1,len(rows), figsize=(4.1*len(rows),3.8), squeeze=False)
    for ax, (platform, points) in zip(axes[0], rows.items()):
        roof=roofs[platform]
        bw, peak=float(roof["bandwidth_gb_s"]),float(roof["compute_gflops"])
        intensity=[float(r["flop_per_byte"]) for r in points]
        x=np.geomspace(min(min(intensity),peak/bw)/4,max(max(intensity),peak/bw)*4,300)
        ax.loglog(x,np.minimum(bw*x,peak),color="black",label="Measured roof")
        for r in points:
            ax.scatter(float(r["flop_per_byte"]),float(r["gflops"]),label=r["implementation"])
        ax.set_title(platform)
        ax.set_xlabel("FLOP/byte")
        ax.set_ylabel("GFLOP/s")
        ax.grid(alpha=.25,which="both")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out,bbox_inches="tight")


if __name__ == "__main__":
    main()
