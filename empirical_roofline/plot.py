import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


DATA = Path(__file__).with_name("data")
HARDWARE = {
    "cpu": ("EPYC 7513 (64 cores)", "#161616"),
    "nvidia": ("NVIDIA H200", "#20a33c"),
    "amd": ("AMD MI300A", "#e32e35"),
    "intel": ("INTEL PVC", "#1674e8"),
}
IMPLEMENTATIONS = {
    "torch": ("Compiled PyTorch", "o"),
    "triton": ("Triton", "s"),
}


def read_rows(paths):
    for path in paths:
        with path.open() as f:
            yield from csv.DictReader(f)


def draw(ax, platform, roof, points, layout):
    _, color = HARDWARE[platform]
    bw, peak = float(roof["bandwidth_gb_s"]), float(roof["compute_gflops"])
    x = np.array([0.06, peak / bw, 60.0])
    ax.loglog(x, np.minimum(x * bw, peak), color=color, lw=2, zorder=3)
    for row in points:
        backend = row["implementation"]
        _, marker = IMPLEMENTATIONS[backend]
        intensity, rate = float(row["flop_per_byte"]), float(row["gflops"])
        limit = min(bw * intensity, peak)
        ax.vlines(intensity, rate, limit, color=color, linestyle=":", lw=1.35, zorder=2.5)
        ax.scatter(intensity, rate, s=83, color=color, marker=marker,
                   edgecolor="black", linewidth=.7, zorder=5)
        offset, ha, va = (9, -5), "left", "top"
        if layout == "overlay" and (platform, backend) == ("amd", "torch"):
            offset, ha, va = (-9, 0), "right", "center"
        if (platform, backend) in (("nvidia", "triton"), ("amd", "triton")):
            offset, ha, va = (9, 0), "left", "center"
        ax.annotate(f"{100 * rate / limit:.1f}%", (intensity, rate), xytext=offset,
                    textcoords="offset points", ha=ha, va=va,
                    fontsize=9.5, color=color, zorder=6)
    if layout == "panels":
        ax.set_title(HARDWARE[platform][0], pad=10)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--points", type=Path, nargs="+", default=[DATA / "points.csv"])
    p.add_argument("--ceilings", type=Path, nargs="+", default=[DATA / "ceilings.csv"])
    p.add_argument("--layout", choices=["overlay", "panels"], default="overlay")
    p.add_argument("--backend", nargs="+", choices=list(IMPLEMENTATIONS))
    p.add_argument("--out", type=Path, nargs="+")
    a = p.parse_args()
    selected = a.backend or list(IMPLEMENTATIONS)
    rows = [r for r in read_rows(a.points) if r["implementation"] in selected]
    roofs = {r["platform"]: r for r in read_rows(a.ceilings)}
    platforms = [k for k in HARDWARE if any(r["platform"] == k for r in rows)]
    if not platforms:
        p.error("no matching roofline points")
    plt.rcParams.update({
        "font.family": "serif", "font.size": 11, "mathtext.fontset": "dejavuserif",
        "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "axes.linewidth": 1.0, "pdf.fonttype": 42,
        "xtick.direction": "out", "ytick.direction": "out",
    })
    overlay = a.layout == "overlay"
    count = 1 if overlay else len(platforms)
    fig, axes = plt.subplots(1, count, figsize=(7.6, 5.2) if overlay else (3.8 * count, 4.5),
                             sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    for i, platform in enumerate(platforms):
        draw(axes[0 if overlay else i], platform, roofs[platform],
             [r for r in rows if r["platform"] == platform], a.layout)
    for ax in axes:
        ax.set(xlim=(.06, 60), ylim=(1, 1e5), xlabel="Arithmetic intensity (FLOP/byte)")
        ax.grid(which="major", color="#cccccc", alpha=.55, lw=.7)
        ax.tick_params(which="major", length=5, width=1)
        ax.tick_params(which="minor", length=3, width=.75)
    axes[0].set_ylabel("Achieved performance (GFLOP/s)")
    if overlay:
        handles = [Line2D([0], [0], color=HARDWARE[k][1], lw=2.2, label=HARDWARE[k][0])
                   for k in platforms]
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.74, .28),
                   ncol=len(handles), frameon=False, fontsize=10.3,
                   handlelength=1.6, columnspacing=1.25, ncols=2)
    markers = [Line2D([0], [0], color="black", marker=marker, markerfacecolor="#999999",
                      markersize=7.5, linestyle="none", label=label)
               for key, (label, marker) in IMPLEMENTATIONS.items()
               if key in {r["implementation"] for r in rows}]
    fig.legend(handles=markers, loc="upper center",
               bbox_to_anchor=(.73, .35 if overlay else .98),
               ncol=len(markers), frameon=False, fontsize=10.3)
    if overlay:
        fig.subplots_adjust(left=.135, right=.985, bottom=.125, top=.82)
    else:
        fig.subplots_adjust(left=.065, right=.99, bottom=.19, top=.76, wspace=.12)
    outputs = a.out or [Path("results/empirical_roofline") / f"roofline-{a.layout}.{ext}"
                        for ext in ("pdf", "png")]
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.08)
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
