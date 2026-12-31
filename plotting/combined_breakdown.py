from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from plotting.common import (STAGES, fixed_resource_events, fixed_resource_series,
                             load_rows, per_iteration_stage_samples, training_samples)
from plotting.plot_fixed_resource import (_plot_breakdown, _gpu_device_columns,
                                          _cpu_implementation_label, _gpu_implementation_label)
from plotting.plotting_tools import event_legend, stage_legend


def generate(root, output):
    output = Path(output).with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = [p for p in (Path(root)/"training").glob("*/fixed/*.csv")
             if p.name.startswith(("training_", "regions_"))]
    rows = load_rows(paths)
    rows = [r for r in rows if r["site"] != "pinwheel" or r["backend"] == "cpp" or str(r["threads"]) == "64"]
    samples = per_iteration_stage_samples(rows)
    timings = training_samples(rows)
    cpu = [k for k in fixed_resource_series(rows, True) if any(key == k for key, _ in samples)]
    gpu = [k for k in fixed_resource_series(rows, False) if any(key == k for key, _ in samples)]
    events = fixed_resource_events(cpu + gpu, samples, timings)
    assert events == [10**i for i in range(4, 8)]
    assert len(cpu) == 6 and len(gpu) == 14
    assert all(len(samples[(k,e)]["total"]) == 20 for k in cpu+gpu for e in events)

    mpl.rcParams["hatch.linewidth"] = 0.15
    colors = [plt.get_cmap("tab20")(idx) for idx in range(len(STAGES))]
    stage_handles = stage_legend([stage for stage, _ in STAGES], colors)
    fig = plt.figure(figsize=(7.08, 3.20), dpi=400)
    gs = fig.add_gridspec(2, 3, left=.060, right=.866, bottom=.18, top=.95,
                          hspace=.26, wspace=.05, height_ratios=[1, 1], width_ratios=[5, 5, 4])
    axes = [fig.add_subplot(gs[0, :])]
    axes.extend(fig.add_subplot(gs[1, i], sharey=axes[0]) for i in range(3))
    titles = ["AMD EPYC 7513 · 64 threads", "NVIDIA H200", "AMD MI300A", "Intel PVC"]
    columns = [cpu] + [series for _, series in _gpu_device_columns(gpu)]
    for i, (ax, series, title) in enumerate(zip(axes, columns, titles)):
        _plot_breakdown(ax, series, events, samples, colors, cluster_width=.82 if i == 0 else .74)
        ax.set_title(title, fontsize=8.3, pad=1.8)
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, which="major", linewidth=.45, alpha=.65)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        labels = [(_cpu_implementation_label(k) if i == 0 else _gpu_implementation_label(k)) for k in series]
        labels = ["Triton" if s == "triton" else "Serial C++" if s == "C++" else s for s in labels]
        ax.set_xticks(range(len(series)), labels, rotation=0 if i == 0 else 40,
                      ha="center", fontsize=7.2)
        ax.tick_params(axis="x", length=0, pad=1.8 if i == 0 else 3.0)
        ax.tick_params(axis="y", labelsize=7.2)
        ax.set_xlim(-.49, len(series)-.51)
        if i in (2, 3):
            ax.tick_params(axis="y", labelleft=False)
        else:
            ax.set_ylabel("LOITS time (%)", fontsize=7.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_linewidth(.55)

    def stage_group(prefix):
        handles = [h for h in stage_handles if h.get_label().startswith(prefix)][::-1]
        return handles, [h.get_label().removeprefix(prefix) for h in handles]

    y = .965
    for prefix, title in [("B: ", "Backward"), ("F: ", "Forward"), ("", "Event count")]:
        handles, labels = stage_group(prefix) if prefix else (event_legend(events), None)
        if labels is None:
            labels = [h.get_label() for h in handles]
        legend = fig.legend(handles, labels, title=title, fontsize=6.5, title_fontsize=7.0,
                            loc="upper left", bbox_to_anchor=(.869,y), frameon=True,
                            borderpad=.25, labelspacing=.22, handlelength=1.25,
                            handletextpad=.4, borderaxespad=0)
        fig.canvas.draw()
        y = legend.get_window_extent().transformed(fig.transFigure.inverted()).y0-.006
    fig.savefig(output,dpi=400,bbox_inches="tight",pad_inches=.027)
    plt.close(fig)
