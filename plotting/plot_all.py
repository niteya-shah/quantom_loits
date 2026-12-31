import argparse
import csv
import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, NullLocator

EVENTS = [10**i for i in range(4, 8)]
THREADS = [2**i for i in range(8)]
SITES = {"pinwheel": "AMD EPYC 7513", "mercury": "NVIDIA H200",
         "odyssey": "AMD MI300A", "aurora": "Intel PVC"}
NATIVE = ["cpp", "openmp", "torch", "triton", "acpp", "dpcpp"]
MODES = ["torch-eager", "torch", "jax-eager", "jax"]
STYLES = {
    "cpp": ("Serial C++", "#525B66", "x", "--"),
    "openmp": ("OpenMP", "#B77C16", "D", "-."),
    "torch": ("PyTorch", "#2464A6", "o", "-"),
    "triton": ("Triton", "#168378", "s", "-"),
    "acpp": ("AdaptiveCpp", "#769238", "^", "--"),
    "dpcpp": ("DPC++", "#7955A6", "v", "-."),
    "jax": ("JAX", "#BF4D75", "P", "--"),
    "torch-eager": ("PyTorch eager", "#2464A6", "o", ":"),
    "jax-eager": ("JAX eager", "#BF4D75", "P", ":"),
}
from plotting.common import STAGES, FORWARD_STAGES
from plotting.combined_breakdown import generate as original_breakdown

REGIONS = {region: i for i, (_, regions) in enumerate(STAGES) for region in regions}
JAX_REGIONS = {"allocation", "dense_events", "theory", "discriminator_loss", "generator_term", "adam_step"}

plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 8.5,
    "axes.labelsize": 8.5, "axes.titlesize": 9.2, "axes.titleweight": "medium",
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.linewidth": .65,
    "axes.edgecolor": "#737D87", "axes.labelcolor": "#26323D",
    "text.color": "#26323D", "xtick.color": "#48535E", "ytick.color": "#48535E",
    "lines.linewidth": 1.45, "lines.markersize": 4.5,
    "figure.dpi": 400, "savefig.dpi": 400, "hatch.linewidth": .45,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 1.6, "ytick.major.pad": 1.6, "axes.labelpad": 1.8,
})

def short(name):
    return name.split("-")[0] if name.startswith(("acpp-", "dpcpp-")) else name


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def diagnostics(log, implementation):
    phase = ""
    count = Counter()
    seen = Counter()
    for line in log.splitlines():
        if line.startswith("QUANTOM_PHASE "):
            phase = line.split()[-1]
        if implementation.startswith("torch"):
            if phase == "measurement" and "Recompiling function " in line:
                count["repeats"] += 1
        else:
            m = re.search(r"\bCompiling (?:jit\(([^)]+)\)|([^ ]+))", line)
            if m:
                name = m.group(1) or m.group(2)
                if phase == "measurement":
                    count["all"] += 1
                    if name in JAX_REGIONS and seen[name]:
                        count["repeats"] += 1
                seen[name] += 1
    return count


def load(path):
    training, profiles, diagnostic, workload, metadata, oom = {}, {}, {}, {}, {}, set()
    root = Path(path)
    paths = sorted(p for folder in ("training", "workload") for p in (root/folder).rglob("*") if p.is_file())
    for p in paths:
        rel = p.relative_to(root).as_posix()
        if re.fullmatch(r"workload/[^/]+/workload_e\d+\.csv", rel):
            rows = read_csv(p)
            assert len(rows) == 20
            workload[(rows[0]["site"], int(rows[0]["requested_events"]))] = rows
            continue
        m = re.fullmatch(r"training/([^/]+)/(fixed|strong|weak)/(training|regions|diagnostics|oom_training)_(.+)_(cpu|cuda|xpu)_e(\d+)(?:_t(\d+))?\.(csv|json|log)", rel)
        if not m:
            continue
        site, exp, phase, impl, device, events, threads, ext = m.groups()
        impl = short(impl)
        key = (site, exp, impl, int(events), int(threads or 0))
        if phase == "oom_training" and ext == "json":
            assert json.loads(p.read_text())["status"] == "OOM"
            oom.add(key)
        elif phase == "training" and ext == "json":
            metadata[key] = json.loads(p.read_text())
        elif phase == "diagnostics" and ext == "log":
            diagnostic[key] = diagnostics(p.read_text(), impl)
        elif phase in ("training", "regions") and ext == "csv":
            rows = read_csv(p)
            roots = sorted((r for r in rows if r["region"] == "gan::training_iteration"), key=lambda r: int(r["occurrence"]))
            assert len(roots) == 20 and all(r["warmup"] == "5" for r in rows), p
            assert sorted(int(r["occurrence"]) for r in roots) == list(range(20)), p
            if phase == "training":
                training[key] = np.array([float(r["wall_ms"]) for r in roots])
            else:
                assert all(r["region_timing"] == "synchronized_wall" for r in rows), p
                assert len({r["event_id"] for r in rows}) == len(rows), p
                stages = np.zeros((len(roots), len(STAGES)))
                by_id = {r["event_id"]: r for r in rows}
                root_ids = {r["event_id"]: i for i, r in enumerate(roots)}
                for r in rows:
                    name = r["region"]
                    if not name.startswith(("loits::forward::", "loits::backward::")):
                        continue
                    assert name in REGIONS, (p, name)
                    parent = r
                    while parent["event_id"] not in root_ids and parent["parent_event_id"] in by_id:
                        parent = by_id[parent["parent_event_id"]]
                    idx = root_ids.get(parent["event_id"])
                    if idx is None:
                        matches = [i for i, root in enumerate(roots)
                                   if float(root["start_us"]) <= float(r["start_us"])
                                   and float(r["end_us"]) <= float(root["end_us"])]
                        assert len(matches) == 1, (p, name)
                        idx = matches[0]
                    stages[idx, REGIONS[name]] += float(r["cpu_ms"])
                iteration_loits = stages.sum(axis=1)
                total = st.mean(float(r["cpu_ms"]) for r in roots)
                assert iteration_loits.mean() <= total * 1.01, p
                profiles[key] = (stages.mean(axis=0), total, iteration_loits.std(ddof=1))
    assert len(training) == 254 and len(oom) == 3 and len(profiles) == 100, (len(training), len(oom), len(profiles))
    return training, profiles, diagnostic, workload, metadata, oom


def key(site, impl, events, threads=64, experiment="fixed"):
    return site, experiment, impl, events, (1 if impl == "cpp" else threads) if site == "pinwheel" else 0


GRID = "#E3E8ED"
INK = "#26323D"
FOLDER = {2: "02_workflow_breakdown", 3: "03_fixed_resource", 4: "04_cpu_scaling",
          5: "05_loits_breakdown"}
FWD = len(FORWARD_STAGES)
LOITS_COLOR = STYLES["torch"][1]
GENERATOR_COLOR = "#75AEB7"
DISCRIMINATOR_COLOR = "#D9E0E7"


def axis(title, width=3.45, height=2.20, left=.47, bottom=.40, top=.26, right=.09):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.subplots_adjust(left=left / width, right=1-right / width,
                        bottom=bottom / height, top=1-top / height)
    ax.set_title(title, loc="left", pad=7)
    ax.grid(axis="y", color=GRID, linewidth=.6)
    return fig, ax


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / (name + ".png"), dpi=400, bbox_inches="tight", pad_inches=.027)
    plt.close(fig)


def line_args(impl):
    label, color, mark, style = STYLES[impl]
    return dict(label=label, color=color, marker=mark, linestyle=style,
                markerfacecolor="white" if impl in ("acpp", "dpcpp", "jax", "cpp") else color,
                markeredgecolor=color, markeredgewidth=.95)


def line(ax, x, y, impl, **kwargs):
    params = line_args(impl)
    params.update(kwargs)
    ax.plot(x, y, **params)


def events_axis(ax):
    ax.set_xscale("log")
    ax.set_xticks(EVENTS, [rf"$10^{i}$" for i in range(4, 8)])
    ax.set_xlim(8e3, 1.25e7)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Requested events")


def power_ticks(ax, low, high):
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ax.yaxis.set_major_formatter(LogFormatterMathtext())
    ax.yaxis.set_minor_locator(NullLocator())


def legend_handles(impls):
    return [Line2D([0], [0], **line_args(i)) for i in impls]


DEVICE_LABELS = {"pinwheel": "CPU (64T)", "mercury": "H200", "odyssey": "MI300A", "aurora": "PVC"}
GROUPS = {site: np.arange(4) + j*4.30 for j, site in enumerate(SITES)}


def grouped_axis(ax, groups, title_offset=1.012):
    x = np.concatenate(list(groups.values()))
    ax.set_xlim(-.48, x[-1]+.48)
    ax.set_xticks(x, [rf"$10^{i}$" for i in range(4, 8)] * 4)
    for site, positions in groups.items():
        ax.text(positions.mean(), title_offset, DEVICE_LABELS[site], transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8.7, fontweight="medium")
    ax.set_xlabel("Requested events")


def ms_label(value):
    return (f"{value:.1f}ms" if value < 10 else f"{value:.0f}ms") if value < 1000 else f"{value/1000:.2f}s"


def gan_breakdown(root):
    grouped = {}
    for site in SITES:
        for events in EVENTS:
            device = {"pinwheel":"cpu","mercury":"cuda","odyssey":"cuda","aurora":"xpu"}[site]
            suffix = "_t64" if site == "pinwheel" else ""
            name = f"training/{site}/fixed/regions_torch_{device}_e{events}{suffix}.csv"
            rows = read_csv(Path(root)/name)
            ids = {r["event_id"]:r for r in rows}
            counts = Counter()
            times = Counter()
            for r in rows:
                region = r["region"]
                ms = float(r["cpu_ms"])
                counts[region] += 1
                if region in ("gan::training_iteration","gan::discriminator_step","gan::generator_step"):
                    times[region] += ms
                elif region.startswith("loits::forward::"):
                    parent = ids[r["parent_event_id"]]["region"]
                    assert parent in ("gan::discriminator_step","gan::generator_step")
                    times["loits "+parent] += ms
                elif region.startswith("loits::backward::"):
                    times["loits gan::generator_step"] += ms
            assert counts["gan::training_iteration"] == counts["gan::discriminator_step"] == counts["gan::generator_step"] == 20
            d, g = times["gan::discriminator_step"], times["gan::generator_step"]
            dl, gl = times["loits gan::discriminator_step"], times["loits gan::generator_step"]
            assert 0 <= dl <= d and 0 <= gl <= g
            assert 0 <= (times["gan::training_iteration"] - d - g) / times["gan::training_iteration"] < .01
            grouped[site,events] = np.array([dl+gl,g-gl,d-dl])/20
    return grouped


def workflow(profiles, folder, root):
    data = gan_breakdown(root)
    colors = [LOITS_COLOR, GENERATOR_COLOR, DISCRIMINATOR_COLOR]
    fig, ax = axis("", width=7.08, height=2.12, left=.56, top=.28, bottom=.40, right=.04)
    for site, x in GROUPS.items():
        values = np.array([data[site,e] for e in EVENTS])
        for j,e in enumerate(EVENTS):
            assert np.isclose(values[j,0],profiles[key(site,"torch",e)][0].sum())
        totals = values.sum(axis=1)
        fractions = values/totals[:,None]*100
        bottom = np.zeros(len(x))
        for k, color in enumerate(colors):
            heights = fractions[:,k]
            ax.bar(x,heights,width=.82,bottom=bottom,color=color,zorder=3)
            for j,pct in enumerate(heights):
                if pct >= 10 or (k==0 and pct>=8):
                    ax.text(x[j],bottom[j]+pct/2,f"{pct:.0f}%",ha="center",va="center",
                            fontsize=6.7,color="white" if k==0 else INK,zorder=4)
                elif k==0:
                    ax.text(x[j],pct+1.8,f"{pct:.1f}%",ha="center",va="bottom",
                            fontsize=7.0,color=LOITS_COLOR,zorder=4)
            bottom += heights
        for j,total in enumerate(totals):
            ax.text(x[j],102.4,ms_label(total),ha="center",va="bottom",fontsize=6.7,color=INK)
    ax.set_ylim(0,115)
    ax.set_yticks([0,25,50,75,100])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:g}%"))
    ax.set_ylabel("Training time share")
    grouped_axis(ax, GROUPS, title_offset=1.035)
    ax.set_xlim(-.55, GROUPS["aurora"][-1]+.55)
    ax.xaxis.set_label_coords(.5,-.19)
    ax.xaxis.label.set_verticalalignment("center")
    legend = ax.legend(handles=[Patch(facecolor=c,label=n) for c,n in zip(colors,["LOITS","Generator","Discriminator"])],
                     loc="center right",bbox_to_anchor=(1,-.19),ncol=3,frameon=False,fontsize=7.6,
                     handlelength=1.2,handletextpad=.35,columnspacing=.85,borderaxespad=0)
    fig.canvas.draw()
    assert not legend.get_window_extent().overlaps(ax.xaxis.label.get_window_extent())
    save(fig,folder,"workflow")


def fixed(profiles, folder):
    fig, ax = axis("", width=7.08, height=2.10, left=.43, top=.20, bottom=.32, right=.035)
    for site, x in GROUPS.items():
        impls = [i for i in NATIVE if all(key(site, i, e) in profiles for e in EVENTS)]
        width = .84 / len(impls)
        for j, impl in enumerate(impls):
            values = [profiles[key(site, impl, e)][0].sum() for e in EVENTS]
            errors = [profiles[key(site, impl, e)][2] for e in EVENTS]
            ax.bar(x + (j - (len(impls)-1)/2) * width, values,
                   width=width * .94, color=STYLES[impl][1], edgecolor="white", linewidth=.25,
                   yerr=errors, error_kw={"ecolor": INK, "elinewidth": .7, "capsize": 1.45, "capthick": .7})
    grouped_axis(ax, GROUPS, title_offset=1.022)
    ax.set_xlim(-.47, GROUPS["aurora"][-1]+.47)
    power_ticks(ax,.7,18000)
    ax.set_ylabel("LOITS time (ms)")
    ax.legend(handles=[Patch(facecolor=STYLES[i][1], label=STYLES[i][0]) for i in NATIVE],
              loc="upper right",ncol=6,fontsize=7.3,handlelength=1.1,handletextpad=.35,
              columnspacing=.7,frameon=True,framealpha=1,edgecolor="none",borderaxespad=.4)
    save(fig,folder,"runtime")


def cpu_scaling(training, folder):
    serial=training[key("pinwheel","cpp",100000,1,"strong")].mean()
    for kind in ("strong","weak"):
        fig,ax=axis("",left=.40,top=.025,bottom=.30,right=.025,height=1.81)
        for impl in NATIVE[1:]+["jax"]:
            y=np.array([training[key("pinwheel",impl,100000 if kind=="strong" else t*10000,t,kind)].mean() for t in THREADS])
            line(ax,THREADS,serial/y if kind=="strong" else y/y[0],impl)
        ax.set_xscale("log",base=2)
        ax.set_xticks(THREADS,[str(t) for t in THREADS])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(.90,142)
        ax.axvspan(64,142,facecolor="#EEF2F5",zorder=0,edgecolor="none")
        ax.axhline(1,color="#8A959E",linewidth=.85,linestyle=":",zorder=1)
        ax.text(96,.975,"SMT",transform=ax.get_xaxis_transform(),ha="center",va="top",fontsize=7.5,color="#65727E")
        if kind=="strong":
            ax.set_ylim(0,6.05)
            ax.set_yticks(range(7))
            ax.set_ylabel("Speedup vs. Serial C++")
        else:
            ax.set_yscale("log",base=2)
            ax.set_ylim(.59,64)
            ax.set_yticks([1,2,4,8,16,32,64],["1","2","4","8","16","32","64"])
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_ylabel("Normalized runtime ($T_p/T_1$)")
        ax.set_xlabel("Hardware threads")
        ax.legend(loc="upper left",ncol=1,fontsize=6.9,handlelength=1.3,
                  handletextpad=.32,labelspacing=.22,columnspacing=.7,borderpad=.24,frameon=True,
                  framealpha=1,edgecolor="#D9E0E7")
        save(fig,folder,kind)


def smt(training,folder):
    fig,ax=axis("",left=.40,top=.025,bottom=.30,right=.025,height=1.81)
    for impl in NATIVE[1:]:
        ratio=[training[key("pinwheel",impl,e,128)].mean()/training[key("pinwheel",impl,e,64)].mean() for e in EVENTS]
        line(ax,EVENTS,ratio,impl)
    events_axis(ax)
    ax.set_xlim(9e3,1.11e7)
    ax.set_ylim(.94,1.60)
    ax.axhline(1,color="#8A959E",linestyle=":",linewidth=.85)
    ax.set_ylabel("Runtime ratio ($T_{128}/T_{64}$)")
    ax.legend(loc="upper right",ncol=2,fontsize=6.9,handlelength=1.3,
              handletextpad=.32,labelspacing=.22,columnspacing=.7,borderpad=.24,
              frameon=True,framealpha=1,edgecolor="#D9E0E7")
    save(fig,folder,"cpu_smt")


def fmt(n):
    if n<10:return f"{n:.3f}"
    if n<100:return f"{n:.2f}"
    if n<1000:return f"{n:.1f}"
    return f"{n:.0f}"


def table(path,headers,rows,caption,label,wide=False,align=None,size=r"\footnotesize",padding=3):
    env="table*" if wide else "table"
    width=r"\textwidth" if wide else r"\columnwidth"
    align=align or "l"+"r"*(len(headers)-1)
    lines=[rf"\begin{{{env}}}[pos=!t]",r"\centering",size,rf"\setlength{{\tabcolsep}}{{{padding}pt}}",
           rf"\caption{{{caption}}}",rf"\label{{{label}}}",
           rf"\begin{{tabular*}}{{{width}}}{{@{{\extracolsep{{\fill}}}}{align}@{{}}}}",
           r"\toprule"," & ".join(headers)+r" \\",r"\midrule"]
    if path.stem in {"tab4_frameworks", "tabA4_profiles", "tabA5_cpu_threads", "tabA6_frameworks_full", "tabA7_gpu_times"}:
        rows = [[re.sub(r"(?<=[0-9}])\s*/\s*(?=[0-9]|\\textbf\{)", lambda _: r"\,/\,", cell)
                 for cell in row] for row in rows]
    lines += [" & ".join(row)+r" \\" if row else r"\addlinespace[2pt]" for row in rows]
    lines += [r"\bottomrule",r"\end{tabular*}",rf"\end{{{env}}}"]
    path.write_text("\n".join(lines)+"\n")


def main_tables(folder,training,profiles,diag,workload,metadata,oom,sloc):
    (folder/"tab3_roofline.tex").unlink(missing_ok=True)
    table(folder/"tab1_hardware.tex",["System","Device","Allocation","FP64","BW"],
          [["Pinwheel","AMD EPYC 7513","64C/128T","--","--"],["Mercury","NVIDIA H200","1 GPU","30.0","4.8"],
           ["Odyssey","AMD MI300A","1 APU","61.3","5.3"],["Aurora","Intel PVC 1550","1 tile","26.0","1.64"]],
          "Hardware used in the evaluation, including theoretical GPU vector FP64 rate (TFLOP/s) and memory bandwidth (TB/s) for the allocated resource.",
          "tab:hardware",align="lllrr",padding=2)
    rows=[]
    for e in EVENTS:
        r=workload["mercury",e]
        med=lambda n:st.median(float(x[n]) for x in r)
        rows.append([rf"$10^{int(np.log10(e))}$",f"{med('generated_events'):,.0f}",
                     f"{med('nonempty_cells')/med('cells')*100:.1f}",f"{med('cell_count_cv'):.2f}",
                     f"{med('padding_amplification'):.2f}",str(len({x['generated_events'] for x in r}))])
    table(folder/"tab2_workload.tex",["Events","Generated",r"Active (\%)","CV","Pad.","Shapes"],rows,
          r"LOITS workload characterization on H200 (9,801 cells; medians over 20 iterations). Pad. denotes padded slots divided by allocated events; Shapes counts distinct generated event counts.",
          "tab:workload")
    # Each runtime cell has three independent summary statistics from the timed run.
    rows=[]
    compact=[]
    for site in SITES:
        if rows:rows.append([])
        for j,e in enumerate(EVENTS):
            valid={i:training[key(site,i,e)] for i in MODES if key(site,i,e) in training}
            best_min=min(valid,key=lambda i:valid[i].min())
            best_med=min(valid,key=lambda i:np.median(valid[i]))
            cells=[]
            for i in MODES:
                if i not in valid:
                    assert key(site,i,e) in oom
                    cells.append("OOM")
                    continue
                a=valid[i];parts=[fmt(a.min()),fmt(np.median(a)),fmt(a.mean())]
                if i==best_min:parts[0]=r"\textbf{"+parts[0]+"}"
                if i==best_med:parts[1]=r"\textbf{"+parts[1]+"}"
                cells.append("/".join(parts))
            d={"pinwheel":"CPU (64T)","mercury":"H200","odyssey":"MI300A","aurora":"PVC"}[site]
            rows.append([d if j==0 else "",rf"$10^{int(np.log10(e))}$",*cells])
            if e in (EVENTS[0], EVENTS[-1]):
                selected={i:valid[i] for i in ("torch","jax") if i in valid}
                best_min=min(selected,key=lambda i:selected[i].min())
                best_med=min(selected,key=lambda i:np.median(selected[i]))
                compact_cells=[]
                for i in ("torch","jax"):
                    if i not in selected:
                        compact_cells.append("OOM")
                        continue
                    a=selected[i]
                    parts=[fmt(a.min()),fmt(np.median(a))]
                    if i==best_min:parts[0]=r"\textbf{"+parts[0]+"}"
                    if i==best_med:parts[1]=r"\textbf{"+parts[1]+"}"
                    compact_cells.append("/".join(parts))
                compact.append([d if j==0 else "",rf"$10^{int(np.log10(e))}$",*compact_cells])
    table(folder/"tabA6_frameworks_full.tex",["Device","Events","PyTorch eager","PyTorch compiled","JAX eager","JAX compiled"],rows,
          "Minimum/median/mean GAN iteration time (ms), over 20 measurements following five warmups. The best minimum and median in each row are bold. OOM denotes an out-of-memory failure. The minimum is an observed best case, not an independently measured compilation-free execution.",
          "tab:frameworks_full",wide=True,align="llrrrr")
    table(folder/"tab4_frameworks.tex",["Device","Events","PyTorch","JAX"],compact,
          "Minimum/median GAN iteration time (ms) for compiled PyTorch and JAX at the smallest and largest workloads. OOM denotes an out-of-memory failure.",
          "tab:frameworks",align="llrr",padding=2)
    rows=[]
    for e in EVENTS:
        cells=[]
        for impl,field in [("torch","repeats"),("jax","repeats"),("jax","all"),("jax-eager","all")]:
            v=[d[field] for (s,exp,i,n,t),d in diag.items() if exp=="fixed" and i==impl and n==e and t!=128]
            assert v
            cells.append(str(v[0]) if min(v)==max(v) else f"{min(v)}--{max(v)}")
        rows.append([rf"$10^{int(np.log10(e))}$",*cells])
    table(folder/"tab5_compilation.tex",["Events","Repeats","Region repeats","All","All"],rows,
          "Compilation events after warmup. Counts are identical across successful configurations.",
          "tab:compilation",padding=2)
    p=folder/"tab5_compilation.tex"
    p.write_text(p.read_text().replace("Events & Repeats",r"& PyTorch & \multicolumn{2}{c}{JAX} & JAX eager \\"+"\n"+r"\cmidrule(lr){2-2}\cmidrule(lr){3-4}\cmidrule(l){5-5}"+"\nEvents & Repeats"))
    table(folder/"tab6_gemm.tex",["Operation","H200","MI300A"],
          [[r"$64\times64$ weight gradient","3.073","614.916"],[r"$64\times2$ weight gradient","1.494","614.481"],
           [r"$1\times64$ weight gradient","1.194","4.020"],["Forward GEMM","3.014","4.479"]],
          "Standalone weight-gradient and forward GEMM timings (ms).","tab:gemm")
    rows=[["Serial C++" if r["implementation"]=="C++" else r["implementation"],
           *[f"{r[f'{x}_sloc']}/{r[f'{x}_tokens']}" for x in ("core","interface","support","total")]] for r in sloc]
    table(folder/"tab7_productivity.tex",["Implementation","Core","Interface","Support","Total"],rows,
          "Formatted SLOC/lexical tokens for each implementation.",
          "tab:sloc",padding=2)


def appendix_tables(folder,training,profiles,metadata):
    rows=[]
    for site in ("mercury","odyssey","aurora"):
        if rows: rows.append([])
        impls=[i for i in NATIVE if all(key(site,i,e) in profiles for e in EVENTS)]
        for j,i in enumerate(impls):
            cells=[f"{fmt(training[key(site,i,e)].mean())}/{fmt(profiles[key(site,i,e)][0].sum())}" for e in EVENTS]
            rows.append([{"mercury":"H200","odyssey":"MI300A","aurora":"PVC"}[site] if j==0 else "",STYLES[i][0],*cells])
    table(folder/"tabA7_gpu_times.tex",["Device","Implementation",*[rf"$10^{i}$" for i in range(4,8)]],rows,
          "Mean uninstrumented GAN iteration time and separately profiled LOITS time (GAN/LOITS, ms).",
          "tab:gpu_times",wide=True,align="llrrrr",size=r"\scriptsize")
    # Test-source criteria, not measured errors or pass/fail records.
    rows=[
        ["Serial C++ / OpenMP",r"$10^{-12}/10^{-12}$",r"$10^{-10}/2\times10^{-12}$"],
        ["SYCL / Triton",r"$2\times10^{-10}/2\times10^{-11}$",r"$2\times10^{-9}/2\times10^{-10}$"],
        ["JAX",r"$10^{-12}/10^{-12}$",r"$2\times10^{-9}/2\times10^{-10}$"],
    ]
    table(folder/"tabA1_correctness_criteria.tex",["Implementation","Forward (r/a)","VJP (r/a)"],rows,
          "Numerical comparison criteria defined in the repository tests, using identical injected random samples and FP64 PyTorch as reference. r/a denotes relative/absolute tolerance. This table specifies the test protocol, not measured errors or pass rates.",
          "tab:correctness_criteria",wide=False,size=r"\scriptsize")
    rows=[]
    for s in SITES:
        e=10000
        torch=metadata[key(s,"torch",e)]
        jax=metadata[key(s,"jax",e)]
        acpp=metadata.get(key(s,"acpp",e),{}).get("sycl",{})
        dpcpp=metadata[key(s,"dpcpp",e)]["sycl"]
        av=acpp["toolchain_commit"][:12]+" / "+acpp["compiler_version"].split()[2] if acpp else "--"
        dv=dpcpp["toolchain_commit"][:12] if dpcpp["toolchain_commit"]!="site" else "oneAPI 2026.1.0"
        rows.append([{"pinwheel":"CPU","mercury":"H200","odyssey":"MI300A","aurora":"PVC"}[s],
                     torch["packages"]["torch"],jax["packages"]["jax"],av,dv])
    table(folder/"tabA2_software.tex",["Device","PyTorch","JAX","AdaptiveCpp / LLVM","DPC++"],rows,
          "Software versions and compiler revisions. Triton 3.7.1 was used on H200 and Triton-ROCm 3.7.1 on MI300A; Triton CPU was version 3.9.0+cpu.",
          "tab:software",wide=True,align="lllll",size=r"\scriptsize")
    selectors = " / ".join(r"\texttt{" + metadata[key(site,"dpcpp",10000)]["runtime_env"]["ONEAPI_DEVICE_SELECTOR"].replace("_",r"\_") + "}" for site in SITES)
    offload = metadata[key("aurora","dpcpp",10000)]["runtime_env"]["OMP_TARGET_OFFLOAD"]
    env_rows=[
        ("CPU (all)",["OMP_NUM_THREADS","MKL_NUM_THREADS","QUANTOM_CPU_THREADS"],["$p$","$p$","$p$"]),
        ("CPU (all)",["OMP_PLACES","OMP_PROC_BIND","OMP_DYNAMIC"],["threads","spread","FALSE"]),
        ("AdaptiveCpp",["ACPP_VISIBILITY_MASK"],["omp / cuda / hip"]),
        ("DPC++",["ONEAPI_DEVICE_SELECTOR"],[selectors]),
        ("DPC++ CPU",["SYCL_NATIVE_CPU_HOST_THREADS"],["$p$"]),
        ("OpenMP GPU",["OMP_TARGET_OFFLOAD"],[metadata[key("mercury","openmp",10000)]["runtime_env"]["OMP_TARGET_OFFLOAD"]]),
        ("JAX GPU",["XLA_CLIENT_MEM_FRACTION","XLA_PYTHON_CLIENT_PREALLOCATE","XLA_PYTHON_CLIENT_ALLOCATOR"],["0.99","true","default"]),
        ("Aurora",["ZE_FLAT_DEVICE_HIERARCHY","ZE_AFFINITY_MASK","ZE_ENABLE_PCI_ID_DEVICE_ORDER","OMP_TARGET_OFFLOAD"],["FLAT","0","1",offload])
    ]
    rows=[]
    for scope,keys,vals in env_rows:
        if rows:rows.append([])
        for j,(k,v) in enumerate(zip(keys,vals)):
            rows.append([scope if j==0 else "",r"\texttt{"+k.replace("_",r"\_")+"}",v])
    table(folder/"tabA3_runtime.tex",["Scope","Environment variable","Value"],rows,
          r"Principal runtime settings recorded by the benchmark, where $p$ is the allocated CPU thread count. Backend selection values are listed for CPU, NVIDIA, AMD and Intel as applicable.",
          "tab:runtime_env",wide=True,align="lll",size=r"\scriptsize")
    rows=[]
    for site in SITES:
        for t in ([64,128] if site=="pinwheel" else [0]):
            if rows:rows.append([])
            impls=[i for i in NATIVE if key(site,i,EVENTS[0],t) in profiles and not(i=="cpp" and t==128)]
            name=f"CPU {t}T" if site=="pinwheel" else {"mercury":"H200","odyssey":"MI300A","aurora":"PVC"}[site]
            for j,i in enumerate(impls):
                cells=[]
                for e in EVENTS:
                    stage,total,_=profiles[key(site,i,e,t)]
                    f,b=stage[:FWD].sum(),stage[FWD:].sum()
                    cells.append(f"{fmt(f)}/{fmt(b)} ({100*(f+b)/total:.1f})")
                rows.append([name if j==0 else "",STYLES[i][0],*cells])
    table(folder/"tabA4_profiles.tex",["Device","Implementation",*[rf"$10^{i}$" for i in range(4,8)]],rows,
          r"Mean summed forward/backward stage times in ms and combined percentage of the separately profiled training iteration: F/B (\%). Both forward calls and the single reverse call are included. Uninstrumented work is excluded from the stage sums.",
          "tab:profile_absolute",wide=True,align="llrrrr",size=r"\scriptsize")
    rows=[]
    for i in NATIVE[1:]+["torch-eager","jax","jax-eager"]:
        cells=[]
        for e in EVENTS:
            a=training[key("pinwheel",i,e,64)].mean()
            b=training[key("pinwheel",i,e,128)].mean()
            cells.append(f"{fmt(a)}/{fmt(b)}")
        rows.append([STYLES[i][0],*cells])
    table(folder/"tabA5_cpu_threads.tex",["Implementation",*[rf"$10^{i}$" for i in range(4,8)]],rows,
          "Mean CPU iteration times (ms) at 64/128 hardware threads. Serial C++ uses one hardware thread and is excluded here.",
          "tab:cpu_threads",wide=True)


def main():
    parser=argparse.ArgumentParser(description="Generate the JPDC paper figures and LaTeX tables.")
    parser.add_argument("--input",type=Path,default=Path("results"))
    parser.add_argument("--sloc",type=Path)
    parser.add_argument("--output",type=Path,default=Path("results/plots"))
    args=parser.parse_args()
    sloc_path = args.sloc or args.input/"paper_metrics/final_sloc.csv"
    with sloc_path.open() as f:sloc=list(csv.DictReader(f))
    training,profiles,diag,workload,metadata,oom=load(args.input)
    figs=args.output/"figures"
    tabs=args.output/"tables"
    tabs.mkdir(parents=True,exist_ok=True)
    workflow(profiles,figs/FOLDER[2],args.input)
    fixed(profiles,figs/FOLDER[3])
    cpu_scaling(training,figs/FOLDER[4])
    original_breakdown(args.input,figs/FOLDER[5]/"loits_breakdown.png")
    smt(training,figs/"appendix")
    main_tables(tabs,training,profiles,diag,workload,metadata,oom,sloc)
    appendix_tables(tabs,training,profiles,metadata)
    from plotting.plot_portability import generate as portability
    portability(training, profiles, sloc, figs)


if __name__=="__main__":
    main()
