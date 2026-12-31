import argparse
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sites = ['pinwheel', 'mercury', 'odyssey', 'aurora']
sizes = [10**i for i in range(4, 8)]
models = ['torch', 'jax', 'triton', 'openmp', 'cpp', 'acpp', 'dpcpp']
pp_colors = {'torch': '#1365ad', 'triton': '#16834b', 'sycl': '#b86c0e', 'openmp': '#8847ab'}
pp_names = {'torch': 'PyTorch', 'triton': 'Triton', 'sycl': 'SYCL (best compiler)', 'dpcpp': 'DPC++', 'openmp': 'OpenMP'}
names = {'torch': 'PyTorch', 'triton': 'Triton', 'sycl': 'SYCL', 'dpcpp': 'SYCL', 'openmp': 'OpenMP'}


def aggregate(training, profiles):
    compilers = {'pinwheel': 'acpp', 'mercury': 'acpp',
                 'odyssey': 'acpp', 'aurora': 'dpcpp'}
    results = {'training': {}, 'regions': {}}
    for kind, source in [('training', training), ('regions', profiles)]:
        data = results[kind]
        for (site, experiment, model, n, threads), values in source.items():
            if experiment != 'fixed' or model not in models or site not in sites or n not in sizes:
                continue
            if site == 'pinwheel' and threads != (1 if model == 'cpp' else 64):
                continue
            data[site, n, model] = float(values.mean() if kind == 'training' else values[0].sum())
        for site in sites:
            for n in sizes:
                data[site, n, 'sycl'] = data[site, n, compilers[site]]
        for site in sites:
            for n in sizes:
                for model in pp_colors:
                    if (site, n, model) not in data:
                        raise ValueError(f'Missing {kind}: {site}, {n}, {model}')
    return results


def phi(data, n, model):
    if not all((site, n, model) in data for site in sites):
        return 0
    best = [min(v for (s, k, m), v in data.items() if s == site and k == n) for site in sites]
    return 100 * len(sites) / sum(data[site, n, model] / b for site, b in zip(sites, best))


def rdtp(data, n, model, tokens):
    return statistics.geometric_mean(data[site, n, 'torch'] / data[site, n, model] for site in sites) * tokens['PyTorch'] / tokens[names[model]]


def save(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(folder / f'{name}.{ext}', bbox_inches='tight')
    plt.close(fig)


def generate(training, profiles, sloc, out):
    results = aggregate(training, profiles)
    tokens = {r['implementation']: int(r['total_tokens']) for r in sloc}
    labels = dict(pp_names, sycl='SYCL')
    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 11, 'axes.labelsize': 12, 'xtick.labelsize': 11, 'ytick.labelsize': 11, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'savefig.dpi': 400}):
        fig, ax = plt.subplots(figsize=(6.25, 5.3), layout='constrained')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
            spine.set_linewidth(0.8)
        marker_sizes = [24, 52, 95, 155]
        ax.plot([0, 100], [0, 100], linestyle='--', color='0.7', linewidth=1, zorder=0)
        for model, color in pp_colors.items():
            x = [phi(results['regions'], n, model) for n in sizes]
            y = [phi(results['training'], n, model) for n in sizes]
            ax.plot(x, y, color=color, linewidth=1.5, alpha=0.8, zorder=2)
            for x0, x1, y0, y1 in zip(x[:-1], x[1:], y[:-1], y[1:]):
                dx, dy = x1 - x0, y1 - y0
                if math.hypot(dx, dy) < 7:
                    continue
                ax.annotate('', xy=(x0 + 0.62 * dx, y0 + 0.62 * dy), xytext=(x0 + 0.38 * dx, y0 + 0.38 * dy), arrowprops={'arrowstyle': '-|>', 'color': color, 'lw': 1.6, 'mutation_scale': 13, 'shrinkA': 0, 'shrinkB': 0}, zorder=4)
            for xx, yy, size in reversed(list(zip(x, y, marker_sizes))):
                ax.scatter(xx, yy, marker='o', s=size, facecolor='white', edgecolor=color, linewidth=1.6, zorder=5, clip_on=False)
        ax.set(xlim=(-3, 104), ylim=(-3, 105), xlabel='LOITS performance portability (%)', ylabel='End-to-end performance portability (%)', xticks=range(0, 101, 20), yticks=range(0, 101, 20))
        ax.grid(color='0.9', linewidth=0.6)
        legend1 = ax.legend(handles=[Line2D([0], [0], color=c, lw=2, label=labels[m]) for m, c in pp_colors.items()], loc='center', bbox_to_anchor=(0.63, 0.1), frameon=True, framealpha=0.97, fontsize=10)
        ax.add_artist(legend1)
        ax.legend(handles=[Line2D([0], [0], marker='o', color='0.25', markerfacecolor='white', markeredgewidth=1.6, linestyle='None', markersize=math.sqrt(size), label=rf'$10^{i}$') for i, size in zip(range(4, 8), marker_sizes)], title='Requested events', loc='lower right', framealpha=0.97, fontsize=10, title_fontsize=10)
        save(fig, out / '06_performance_portability', 'performance-portability')

        fig, ax = plt.subplots(figsize=(6.25, 4.0), layout='constrained')
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor("black")
            spine.set_linewidth(0.8)
        for model, (label, color, marker) in {
            'torch': ('PyTorch', '#1365ad', 'o'),
            'triton': ('Triton', '#16834b', 'o'),
            'sycl': ('SYCL (best compiler)', '#b86c0e', 's'),
            'openmp': ('OpenMP', '#8847ab', 'D'),
            # 'dpcpp': ('DPC++', '#a23d86', 'D'),
        }.items():
            vals = [rdtp(results['regions'], n, model, tokens) for n in sizes]
            ax.plot(sizes, vals, label=labels[model], color=color, marker=marker, markersize=6.5, linewidth=1.8, linestyle='--' if model == 'torch' else '-')
        ax.set(xscale='log', yscale='log', xlabel='Requested events', ylabel='LOITS relative productivity (RDTP)')
        ax.set_xticks(sizes, [rf'$10^{i}$' for i in range(4, 8)])
        ax.set_yticks([0.01, 0.1, 1], ['0.01', '0.1', '1'])
        ax.grid(axis='y', which='major', color='0.88', linewidth=0.7)
        ax.legend(loc='lower center', bbox_to_anchor=(0.8, 0.00), frameon=True, ncol=2, fontsize=10, columnspacing=1.0, handletextpad=0.5)
        save(fig, out / '07_relative_productivity', 'relative-productivity')

def main():
    import csv
    from plotting.plot_all import load

    parser = argparse.ArgumentParser(description="Generate performance portability and relative productivity figures.")
    parser.add_argument("--input", type=Path, default=Path("results"))
    parser.add_argument("--sloc", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/plots"))
    args = parser.parse_args()
    training, profiles, *_ = load(args.input)
    with (args.sloc or args.input / "paper_metrics/final_sloc.csv").open() as f:
        sloc = list(csv.DictReader(f))
    generate(training, profiles, sloc, args.output / "figures")


if __name__ == "__main__":
    main()
