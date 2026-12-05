"""Render per-dataset Flash comparison charts with batch sizes grouped on each axis."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
DATASETS = ["HumanEval", "Alpaca", "GSM8K", "UltraFeedback"]
BATCHES = [1, 2, 4, 8, 16]
DATA = {
    "throughput": {
        1: ([168.95, 129.63, 172.63, 126.22], [169.40, 130.71, 172.12, 127.03]),
        2: ([292.20, 217.87, 322.22, 222.79], [294.80, 222.18, 322.70, 227.52]),
        4: ([520.06, 391.58, 573.51, 382.09], [526.74, 400.19, 582.93, 389.16]),
        8: ([862.95, 667.34, 1058.32, 682.83], [894.44, 682.93, 1078.68, 700.37]),
        16: ([1312.71, 1223.04, 1582.10, 1172.02], [1354.28, 1251.40, 1612.10, 1211.05]),
    },
    "hit": {
        1: ([94.91, 88.59, 96.30, 90.39], [95.51, 90.12, 96.64, 91.65]),
        2: ([93.62, 84.96, 95.77, 87.93], [94.54, 87.19, 96.03, 89.48]),
        4: ([90.47, 81.33, 92.74, 82.59], [92.22, 84.35, 94.08, 85.78]),
        8: ([85.74, 76.21, 90.22, 78.25], [89.67, 79.54, 92.72, 82.71]),
        16: ([95.75, 89.17, 96.77, 90.94], [96.90, 92.04, 97.74, 93.69]),
    },
    "accept": {
        1: ([2.554, 1.798, 2.583, 1.707], [2.557, 1.807, 2.595, 1.705]),
        2: ([2.411, 1.512, 2.556, 1.529], [2.430, 1.551, 2.549, 1.561]),
        4: ([2.379, 1.425, 2.433, 1.451], [2.407, 1.467, 2.456, 1.504]),
        8: ([2.231, 1.381, 2.389, 1.424], [2.299, 1.441, 2.448, 1.490]),
        16: ([1.478, 1.049, 1.533, 1.070], [1.497, 1.082, 1.550, 1.100]),
    },
}
# (Uniform + Flash MQ, Dynamic Scheduler + Flash MQ)
METRICS = {
    "throughput": ("Decode throughput", "Throughput (tok/s)", lambda u, d: f"{(d/u-1)*100:+.1f}%", lambda v: f"{v:,.0f}"),
    "hit": ("Cache hit rate", "cache hit rate %", lambda u, d: f"{d-u:+.1f} pp", lambda v: f"{v:.1f}"),
    "accept": ("Mean acceptance length", "tokens / round", lambda u, d: f"{d-u:+.3f}", lambda v: f"{v:.2f}"),
}
COLORS = {"uniform": "#9fb4c8", "dynamic": "#2864ad"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "font.weight": "bold", "axes.titleweight": "bold"})


def draw_axis(ax, metric, dataset_index, compact=False):
    title, unit, delta, number = METRICS[metric]
    x = np.arange(len(BATCHES))
    width = .34
    uniform = np.array([DATA[metric][b][0][dataset_index] for b in BATCHES])
    dynamic = np.array([DATA[metric][b][1][dataset_index] for b in BATCHES])
    maxval = max(uniform.max(), dynamic.max())
    ymin = min(uniform.min(), dynamic.min())
    if metric == "hit":
        ax.set_ylim(max(0, ymin - 12), 100)
        label_offset = 1.0
    else:
        ax.set_ylim(0, maxval * 1.30)
        label_offset = maxval * .035
    bars_u = ax.bar(x-width/2, uniform, width, color=COLORS["uniform"], label="Uniform + Flash", zorder=3)
    bars_d = ax.bar(x+width/2, dynamic, width, color=COLORS["dynamic"], label="Dynamic Scheduler + Flash", zorder=3)
    ax.set_title(DATASETS[dataset_index], fontsize=15 if not compact else 12,
                 pad=8, color="#202020", fontweight="bold")
    ax.set_ylabel(unit if not compact else "", fontsize=12 if not compact else 10, fontweight="bold", color="#202020")
    ax.set_xticks(x, [f"B={b}" for b in BATCHES],
                  fontsize=10.5 if not compact else 8.5, fontweight="bold")
    ax.grid(axis="y", color="#dedede", linewidth=.7, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(axis="both", length=0, labelcolor="#202020", pad=4)
    for tick in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        tick.set_fontweight("bold")
    # Values inside bars, with relative change above each batch-size pair.
    for bars, vals in ((bars_u, uniform), (bars_d, dynamic)):
        for bar, val in zip(bars, vals):
            y = bar.get_height() - (maxval * .045 if metric != "hit" else 1.0)
            ax.text(bar.get_x()+bar.get_width()/2, y, number(val), ha="center", va="top",
                    fontsize=8.5 if compact else 10, fontweight="bold", color="white")
    for i, (u, d) in enumerate(zip(uniform, dynamic)):
        ax.text(i, max(u,d)+label_offset, delta(u,d), ha="center", va="bottom",
                fontsize=8.5 if compact else 10, fontweight="bold", color="#202020")


def add_legend(fig, axes, y):
    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5,y), ncol=2,
                     frameon=True, fontsize=11, handlelength=1.7, columnspacing=2,
                     fancybox=False, edgecolor="#d5d5d5")
    leg.get_frame().set_linewidth(.8)

# Each metric has four dataset panels; every panel contains one pair per batch size.
for metric, (title, _unit, _delta, _number) in METRICS.items():
    fig, axes = plt.subplots(2, 2, figsize=(19.2, 10.8), facecolor="white")
    fig.subplots_adjust(left=.09, right=.98, top=.97, bottom=.14, wspace=.22, hspace=.32)
    for i, ax in enumerate(axes.flat):
        draw_axis(ax, metric, i)
    add_legend(fig, axes.flat, .08)
    fig.savefig(OUT / f"per_dataset_{metric}_specsched_vs_uniform_flash.png", dpi=200,
                facecolor="white")
    plt.close(fig)

# Combined graph: rows are metrics, columns are datasets, batch size is always on x-axis.
fig, axes = plt.subplots(3, 4, figsize=(19.2, 10.8), facecolor="white")
fig.subplots_adjust(left=.065, right=.99, top=.97, bottom=.10, wspace=.22, hspace=.38)
for row, metric in enumerate(METRICS):
    for col in range(4):
        draw_axis(axes[row, col], metric, col, compact=True)
    axes[row, 0].annotate(METRICS[metric][0], xy=(-.35,.5), xycoords="axes fraction", rotation=90,
                          ha="center", va="center", fontsize=10, fontweight="bold", color="#202020")
add_legend(fig, axes[0], .045)
fig.savefig(OUT / "per_dataset_specsched_vs_uniform_flash.png", dpi=200,
            facecolor="white")
plt.close(fig)
