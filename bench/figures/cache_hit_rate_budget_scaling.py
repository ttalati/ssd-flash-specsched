"""Plot cache-hit rates at 0.5x, 1x, and 2x mean recalculated budgets."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
BATCHES = [1, 2, 4, 8, 16]
# Mean cache hit rates (%) from BUDGET_SCALING_05X_2X_128_RESULTS.md.
DATA = {
    "0.5× best budget": {
        "uniform": [84.33, 79.73, 74.68, 71.01, 89.27],
        "specsched": [89.45, 87.06, 83.60, 80.27, 91.98],
    },
    "best budget": {
        "uniform": [89.81, 87.46, 83.28, 79.22, 93.08],
        "specsched": [93.48, 91.81, 89.11, 86.16, 95.09],
    },
    "2× best budget": {
        "uniform": [93.66, 91.91, 89.19, 86.59, 95.63],
        "specsched": [95.89, 94.74, 92.86, 91.23, 96.74],
    },
}
COLORS = {"uniform": "#9fb4c8", "specsched": "#2864ad"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "font.weight": "bold",
    "axes.titleweight": "bold",
})

fig, axes = plt.subplots(1, 3, figsize=(17.5, 6.2), sharey=True, facecolor="white")
for ax, (tier, values) in zip(axes, DATA.items()):
    x = np.arange(len(BATCHES))
    width = .34
    uniform = np.array(values["uniform"])
    specsched = np.array(values["specsched"])
    bars_u = ax.bar(x - width / 2, uniform, width, color=COLORS["uniform"],
                    label="Uniform + Flash", zorder=3)
    bars_s = ax.bar(x + width / 2, specsched, width, color=COLORS["specsched"],
                    label="SpecSched + Flash", zorder=3)
    ax.set_xlabel(tier, fontsize=11, labelpad=24, color="#444444", fontweight="bold")
    ax.set_xticks(x, [f"B={b}" for b in BATCHES], fontsize=11.5, fontweight="bold")
    ax.set_ylim(60, 101)
    ax.grid(axis="y", color="#dedede", linewidth=.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(axis="both", length=0, labelcolor="#202020", pad=5)
    for bars, vals in ((bars_u, uniform), (bars_s, specsched)):
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, val - 1.0, f"{val:.1f}%",
                    ha="center", va="top", fontsize=7.7, fontweight="bold", color="white")
    for i, (u, s) in enumerate(zip(uniform, specsched)):
        ax.text(i, max(u, s) + 1.0, f"+{s-u:.1f} pp", ha="center", va="bottom",
                fontsize=9.4, fontweight="bold", color="#202020")

axes[0].set_ylabel("Cache hit rate (%)", fontsize=14.3, fontweight="bold", color="#202020")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .065), ncol=2,
           frameon=True, fontsize=12.1, handlelength=1.7, columnspacing=2,
           fancybox=False, edgecolor="#d5d5d5")
fig.tight_layout(rect=[0, .16, 1, 1], pad=.5)
fig.savefig(OUT / "cache_hit_rate_budget_tiers.png", dpi=220, facecolor="white", bbox_inches="tight")
