#!/usr/bin/env python3
"""Paper figures for Flash-SSD & SpecSched++.

Every number is hand-copied from bench/RESULTS_QUICK.md (section named at
each data block). Regenerate with:  python make_figures.py
Outputs <name>.pdf (vector, for LaTeX) and <name>.png (preview) per figure.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT = Path(__file__).resolve().parent

# ---- palette (validated reference palette; categorical slots in order) ----
BLUE = "#212121"      # ours / flash family
ORANGE = "#5f6368"    # best static baseline
AQUA = "#9e9e9e"      # authors' default (K=6 constant)
YELLOW = "#c4c4c4"    # sync speculative decoding
BLUE_LIGHT = "#b3b3b3"   # de-emphasized bars/dots (blue-300)
BLUE_DARK = "#000000"    # emphasized bar/dot (blue-600)
GRAY = "#8a8a8a"      # reference baselines (AR), muted ink
INK = "#212121"
INK2 = "#5f6368"
GRID = "#e8eaed"
AXIS = "#dadce0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Roboto", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.5,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=220)
    plt.close(fig)
    print("wrote", name)


# ===================================================================
# Fig 1 — cross-batch scaling, Qwen3-14B (★ CROSS-BATCH GRID)
# ===================================================================
B = [1, 2, 4, 8, 16]
ours = [144.6, 284.7, 531.1, 941.1, 1486.2]  # full stack (kernels+intra K=4)
best_static = [125.7, 245.9, 418.6, 746.1, 1240.7]
default6 = [None, 182.7, 303.5, 550.9, 885.8]
sync_sd = [92.1, 163.7, 278.4, 457.8, 724.6]
ar = [67.0, 131.2, 258.9, 493.0, 926.6]

fig, ax = plt.subplots(figsize=(4.9, 3.3))
ax.set_xscale("log", base=2)
ax.set_yscale("log")
series = [
    ("Ours (full stack, K=4)", ours, BLUE, "o", 2.2),
    ("Best static baseline", best_static, ORANGE, "s", 1.8),
    ("Authors' default (K=6)", default6, AQUA, "^", 1.8),
    ("Sync SD (K=5)", sync_sd, YELLOW, "D", 1.8),
    ("Autoregressive", ar, GRAY, "", 1.6),
]
for name, ys, c, mk, lw in series:
    xs = [b for b, y in zip(B, ys) if y is not None]
    vs = [y for y in ys if y is not None]
    ls = "--" if name == "Autoregressive" else "-"
    ax.plot(xs, vs, ls, color=c, lw=lw, marker=mk or None, ms=4.5,
            markerfacecolor=c, markeredgecolor="white", markeredgewidth=0.8,
            label=name, zorder=3 if name.startswith("Ours") else 2)
# direct end labels
ends = [("Ours", 1486.2, BLUE), ("Best static", 1240.7, ORANGE),
        ("AR", 926.6, GRAY), ("Default K=6", 885.8 * 0.86, AQUA),
        ("Sync SD", 724.6 * 0.92, YELLOW)]
for name, y, c in ends:
    ax.annotate(name, (16, y), xytext=(5, 0), textcoords="offset points",
                color=c, fontsize=8, fontweight="bold", va="center")
# speedup-over-AR annotations on ours
for b, o, a in zip(B, ours, ar):
    ax.annotate(f"{o/a:.2f}×", (b, o), xytext=(-2, 7),
                textcoords="offset points", ha="center",
                color=BLUE, fontsize=7.5)
ax.set_xticks(B)
ax.set_xticklabels([str(b) for b in B])
ax.set_yticks([100, 200, 400, 800, 1600])
ax.set_yticklabels(["100", "200", "400", "800", "1600"])
ax.minorticks_off()
ax.grid(True, axis="y")
ax.set_xlabel("Batch size")
ax.set_ylabel("Throughput (tok/s)")
ax.set_title("Qwen3-14B: throughput vs. batch size (131k-token workload, greedy)")
ax.set_xlim(0.92, 30)
ax.legend(loc="upper left", handlelength=1.6)
save(fig, "fig1_scaling_14b")

# ===================================================================
# Fig 2 — the paper's model, Qwen3-32B, B=8 ladder (★ 32B SAME-MODEL GRID)
# ===================================================================
rows = [  # (label, tok/s, hit or None)
    ("Autoregressive (TP=4)", 394.2, None),
    ("Authors' default (K=6, F=3)", 539.6, .772),
    ("Flash kernels only (K=6)", 705.0, .771),
    ("Best geometric (Thm 12)", 725.7, .799),
    ("Best constant (K=4)", 726.3, .794),
    ("Flash + intra allocator (K=6)", 736.8, .853),
    ("Flash kernels (K=4)", 778.4, .795),
    ("Ours: full stack (K=4)", 793.1, .861),
]
fig, ax = plt.subplots(figsize=(4.9, 2.9))
ys = range(len(rows))
for i, (label, v, hit) in enumerate(rows):
    if label.startswith("Autoregressive"):
        c = GRAY
    elif label.startswith("Ours"):
        c = BLUE_DARK
    else:
        c = BLUE_LIGHT
    ax.barh(i, v, height=0.62, color=c, zorder=3)
    txt = f"{v:,.1f}" + (f"   hit {hit:.3f}" if hit else "")
    ax.annotate(txt, (v, i), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8, color=INK2)
ax.annotate("2.01× AR, +47.0% vs default", (793.1, 7), xytext=(4, -11),
            textcoords="offset points", fontsize=7.5, color=BLUE_DARK,
            fontweight="bold")
ax.set_yticks(list(ys))
ax.set_yticklabels([r[0] for r in rows])
ax.set_xlim(0, 1000)
ax.set_xlabel("Throughput (tok/s)")
ax.set_title("Qwen3-32B (paper's target), B=8: end-to-end throughput")
ax.grid(True, axis="x")
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
save(fig, "fig2_32b_ladder")

# ===================================================================
# Fig 3 — estimator ablation (★ ESTIMATOR ABLATION), dot plot, 2 panels
# ===================================================================
pri_t0 = [("Flat ᾱ (no shape)", 728.2, .839), ("Offline rank-CDF blend", 729.5, .856),
          ("γ-EMA · c", 736.2, .858), ("γ · c (pre-ablation default)", 741.3, .856),
          ("Raw confidence c (ships)", 752.7, .878)]
pri_t7 = [("Offline rank-CDF blend", 583.3, .837), ("γ · c (pre-ablation default)", 586.7, .843),
          ("γ-EMA · c", 590.9, .845), ("Raw confidence c (ships)", 607.6, .868)]
fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.4))
for ax, data, title, xlim in (
        (axes[0], pri_t0, "T = 0 (greedy)", (715, 775)),
        (axes[1], pri_t7, "T = 0.7", (570, 630))):
    for i, (label, v, hit) in enumerate(data):
        emph = label.startswith("Raw")
        c = BLUE_DARK if emph else BLUE_LIGHT
        ax.plot([v], [i], "o", ms=8, color=c, markeredgecolor="white",
                markeredgewidth=1, zorder=3)
        ax.annotate(f"{v:.1f}  (hit {hit:.3f})", (v, i), xytext=(0, 8),
                    textcoords="offset points", ha="center", fontsize=7.5,
                    color=INK if emph else INK2,
                    fontweight="bold" if emph else "normal")
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels([d[0] for d in data])
    ax.set_ylim(-0.6, len(data) - 0.2)
    ax.set_xlim(*xlim)
    ax.set_title(title)
    ax.grid(True, axis="x")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Throughput (tok/s)")
fig.suptitle("Acceptance-prior ablation (flash+intra, K=6, B=8, Qwen3-14B)",
             fontsize=9.5, fontweight="bold", y=1.06)
fig.tight_layout()
save(fig, "fig3_estimator_ablation")

# ===================================================================
# Fig 4 — draft round time vs K (NIGHT SWEEP K-scaling keystone)
# ===================================================================
K = [4, 8, 10]
van_ms = [24.2, 50.5, 69.9]
flash_ms = [11.2, 12.0, 12.9]
fig, ax = plt.subplots(figsize=(3.6, 2.9))
ax.plot(K, van_ms, "-", color=AQUA, lw=2, marker="^", ms=5,
        markerfacecolor=AQUA, markeredgecolor="white", markeredgewidth=0.8,
        label="Vanilla (materialized mask)")
ax.plot(K, flash_ms, "-", color=BLUE, lw=2.2, marker="o", ms=5,
        markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.8,
        label="Flash-SSD (mask-free)")
for k, v in zip(K, van_ms):
    ax.annotate(f"{v:.0f}", (k, v), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=7.5, color=AQUA)
for k, v in zip(K, flash_ms):
    ax.annotate(f"{v:.0f}", (k, v), xytext=(0, -13), textcoords="offset points",
                ha="center", fontsize=7.5, color=BLUE)
ax.annotate("5.4×", (10, 41), ha="center", fontsize=9, fontweight="bold",
            color=INK)
ax.annotate("", (10, 66), xytext=(10, 16),
            arrowprops=dict(arrowstyle="<->", color=GRAY, lw=1))
ax.set_xticks(K)
ax.set_ylim(0, 80)
ax.set_xlabel("Speculation depth K")
ax.set_ylabel("Draft round time (ms)")
ax.set_title("Draft round time vs. K")
ax.grid(True, axis="y")
ax.legend(loc="upper left")
save(fig, "fig4_kernel_rounds")

# ===================================================================
# Fig 5 — allocator hit-rate edge (dumbbells) + entropy structure
# ===================================================================
# (a) cache-hit dumbbells: flash K=6 static fan-out -> + intra allocator.
# 14B from ★ CROSS-BATCH GRID; 32B pair from ★ 32B SAME-MODEL GRID.
cells = [("B=2", .804, .856), ("B=4", .806, .856), ("B=8", .804, .856),
         ("B=16", .804, .855), ("B=8\n32B", .771, .853)]
# (b) rank-1 acceptance coverage per draft-entropy bin (abl_fit.log,
# 39,498 outcomes; fixed edges 0.1/0.25/0.5/1.0/1.75/3.0/5.0 nats).
bins = ["<0.1", "0.1–\n0.25", "0.25–\n0.5", "0.5–\n1.0", "1.0–\n1.75",
        "1.75–\n3.0", "3.0–\n5.0", ">5.0"]
rank1 = [.980, .880, .805, .737, .504, .322, .208, .112]

fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.9, 2.7), width_ratios=[1, 1.15])
for i, (label, lo, hi) in enumerate(cells):
    axa.plot([i, i], [lo, hi], "-", color=AXIS, lw=1.4, zorder=2)
    axa.plot([i], [lo], "o", ms=7, color=GRAY, markeredgecolor="white",
             markeredgewidth=1, zorder=3)
    axa.plot([i], [hi], "o", ms=7, color=BLUE, markeredgecolor="white",
             markeredgewidth=1, zorder=3)
    axa.annotate(f"+{(hi-lo)*100:.1f}", (i, hi), xytext=(0, 7),
                 textcoords="offset points", ha="center", fontsize=7.5,
                 color=BLUE, fontweight="bold")
axa.plot([], [], "o", ms=7, color=GRAY, label="Static fan-out (flash, K=6)")
axa.plot([], [], "o", ms=7, color=BLUE, label="+ dynamic scheduler")
axa.set_xticks(range(len(cells)))
axa.set_xticklabels([c[0] for c in cells])
axa.set_ylim(0.75, 0.89)
axa.set_ylabel("Cache-hit rate")
axa.set_title("Allocator hit-rate edge")
axa.grid(True, axis="y")
axa.legend(loc="lower left", fontsize=7.2)

axb.plot(range(len(bins)), rank1, "-", color=BLUE, lw=2, marker="o", ms=5,
         markerfacecolor=BLUE, markeredgecolor="white", markeredgewidth=0.8)
for i, v in enumerate(rank1):
    axb.annotate(f"{v*100:.0f}%", (i, v), xytext=(0, 7),
                 textcoords="offset points", ha="center", fontsize=7,
                 color=INK2)
axb.set_xticks(range(len(bins)))
axb.set_xticklabels(bins, fontsize=7)
axb.set_ylim(0, 1.08)
axb.set_xlabel("Draft entropy at the position (nats)")
axb.set_ylabel("P(target token = draft top-1)")
axb.set_title("Why confidence shaping works")
axb.grid(True, axis="y")
fig.tight_layout()
save(fig, "fig5_allocator_and_entropy")

print("done ->", OUT)

# ===================================================================
# Fig 6 — matched-budget matrix + Pareto plane (B=8, T=0, one box;
# ★ MATCHED-BUDGET MATRIX in RESULTS_QUICK). Systems share each budget.
# ===================================================================
budgets = ["K=4 F=3", "K=4 F=4", "K=5 F=3", "K=6 F=3"]
mat = {  # (tok/s, hit) per system per budget
    "Vanilla SSD":        [(742.3, .823), (726.3, .855), (633.1, .812), (550.9, .804)],
    "+ Flash kernels":    [(930.6, .822), (909.1, .855), (819.6, .811), (719.9, .804)],
    "+ intra (full stack)": [(941.1, .884), (893.6, .900), (814.5, .880), (752.7, .878)],
}
SYS_COLORS = {"Vanilla SSD": AQUA, "+ Flash kernels": ORANGE,
              "+ intra (full stack)": BLUE}
MARKERS = ["o", "s", "^", "D"]

fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.0))
# (a) throughput vs budget, three systems
for name, vals in mat.items():
    c = SYS_COLORS[name]
    axa.plot(range(4), [v[0] for v in vals], "-", color=c, lw=2,
             marker="o", ms=4.5, markerfacecolor=c, markeredgecolor="white",
             markeredgewidth=0.8, label=name)
axa.axhline(493.0, color=GRAY, lw=1.4, ls="--")
axa.annotate("autoregressive", (3.0, 493), xytext=(0, 5),
             textcoords="offset points", ha="center", color=GRAY, fontsize=7.5)
axa.set_xticks(range(4))
axa.set_xticklabels(budgets, fontsize=7.5)
axa.set_ylabel("Throughput (tok/s)")
axa.set_ylim(400, 1000)
axa.set_title("Same budget, three systems")
axa.grid(True, axis="y")
axa.legend(loc="lower left", fontsize=7.2)

# (b) Pareto plane: hit vs throughput, marker = budget, color = system
for name, vals in mat.items():
    c = SYS_COLORS[name]
    for (v, h), mk in zip(vals, MARKERS):
        axb.plot([h], [v], mk, ms=6.5, color=c, markeredgecolor="white",
                 markeredgewidth=0.9, zorder=3)
# frontier (non-dominated): intra K4F3 and intra K4F4
fx = [.884, .900]
fy = [941.1, 893.6]
axb.plot(fx, fy, "-", color=BLUE, lw=1.2, alpha=0.6, zorder=2)
axb.annotate("941.1 · K=4 F=3", (.884, 941.1), xytext=(-6, 7),
             textcoords="offset points", ha="right", fontsize=7.5,
             color=BLUE_DARK, fontweight="bold")
axb.annotate("Pareto frontier:\nfull stack only", (.897, 870),
             ha="center", fontsize=7.5, color=BLUE_DARK)
for mk, b in zip(MARKERS, budgets):
    axb.plot([], [], mk, color=INK2, ms=5, linestyle="", label=b)
axb.legend(loc="lower left", fontsize=7, title="budget", title_fontsize=7)
axb.set_xlabel("Cache-hit rate")
axb.set_ylabel("Throughput (tok/s)")
axb.set_xlim(.795, .915)
axb.set_ylim(500, 1000)
axb.set_title("Hit rate vs. throughput, all 12 cells")
axb.grid(True, axis="both")
fig.suptitle("Matched-budget matrix (Qwen3-14B, B=8, greedy, single box)",
             fontsize=9.5, fontweight="bold", y=1.04)
fig.tight_layout()
save(fig, "fig6_matched_budget_pareto")


# ===================================================================
# Fig 7 — 2x2 factorial decomposition: scheduler alone, kernels alone,
# full stack (★ FULL-STACK PROMOTION + MATCHED-BUDGET MATRIX, item 4;
# flash hits from ★ CROSS-BATCH GRID / matrix rows). B=8, 14B, greedy.
# ===================================================================
groups = ["K=4 F=3\n(authors' best budget)", "K=6 F=3\n(authors' default)"]
#          vanilla        +scheduler     +kernels       full stack
vals = [[742.3, 754.3, 930.6, 941.1],   # K=4
        [550.9, 594.0, 719.9, 752.7]]   # K=6
hits = [[".823", ".884", ".822", ".884"],
        [".804", ".879", ".804", ".878"]]
labels = ["vanilla SSD", "+ scheduler", "+ kernels", "full stack"]
colors = [GRAY, AQUA, BLUE_LIGHT, BLUE_DARK]

fig, ax = plt.subplots(figsize=(5.4, 3.0))
W, GAP = 0.19, 0.055
import numpy as np
xg = np.array([0.0, 1.05])
for i, (lab, col) in enumerate(zip(labels, colors)):
    xs = xg + (i - 1.5) * (W + GAP)
    ys = [vals[0][i], vals[1][i]]
    ax.bar(xs, ys, width=W, color=col, label=lab, zorder=3)
    for x, y, h in zip(xs, ys, [hits[0][i], hits[1][i]]):
        ax.annotate(f"{y:.0f}", (x, y), xytext=(0, 3), ha="center",
                    textcoords="offset points", fontsize=7.5, color=INK,
                    fontweight="bold" if col == BLUE_DARK else "normal")
        ax.annotate(h, (x, y / 2), ha="center", va="center", fontsize=6.6,
                    color="white", rotation=90)
# effect annotations: scheduler-only and kernels-only deltas per group
for g, (sch, ker) in enumerate([("+1.6%", "+25.4%"), ("+7.8%", "+30.7%")]):
    x0 = xg[g]
    ax.annotate(f"scheduler alone {sch}\nkernels alone {ker}",
                (x0, max(vals[g]) + 95), ha="center", fontsize=7,
                color=INK2)
ax.set_xticks(xg)
ax.set_xticklabels(groups)
ax.set_ylabel("Throughput (tok/s)")
ax.set_ylim(0, 1120)
ax.grid(True, axis="y")
ax.set_axisbelow(True)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncols=4,
          fontsize=7.2, columnspacing=1.1, handlelength=1.4)
ax.set_title("Component isolation: scheduler × kernels (Qwen3-14B, B=8, greedy)",
             pad=26)
ax.annotate("bar labels: tok/s; inside: cache-hit rate",
            (0.0, -0.26), xycoords="axes fraction", fontsize=6.8, color=INK2)
save(fig, "fig7_factorial")


# ===================================================================
# METHOD DIAGRAMS (fig8-fig11): no data; drawn from the system/paper
# descriptions (WRITEUP.md, paper sec 2-4). Schematic, not to scale.
# ===================================================================
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import ListedColormap

def _box(ax, x, y, w, h, text, fc, ec=AXIS, fs=7.2, tc=INK, lw=0.9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=fs,
            color=tc, fontweight="bold" if bold else "normal")

def _arrow(ax, p0, p1, color=INK2, lw=1.1, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, color=color,
                                 lw=lw, linestyle=ls, mutation_scale=9,
                                 shrinkA=2, shrinkB=2))

# ------------------------------------------------------------------- fig 8
fig, ax = plt.subplots(figsize=(7.1, 3.0))
ax.set_xlim(0, 10.15); ax.set_ylim(-0.4, 6.5); ax.axis("off")

ax.text(0.12, 4.75, "Target GPUs\n(TP)", fontsize=7.8, fontweight="bold",
        color=INK2, va="center", rotation=0)
ax.text(0.12, 3.05, "Draft GPU", fontsize=7.8, fontweight="bold",
        color=INK2, va="center")

# round t
_box(ax, 1.7, 4.2, 3.15, 1.1,
     "Verify round $t$\n($K$ tokens/request, one batched pass)",
     "#f1f3f4", ec=BLUE, fs=6.7)
_box(ax, 1.7, 2.5, 3.15, 1.1,
     "Pre-speculate round $t{+}1$\ncover every $(k,\\ \\mathrm{bonus})$ outcome\n$\\rightarrow$ speculation cache",
     "#e8eaed", ec=AQUA, fs=6.6)
# overlap brace
ax.annotate("", xy=(4.85, 5.75), xytext=(1.7, 5.75),
            arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9))
ax.text(3.35, 6.05, "same wall-clock window: drafting is hidden behind verification",
        ha="center", fontsize=6.8, color=INK2, style="italic")

# outcome + cache lookup
_box(ax, 5.0, 3.35, 2.0, 1.0,
     "outcome $(k^{*},\\ \\mathrm{bonus}^{*})$\nin cache?", "#f5f5f5", ec=INK2, fs=7.0)
_arrow(ax, (4.8, 4.75), (5.15, 4.35), color=INK2)

# hit path
_box(ax, 7.3, 4.2, 2.7, 1.1,
     "HIT: verify round $t{+}1$ starts\nat once --- drafting cost $= 0$",
     "#f1f3f4", ec=BLUE_DARK, fs=6.7, lw=1.2)
_arrow(ax, (7.0, 4.1), (7.3, 4.6), color=BLUE_DARK, lw=1.3)
_box(ax, 7.3, 2.5, 2.7, 1.1,
     "Pre-speculate round $t{+}2$\n(the cycle continues)", "#e8eaed", ec=AQUA, fs=6.7)

# miss path
_box(ax, 4.6, 1.0, 5.45, 1.0,
     "MISS: stall the whole batch while the draft re-speculates (jit),"
     "\nor proceed on filler tokens that are mostly rejected (fast)",
     "#e0e0e0", ec=ORANGE, fs=6.6)
_arrow(ax, (6.0, 3.35), (6.0, 2.0), color=ORANGE, lw=1.2)
ax.text(6.18, 2.6, "miss", fontsize=6.8, color=ORANGE)
ax.text(6.95, 4.95, "hit", fontsize=6.8, color=BLUE_DARK)

ax.set_title("One SSD round: pre-speculation overlaps verification; only misses cost time",
             fontsize=9.0)
save(fig, "fig8_ssd_flow")

# ------------------------------------------------------------------- fig 9
K9, F9 = 4, 3   # small grid for the drawing: K=4 -> 5 stop positions, F=3
fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw={"wspace": 0.3})
for a in axes:
    a.set_xlim(-0.7, 6.4); a.set_ylim(-1.55, 5.6); a.axis("off"); a.set_aspect("equal")

def _grid(a, x0, filled, fc, show_labels=False, ec=AXIS, cellw=0.95, ncols=F9):
    # filled: dict {k: count of candidates covered at stop position k}
    for k in range(K9 + 1):
        for m in range(ncols):
            x, y = x0 + m * cellw, (K9 - k) * cellw
            on = m < filled.get(k, 0)
            a.add_patch(Rectangle((x, y), cellw * .86, cellw * .86,
                        fc=fc if on else "white", ec=ec, lw=0.7,
                        alpha=1.0 if on else 1.0))
    if show_labels:
        for k in range(K9 + 1):
            a.text(x0 - 0.32, (K9 - k) * cellw + 0.40, f"$k{{=}}{k}$",
                   ha="right", va="center", fontsize=6.6, color=INK2)
        a.text(x0 + 0.47 * cellw * ncols, -0.42,
               "bonus candidates" + (" $1..F$" if ncols == F9 else " $1..f_{\\max}$"), ha="center",
               fontsize=6.6, color=INK2)

# (a) static
_grid(axes[0], 1.6, {k: 3 for k in range(5)}, GRAY, show_labels=True)
axes[0].set_title("(a) SSD: static grid\n$(K{+}1)\\times F$, same for every\nrequest, position, round", fontsize=7.6)
axes[0].text(2.9, -1.25, "budget $=15$ branches", ha="center", fontsize=6.6, color=INK2)

# (b) dynamic per-request
_grid(axes[1], 1.1, {0: 1, 1: 2, 2: 3, 3: 5, 4: 4}, BLUE, show_labels=True, ncols=5)
axes[1].set_title("(b) dynamic scheduler\nsame 15 branches, placed on\nthe highest-$G(k,m)$ outcomes", fontsize=7.6)
axes[1].text(2.9, -1.25, "re-decided every round, per request", ha="center",
             fontsize=6.6, color=INK2)

# (c) cross-request
_grid(axes[2], 0.0, {0: 1, 1: 2, 2: 2, 3: 1, 4: 1}, BLUE_LIGHT, cellw=0.78)
_grid(axes[2], 3.9, {0: 2, 1: 3, 2: 3, 3: 3, 4: 3}, BLUE_DARK, cellw=0.78)
axes[2].text(1.1, 4.6, "request 1\n(confident)", ha="center", fontsize=6.6, color=INK2)
axes[2].text(5.0, 4.6, "request 2\n(uncertain)", ha="center", fontsize=6.6, color=INK2)
_arrow(axes[2], (2.5, 1.7), (3.7, 1.7), color=INK2, lw=1.2)
axes[2].text(3.1, 1.95, "surplus\nslots", ha="center", va="bottom", fontsize=6.2, color=INK2)
axes[2].set_title("(c) cross-request auction\n(opt-in): surplus moves between\nthe $B$ requests of a batch", fontsize=7.6)
axes[2].text(2.9, -1.25, "floor: $K{+}1$ covered positions each", ha="center",
             fontsize=6.6, color=INK2)
fig.suptitle("The speculation budget and who decides where it goes", fontsize=9.0,
             fontweight="bold", y=1.04)
save(fig, "fig9_budget_allocation")

# ------------------------------------------------------------------ fig 10
# worked example: c = (.95,.88,.60,.42), K=4
import numpy as np
c10 = np.array([.95, .88, .60, .42])
P = np.empty(5)
P[0] = 1 - c10[0]
P[1] = c10[0] * (1 - c10[1])
P[2] = c10[0] * c10[1] * (1 - c10[2])
P[3] = c10[0] * c10[1] * c10[2] * (1 - c10[3])
P[4] = c10.prod()
g10 = np.array([.6, .3, .1])
G10 = np.outer(P, g10)

fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), width_ratios=[1.25, 1, 1])
# panel 1: the chain
a = axes[0]; a.set_xlim(0, 5.4); a.set_ylim(0, 4.6); a.axis("off")
for j, cj in enumerate(c10):
    _box(a, 0.3 + j * 1.25, 2.4, 0.95, 0.95, f"$t_{j+1}$", "#f1f3f4", ec=BLUE, fs=8)
    a.text(0.3 + j * 1.25 + 0.48, 1.95, f"{cj:.2f}", ha="center", fontsize=7.2,
           color=BLUE_DARK, fontweight="bold")
    if j: _arrow(a, (0.3 + j * 1.25 - 0.3, 2.88), (0.3 + j * 1.25, 2.88))
a.text(2.6, 1.25, "$\\hat\\alpha(j) = c(j)$: the softmax probability the draft\n"
                  "gave the token it itself proposed (free)",
       ha="center", fontsize=6.8, color=INK2)
a.set_title("1. read confidences off the chain", fontsize=7.8)
# panel 2: stopping distribution
a = axes[1]
a.bar(range(5), P, color=[BLUE_LIGHT]*4 + [BLUE_DARK], width=0.62)
for k, p in enumerate(P):
    a.text(k, p + .012, f"{p:.2f}", ha="center", fontsize=6.4, color=INK2)
a.set_xticks(range(5)); a.set_xticklabels([f"{k}" for k in range(5)], fontsize=6.6)
a.set_xlabel("verification stops at $k$ (4 = all accepted)", fontsize=6.8)
a.set_yticks([]); a.spines["left"].set_visible(False)
a.set_title("2. chain them: $P(\\mathrm{stop}\\ k)$", fontsize=7.8)
# panel 3: G heatmap + top-b
a = axes[2]
im = a.imshow(G10, cmap="Blues", vmin=0, vmax=G10.max() * 1.15, aspect="auto")
b10 = 9
thresh = np.sort(G10.ravel())[::-1][b10 - 1]
for k in range(5):
    for m in range(3):
        if G10[k, m] >= thresh:
            a.text(m, k, "x", ha="center", va="center", fontsize=7.5,
                   color="white" if G10[k, m] > G10.max()*.5 else BLUE_DARK,
                   fontweight="bold")
a.set_xticks(range(3)); a.set_xticklabels(["$m{=}1$", "$m{=}2$", "$m{=}3$"], fontsize=6.6)
a.set_yticks(range(5)); a.set_yticklabels([f"$k{{=}}{k}$" for k in range(5)], fontsize=6.6)
a.set_title("3. $G = P \\cdot g$; cover top-$b$ ($\\times$)", fontsize=7.8)
fig.suptitle("The scheduler's probability model, on a worked example ($K{=}4$, $F{=}3$, $b{=}9$)",
             fontsize=9.0, fontweight="bold", y=1.06)
fig.tight_layout()
save(fig, "fig10_prob_model")

# ------------------------------------------------------------------ fig 11
# Redesigned 2026-12-01 to match the talk's telling: one hue family, the
# wasted (masked-out but still paid-for) area drawn explicitly, and the
# stage boxes recolored to mirror the mask's three regions one-to-one.
fig, (al, ar) = plt.subplots(1, 2, figsize=(7.2, 3.4), width_ratios=[1.15, 1])
C_WASTE, C_PREFIX, C_GLUE, C_OWN = "#eaeaea", BLUE_LIGHT, BLUE_DARK, INK
# left: the vanilla mask (schematic: 6 branch rows; prefix 7 | glue 6 | scratch 6)
Lp, Wg, Ws, Rr = 7, 6, 6, 6
M = np.zeros((Rr, Lp + Wg + Ws))
M[:, :Lp] = 1                                  # prefix block
forks = [1, 1, 2, 3, 4, 5]                     # staircase: col <= fork
for i, f in enumerate(forks):
    M[i, Lp:Lp + f] = 2
for i in range(Rr):                            # per-step diagonal (own slot)
    M[i, Lp + Wg + i] = 3
cmap = ListedColormap([C_WASTE, C_PREFIX, C_GLUE, C_OWN])
al.imshow(M, cmap=cmap, aspect="auto", vmin=0, vmax=3)
al.set_xticks([]); al.set_yticks([])
for spine in al.spines.values(): spine.set_color(AXIS)
al.axvline(Lp - 0.5, color="white", lw=1.2); al.axvline(Lp + Wg - 0.5, color="white", lw=1.2)
al.text(Lp/2 - .5, -0.9, "prefix block\n(all ones)", ha="center", fontsize=6.6, color=BLUE_DARK)
al.text(Lp + Wg/2 - .5, -0.9, "glue staircase\n(col $\\leqq$ fork)", ha="center", fontsize=6.6, color=BLUE_DARK)
al.text(Lp + Wg + Ws/2 - .5, -0.9, "per-step diagonals\n(own slots)", ha="center", fontsize=6.6, color=INK)
al.text(Lp + 3.9, 1.0, "masked out,\nstill built, moved\nand read", ha="center",
        fontsize=6.3, color=INK2, style="italic")
al.set_ylabel("branch rows ($R$)", fontsize=7)
al.set_xlabel("keys: prefix $L$  |  glue $K{+}1$  |  scratch (up to $RK$)",
              fontsize=6.8)
al.set_title("Vanilla: one dense masked attention, rebuilt every step\n$\\Theta(KR(L{+}RK))$ mask bytes per round (grows with $K$)",
             fontsize=7.8, pad=30)
# right: the three stages, colored to match the mask regions one-to-one
ar.set_xlim(0, 10); ar.set_ylim(0, 10); ar.axis("off")
_box(ar, 0.4, 7.1, 9.2, 2.3,
     "Stage 1 --- shared prefix (frozen this round)\nALL branch queries, dense, NO mask\nplanned once per ROUND, reused by all $K$ steps",
     C_PREFIX, ec=BLUE_DARK, fs=6.9)
_box(ar, 0.4, 4.4, 4.4, 2.1,
     "Stage 2 --- glue\nloop bound:\ncol $\\leqq$ parent fork", C_GLUE, ec=BLUE_DARK, fs=6.9, tc="white")
_box(ar, 5.2, 4.4, 4.4, 2.1,
     "Stage 3 --- tree decode\n($\\times K$ steps)\nown slots $0..t$", C_OWN, ec=INK, fs=6.9, tc="white")
_box(ar, 1.4, 1.1, 7.2, 1.9,
     "exact FlashAttention merge of each row's partials\n$O = (2^{L_1}O_1 + 2^{L_2}O_2)\\,/\\,(2^{L_1} + 2^{L_2})$",
     "#f5f5f5", ec=INK2, fs=6.9)
_arrow(ar, (2.6, 4.4), (2.6, 3.0), color=INK2)
_arrow(ar, (5.0, 7.1), (5.0, 3.0), color=INK2)   # stage 1's partial, between the boxes
_arrow(ar, (7.4, 4.4), (7.4, 3.0), color=INK2)
ar.text(5.0, 0.35, "mask bytes: ZERO --- invalid pairs are never computed",
        ha="center", fontsize=7.0, color=INK, fontweight="bold")
ar.set_title("Flash-SSD: the same three regions\nas three kernels + exact merges", fontsize=7.8, pad=30)
fig.tight_layout()
save(fig, "fig11_mask_vs_stages")


# ------------------------------------------------------------------ fig 12
# Backup policies at batch (sec:backup): one member misses; jit stalls the
# whole lockstep batch, fast costs only that member a weak (filler) round.
B12 = 4
fig, (aj, af) = plt.subplots(1, 2, figsize=(7.1, 2.45))
for a in (aj, af):
    a.set_xlim(0, 7.6); a.set_ylim(-1.7, B12 + 0.2); a.axis("off")
    for i in range(B12):
        a.text(-0.12, i + 0.5, f"req {i+1}", ha="right", va="center",
               fontsize=6.4, color=INK2)

def _phase(a, x0, x1, label, fc, ec, tc=INK, fs=6.8, lanes=None, hatch=None):
    lanes = lanes if lanes is not None else range(B12)
    for i in lanes:
        a.add_patch(Rectangle((x0, i + 0.06), x1 - x0, 0.88, fc=fc, ec=ec,
                              lw=0.7, hatch=hatch))
    if label:
        a.text((x0 + x1) / 2, -0.85, label,
               ha="center", va="top", fontsize=6.4, color=tc)

# jit panel
_phase(aj, 0.2, 2.2, "verify $t$", "#f1f3f4", BLUE)
_phase(aj, 2.2, 4.0, "STALL\n(all $B$ wait)", "#e0e0e0", ORANGE, tc=ORANGE)
_phase(aj, 4.0, 6.0, "verify $t{+}1$", "#f1f3f4", BLUE)
aj.annotate("miss (req 3)", xy=(2.2, 2.5), xytext=(0.9, 3.1),
            fontsize=6.3, color=ORANGE,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
aj.plot([2.2], [2.5], marker="x", color=ORANGE, ms=6, mew=1.6, zorder=5)
aj.set_title("jit backup: real speculation, but the stall\nis paid by every request in the lockstep batch",
             fontsize=7.4)

# fast panel
_phase(af, 0.2, 2.2, "verify $t$", "#f1f3f4", BLUE)
_phase(af, 2.2, 4.2, "verify $t{+}1$\n(zero stall)", "#f1f3f4", BLUE,
       lanes=[0, 1, 3])
_phase(af, 2.2, 4.2, None, "#f5f5f5", GRAY, lanes=[2], hatch="///")
af.annotate("req 3 rides on filler:\nnets ${\\sim}1$ token", xy=(3.3, 2.55),
            xytext=(4.9, 3.35), fontsize=6.0, color=INK2, ha="center",
            arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
_phase(af, 4.2, 6.2, "verify $t{+}2$", "#f1f3f4", BLUE)
af.plot([2.2], [2.5], marker="x", color=ORANGE, ms=6, mew=1.6, zorder=5)
af.set_title("fast backup: the round proceeds on filler;\nonly the missing request has a weak round",
             fontsize=7.4)

fig.suptitle("One miss, two ways to pay ($B{=}4$): the stall compounds with batch, filler stays per-request",
             fontsize=8.8, fontweight="bold", y=1.06)
fig.tight_layout()
save(fig, "fig12_backup_policies")


# ---------------------------------------------------------------------------
# fig13: where the dynamic budget actually goes (measured, not modeled).
# Source: bench/alloc_log_k4b8.pt (SSD_ALLOC_LOG run, 2026-11-26): headline
# flash+intra cell, Qwen3-14B TP=2, K=4 F=3 (MQ=15), B=8, fast backup, 131k
# instrument, greedy. 11,188 request-rounds, 11,060 verifier feedbacks.
# Numbers hand-copied from bench/analyze_alloc.py output on that dump.
# ---------------------------------------------------------------------------
ks = [0, 1, 2, 3, 4]
P_model = [0.337, 0.143, 0.104, 0.072, 0.344]   # mean modeled P(stop=k)
P_real = [0.351, 0.146, 0.102, 0.071, 0.330]    # realized stop frequency
branches = [4.36, 3.73, 2.55, 2.02, 2.34]       # mean branches allocated

fig, (ap, ab) = plt.subplots(1, 2, figsize=(6.6, 2.25))
w = 0.38
ap.bar([k - w / 2 for k in ks], P_model, w, color=BLUE, label="model $\\bar P(\\mathrm{stop}{=}k)$")
ap.bar([k + w / 2 for k in ks], P_real, w, color=GRAY, label="realized frequency")
ap.set_xlabel("stopping position $k$")
ap.set_ylabel("probability")
ap.set_xticks(ks)
ap.legend(loc="upper center", fontsize=7)
ap.set_title("the model's stop distribution is U-shaped\nand matches what the verifier does", fontsize=7.8)

ab.bar(ks, branches, 0.6, color=BLUE_DARK)
for k, b in zip(ks, branches):
    ab.annotate(f"{b:.1f}", xy=(k, b), xytext=(0, 1.5),
                textcoords="offset points", ha="center", fontsize=7, color=INK2)
ab.set_xlabel("stopping position $k$")
ab.set_ylabel("mean branches (of 15)")
ab.set_xticks(ks)
ab.set_title("budget follows $P\\times$coverage difficulty:\nno position is starved, none hoards", fontsize=7.8)

fig.suptitle("Measured allocation at the headline cell ($K{=}4$, $F{=}3$, $B{=}8$; 11,188 request-rounds)",
             fontsize=8.8, fontweight="bold", y=1.08)
fig.tight_layout()
save(fig, "fig13_alloc_distribution")

# ------------------------------------------------------------------ fig 14
# Draft-size ablation: kernel gain vs how far the vanilla draft step
# overshoots the verify pass. Numbers hand-copied from paper tab:draftdepth
# (Qwen3-32B, F=3, scheduler off; draft_ms, verify_ms, gain %).
OVERLAP_ROWS = [
    # draft, B, K, draft_ms, verify_ms, gain_pct
    ("0.6B", 1, 3, 16.1, 21.3, -0.2), ("0.6B", 1, 4, 20.2, 21.4, -0.2),
    ("0.6B", 8, 3, 19.9, 22.4,  0.9), ("0.6B", 8, 4, 25.3, 22.6,  7.3),
    ("1.7B", 1, 3, 20.8, 21.3,  5.8), ("1.7B", 1, 4, 26.5, 21.4, 11.6),
    ("1.7B", 8, 2, 17.9, 22.0, -0.6), ("1.7B", 8, 3, 25.0, 22.3, 13.1),
    ("1.7B", 8, 4, 32.9, 22.5, 18.2),
]
fig, ax = plt.subplots(figsize=(3.5, 2.7))
ax.axvspan(-7, 0, color="#f5f5f5", zorder=0)
ax.text(-3.6, 7.5, "draft hides under\nverify: no gain", ha="center",
        fontsize=6.4, color=INK2, style="italic")
ax.text(5.4, 2.2, "gain grows with\nthe overshoot", ha="center",
        fontsize=6.4, color=INK2, style="italic")
ax.axvline(0, color=AXIS, lw=0.9, ls="--", zorder=1)
ax.axhline(0, color=AXIS, lw=0.9, zorder=1)
for d, B, K, dm, vm, g in OVERLAP_ROWS:
    ax.scatter(dm - vm, g, s=34, zorder=3,
               c=GRAY if d == "0.6B" else BLUE,
               marker="o" if B == 1 else "s",
               edgecolors="white", linewidths=0.5)
    ax.annotate(f"K={K}", (dm - vm, g), textcoords="offset points",
                xytext=(5, -2.5), fontsize=5.6, color=INK2)
ax.set_xlim(-7, 11.5)
ax.set_xlabel("vanilla draft step $-$ verify pass (ms)", fontsize=7)
ax.set_ylabel("kernel gain over vanilla (%)", fontsize=7)
ax.tick_params(labelsize=6.5)
from matplotlib.lines import Line2D
ax.legend(handles=[
    Line2D([], [], color=GRAY, marker="o", ls="", ms=4.5, label="0.6B draft, $B{=}1$"),
    Line2D([], [], color=GRAY, marker="s", ls="", ms=4.5, label="0.6B draft, $B{=}8$"),
    Line2D([], [], color=BLUE, marker="o", ls="", ms=4.5, label="1.7B draft, $B{=}1$"),
    Line2D([], [], color=BLUE, marker="s", ls="", ms=4.5, label="1.7B draft, $B{=}8$"),
], fontsize=5.8, loc="upper left", handletextpad=0.2)
ax.set_title("Kernel gain is set by the draft--verify overlap", fontsize=8.2)
fig.tight_layout()
save(fig, "fig14_draft_size_overlap")

# ------------------------------------------------------------------ fig 15
# Request lifecycle on the draft GPU (schematic; paper sec 2.2).
C15_ROUND = "#2a78d6"   # deck blue: the repeating rounds
C15_HL = "#dce9f9"      # light blue: the step the kernels live in
C15_BOX = "#f5f5f5"
fig, ax15 = plt.subplots(figsize=(7.2, 3.4))
ax15.set_xlim(0, 20); ax15.set_ylim(0, 10.2); ax15.axis("off")
# top lane: one prefill, then rounds for the request's whole life
_box(ax15, 0.2, 8.2, 4.0, 1.8, "prompt prefill\n(once, stock causal kernel)",
     C15_BOX, ec=INK2, fs=6.8)
_arrow(ax15, (4.35, 9.1), (4.95, 9.1))
for i in range(3):
    _box(ax15, 5.1 + i * 2.95, 8.2, 2.7, 1.8, f"round {i+1}",
         C15_ROUND, ec=C15_ROUND, fs=7.2, tc="white")
ax15.text(14.2, 9.1, "$\\cdots$ hundreds of rounds,\nuntil the request finishes",
          fontsize=6.8, color=INK2, va="center")
ax15.text(0.2, 7.0, "inside one round (drafter)", fontsize=7.2, color=INK,
          fontweight="bold", va="center")
# middle lane: the steps of one round, left to right
_steps15 = [("get\nverdict", 2.0),
            ("assemble chain\ncached winner on a hit\nbackup on a miss", 4.0),
            ("glue forward\nKV + fork logits\nnothing generated", 3.8),
            ("allocate\nbranches", 2.4),
            ("tree decode\nx K steps", 2.6),
            ("cache and\nrespond", 2.4)]
_x15 = 0.2
_chain_cx = None
for _j, (_name, _w) in enumerate(_steps15):
    _box(ax15, _x15, 4.2, _w, 2.2, _name,
         C15_HL if _j == 2 else C15_BOX,
         ec=C15_ROUND if _j == 2 else INK2, fs=6.3,
         lw=1.2 if _j == 2 else 0.9)
    if _j == 1:
        _chain_cx = _x15 + _w / 2
    _x15 += _w
    if _j < len(_steps15) - 1:
        _arrow(ax15, (_x15, 5.3), (_x15 + 0.45, 5.3))
        _x15 += 0.45
# the round's one output leaves from the assemble step
_arrow(ax15, (_chain_cx, 4.2), (_chain_cx, 3.3))
_box(ax15, _chain_cx - 2.0, 1.2, 4.0, 2.1, "send result to verifier",
     C15_BOX, ec=INK2, fs=6.8)
fig.tight_layout()
save(fig, "fig15_request_lifecycle")
