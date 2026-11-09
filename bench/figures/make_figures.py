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
BLUE = "#2a78d6"      # ours / flash family
ORANGE = "#eb6834"    # best static baseline
AQUA = "#1baf7a"      # authors' default (K=6 constant)
YELLOW = "#eda100"    # sync speculative decoding
BLUE_LIGHT = "#6da7ec"   # de-emphasized bars/dots (blue-300)
BLUE_DARK = "#184f95"    # emphasized bar/dot (blue-600)
GRAY = "#898781"      # reference baselines (AR), muted ink
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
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
ours = [145.1, 282.3, 535.8, 929.6, 1463.7]
best_static = [125.7, 245.9, 418.6, 746.1, 1240.7]
default6 = [None, 182.7, 303.5, 550.9, 885.8]
sync_sd = [92.1, 163.7, 278.4, 457.8, 724.6]
ar = [67.0, 131.2, 258.9, 493.0, 926.6]

fig, ax = plt.subplots(figsize=(4.9, 3.3))
ax.set_xscale("log", base=2)
ax.set_yscale("log")
series = [
    ("Ours (Flash-SSD, K=4)", ours, BLUE, "o", 2.2),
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
ends = [("Ours", 1463.7, BLUE), ("Best static", 1240.7, ORANGE),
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
    ("Ours: Flash-SSD (K=4)", 778.4, .795),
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
ax.annotate("1.97× AR, +44.3% vs default", (778.4, 6), xytext=(4, -11),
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
axa.plot([], [], "o", ms=7, color=BLUE, label="+ SpecSched++ intra")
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
