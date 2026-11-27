#!/usr/bin/env python
"""Analyze an SSD_ALLOC_LOG dump: where the dynamic scheduler put its budget
vs where it predicted verification would stop vs where it actually stopped.

Usage:
    python analyze_alloc.py alloc_log_k4b8.pt [--fig alloc_dist.pdf]
"""
import argparse

import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="SSD_ALLOC_LOG .pt dump")
    ap.add_argument("--fig", default=None, help="optional output figure path")
    args = ap.parse_args()

    d = torch.load(args.path, map_location="cpu")
    K, f_max, rows = int(d["K"]), int(d["f_max"]), int(d["rows"])
    P = d["P_sum"] / max(rows, 1)  # model's mean stopping distribution
    counts = d["counts_sum"] / max(rows, 1)  # mean branches per position
    n_stops = d["stops"].sum().item()
    stops = d["stops"] / max(n_stops, 1.0)  # realized stop frequency
    hist = d["counts_hist"]  # [K+1, f_max+1]

    print(f"request-rounds logged: {rows}   verifier feedbacks: {int(n_stops)}")
    print(f"K={K}  f_max={f_max}  mean total branches/round: {counts.sum():.2f}\n")
    print(f"{'k':>3} {'mean P(stop=k)':>15} {'realized freq':>14} {'mean branches':>14}")
    for k in range(K + 1):
        print(
            f"{k:>3} {P[k].item():>15.3f} {stops[k].item():>14.3f}"
            f" {counts[k].item():>14.2f}"
        )

    print("\nper-position branch-count distribution (share of request-rounds):")
    share = hist / hist.sum(dim=1, keepdim=True).clamp(min=1)
    print("  k " + "".join(f"{c:>7}" for c in range(f_max + 1)))
    for k in range(K + 1):
        print(
            f"{k:>3} "
            + "".join(f"{share[k, c].item():>7.2f}" for c in range(f_max + 1))
        )

    if args.fig:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np

        ks = np.arange(K + 1)
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9))
        w = 0.38
        axes[0].bar(ks - w / 2, P.numpy(), w, label="model $\\bar P$(stop at $k$)")
        axes[0].bar(ks + w / 2, stops.numpy(), w, label="realized stop freq")
        axes[0].set_xlabel("stopping position $k$")
        axes[0].set_ylabel("probability")
        axes[0].legend(frameon=False, fontsize=8)
        axes[1].bar(ks, counts.numpy(), 0.6, color="#4878a8")
        axes[1].set_xlabel("stopping position $k$")
        axes[1].set_ylabel("mean branches allocated")
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Dynamic scheduler: predicted vs realized stops, and budget placement", fontsize=10)
        fig.tight_layout()
        fig.savefig(args.fig, bbox_inches="tight")
        print(f"\nfigure written to {args.fig}")


if __name__ == "__main__":
    main()
