"""Fit the entropy-binned rank-CDF table (#26) from a logging pass.

Usage:
  SSD_LOG_RANKCDF=/tmp/rc_counts.pt python -O bench.py ... --dynamic-mode intra_seq
  python scripts/fit_rankcdf.py /tmp/rc_counts.pt ssd/assets/rankcdf_qwen14.pt

Input: {"counts": [nbins, f_max+1], "edges": [nbins-1], "f_max": int}
  counts[b, m] = times the target's actual token was the draft's rank-(m+1)
  candidate at a position whose entropy fell in bin b; column f_max = target
  token outside the top-f_max list (never coverable).
Output: {"table": [nbins, f_max] CDF, "edges": [nbins-1]} — CDF_m = P(target
  token within top-m | entropy bin), denominator includes the miss column so
  the CDF honestly tops out below 1. The scheduler ctor isotonically projects
  it (D9) so the blended hit curve stays concave and greedy stays exact.
"""

import sys

import torch


def main():
    src, dst = sys.argv[1], sys.argv[2]
    blob = torch.load(src, map_location="cpu")
    counts, edges = blob["counts"].double(), blob["edges"]
    nbins, cols = counts.shape
    f_max = cols - 1
    total = counts.sum(dim=1, keepdim=True)
    # Laplace smoothing so empty bins fall back to a mild uniform prior
    # rather than a hard zero curve.
    pmf = (counts + 1.0) / (total + cols)
    table = pmf[:, :f_max].cumsum(dim=1).float()  # [nbins, f_max] CDF
    torch.save({"table": table, "edges": edges}, dst)
    print(f"bins={nbins} f_max={f_max} samples={int(total.sum().item())}")
    for b in range(nbins):
        n = int(total[b].item())
        row = " ".join(f"{v:.3f}" for v in table[b, : min(f_max, 6)])
        print(f"  bin {b}: n={n:>8d} cdf[:6]= {row}")
    print(f"saved -> {dst}")


if __name__ == "__main__":
    main()
