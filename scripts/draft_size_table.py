#!/usr/bin/env python3
"""Summarize the draft-size ablation logs written by scripts/draft_size.sh.

Reads bench/runs/draftsize/t<size>_b<B>_k<K>_<system>_d<draft>_r<rep>.log and
prints a markdown table: one row per (target, B, K, system), one column group
per draft model, plus the kernel / scheduler effects for each draft.

    python scripts/draft_size_table.py                 # print to stdout
    python scripts/draft_size_table.py > bench/DRAFT_SIZE_RESULTS.md
"""
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "bench" / "runs" / "draftsize"
NAME = re.compile(r"t(?P<size>\d+)_b(?P<b>\d+)_k(?P<k>\d+)(?:f(?P<f>\d+))?_(?P<sys>van|sched|flash|full)_d(?P<d>\d+)_r(?P<r>\d+)\.log$")
PATTERNS = {
    "tps": re.compile(r"Total Throughput: ([\d.]+)tok/s"),
    "hit": re.compile(r"Avg Cache Hits: ([\d.]+)"),
    "draft_ms": re.compile(r"Avg draft step time \(ms\): ([\d.]+)"),
    "verify_ms": re.compile(r"Avg target verify time \(ms\): ([\d.]+)"),
}
SYSTEMS = ["van", "sched", "flash", "full"]
LABEL = {"van": "vanilla SSD", "sched": "+ scheduler", "flash": "+ kernels", "full": "full stack"}
DRAFT = {"06": "0.6B", "17": "1.7B", "4": "4B"}


def parse(path):
    text = path.read_text(errors="replace")
    out = {}
    for key, pat in PATTERNS.items():
        hits = pat.findall(text)
        if hits:
            out[key] = float(hits[-1])
    return out


def mean(xs):
    return statistics.fmean(xs) if xs else None


def cell(runs):
    """'tok/s (hit)' for one cell; adds the min-max range when repeated."""
    tps = [r["tps"] for r in runs if "tps" in r]
    if not tps:
        return "failed" if runs else "—"
    s = f"{mean(tps):.1f}"
    if len(tps) > 1:
        s += f" [{min(tps):.1f}–{max(tps):.1f}, n={len(tps)}]"
    hit = mean([r["hit"] for r in runs if "hit" in r])
    return s + (f" ({hit:.3f})" if hit is not None else "")


def pct(new, old):
    if new is None or old is None:
        return "—"
    return f"{(new / old - 1) * 100:+.1f}%"


def main():
    if not RUNS.is_dir():
        sys.exit(f"no logs at {RUNS} — run scripts/draft_size.sh first")
    data = defaultdict(list)          # (size, b, k, f, sys, draft) -> [metrics]
    commits = set()
    for path in sorted(RUNS.glob("t*.log")):
        m = NAME.search(path.name)
        if not m:
            continue
        key = (int(m["size"]), int(m["b"]), int(m["k"]), int(m["f"] or 3), m["sys"], m["d"])
        data[key].append(parse(path))
        first = path.open(errors="replace").readline()
        c = re.search(r"commit=(\w+)", first)
        if c:
            commits.add(c.group(1))
    if not data:
        sys.exit(f"no finished cells in {RUNS}")

    drafts = sorted({k[5] for k in data}, key=lambda d: float(d[0] + "." + d[1:]) if len(d) > 1 else float(d))
    groups = sorted({k[:4] for k in data})

    def tps(group, system, d):
        return mean([r["tps"] for r in data.get((*group, system, d), []) if "tps" in r])

    def metric(group, system, d, name):
        return mean([r[name] for r in data.get((*group, system, d), []) if name in r])

    print("# Draft-size ablation\n")
    print("tok/s (cache-hit rate); 131k-token instrument, greedy. Budget = (K+1) x F branches. "
          f"Commit(s): {', '.join(sorted(commits)) or 'unknown'}.\n")
    for g in groups:
        size, b, k, f = g
        print(f"## Qwen3-{size}B target, B={b}, K={k}, F={f} (budget {(k + 1) * f})\n")
        print("| system | " + " | ".join(f"{DRAFT.get(d, d)} draft" for d in drafts) + " |")
        print("|---|" + "---|" * len(drafts))
        for s in SYSTEMS:
            if not any((*g, s, d) in data for d in drafts):
                continue
            print(f"| {LABEL[s]} | " + " | ".join(cell(data.get((*g, s, d), [])) for d in drafts) + " |")
        rows = [
            ("kernel effect (kernels vs vanilla)", "flash", "van"),
            ("scheduler effect (scheduler vs vanilla)", "sched", "van"),
            ("full stack vs vanilla", "full", "van"),
        ]
        for label, new, old in rows:
            vals = [pct(tps(g, new, d), tps(g, old, d)) for d in drafts]
            if any(v != "—" for v in vals):
                print(f"| *{label}* | " + " | ".join(vals) + " |")
        for label, sysname, name in (("draft step, vanilla (ms)", "van", "draft_ms"),
                                     ("draft step, kernels (ms)", "flash", "draft_ms"),
                                     ("target verify, vanilla (ms)", "van", "verify_ms")):
            vals = [metric(g, sysname, d, name) for d in drafts]
            if any(v is not None for v in vals):
                print(f"| *{label}* | " + " | ".join("—" if v is None else f"{v:.2f}" for v in vals) + " |")
        print()


if __name__ == "__main__":
    main()
