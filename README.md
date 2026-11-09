<h1 align="center">Flash-SSD & SpecSched++</h1>

<h3 align="center">
Mask-free draft attention kernels and an online fan-out allocator for<br/>
asynchronous speculative decoding
</h3>

<p align="center">
  <img width="800" src="bench/figures/fig1_scaling_14b.png" />
</p>

This repository extends **Speculative Speculative Decoding (SSD / Saguaro)**
([Kumar, Dao, May — arXiv 2603.03251](https://arxiv.org/pdf/2603.03251),
upstream: [tanishqkumar/ssd](https://github.com/tanishqkumar/ssd)) with two
systems-plus-algorithms contributions, measured end to end on the same
engine, workload, and hardware:

1. **Flash-SSD** — the draft model's tree attention rewritten as three
   mask-free stages (paged-prefix split-KV, glue staircase, per-step tree
   decode with fused log-sum-exp merges). Vanilla SSD materializes a
   boolean attention mask that grows with speculation depth K; Flash-SSD
   never builds it, so draft rounds stay flat (~11–13 ms) where vanilla's
   explode (24→70 ms over K=4→10). Kernels win their shape or dispatch to
   FlashInfer where its tiles win — the shipped path never loses to it.
2. **SpecSched++** — an online fan-out allocator. Per round, per request,
   per position, it estimates acceptance from raw draft confidence, chains
   it into a stopping distribution, multiplies by the bonus-token match
   probability, and takes an exact two-level top-k over the expected gains.
   No pretuning, no offline fitting: a five-way estimator ablation showed
   uncalibrated confidence beats γ-calibrated, EMA-blended, and
   offline-fitted-table priors at both temperatures.

A third pillar (tree-of-trees mid-round forking) was built, verified
lossless, and measured **negative** with controls — shipped flag-off with
the when-it-pays analysis. See `WRITEUP.md` §6.

## Headline results

131k-token instrument (512 prompts across HumanEval/Alpaca/C4/UltraFeedback,
256 tokens each), greedy, A100-SXM4-40GB, Qwen3-0.6B draft. Full tables in
`bench/RESULTS_QUICK.md`; every number's provenance in `OPTIMIZATIONS.md`.

**Qwen3-14B (TP=2), across batch sizes — tok/s:**

| config | B=1 | B=2 | B=4 | B=8 | B=16 |
|---|---|---|---|---|---|
| Autoregressive | 67.0 | 131.2 | 258.9 | 493.0 | 926.6 |
| Authors' default (K=6) | — | 182.7 | 303.5 | 550.9 | 885.8 |
| Best static baseline | 125.7 | 245.9 | 418.6 | 746.1 | 1240.7 |
| **Ours (full stack)** | **144.6** | **284.7** | **531.1** | **941.1** | **1486.2** |

= **2.16 / 2.17 / 2.05 / 1.91 / 1.60× autoregressive** and +15–27% over the
best tuned static baseline at every batch size. Every showcase table
carries two static baselines: the best constant fan-out AND the paper's
own Theorem-12 geometric optimum (which, given its best budget, only ever
ties the constant — the budget choice is the whole game, and that is the
quantity SpecSched++ picks online).

**Qwen3-32B (TP=4 + draft GPU), the paper's original target:** ours 793.1
tok/s at B=8 = **2.01× AR, +47.0% over the authors' default**; 2.28× AR at
B=1. The allocator's hit-rate edge grows with model scale (+6.2 pt at 14B,
+6.6 pt at 32B at the headline budget) while the kernel edge concentrates
at batch. "Ours" = kernels + intra allocator at K=4 (the full stack): the
12-cell matched-budget matrix shows every system peaks at the same budget,
the kernel gain grows with K (+25→+31%), and the full stack owns the
(hit rate, throughput) Pareto frontier.

**External baselines (same instrument):** 1.54× vLLM 0.32 autoregressive,
3.53× vLLM draft-model speculative decoding.

**The 2×2 factorial (allocator × kernels, B=8):** each contribution stands
on its own and they are additive. The allocator on the authors' completely
unmodified engine is a drop-in, pure-algorithm win:

| B=8, tok/s (hit) | vanilla SSD | + intra allocator | allocator effect |
|---|---|---|---|
| K=4 (their best config) | 742.3 (.823) | 754.3 (.884) | +1.6%, +6.1 pt |
| K=6 (their default) | 550.9 (.804) | **594.0 (.879)** | **+7.8%, +7.5 pt** |
| + our kernels too | 930.6 / 719.9 | **941.1 / 752.7** | kernels: ~+25% in both contexts |

<p align="center">
  <img width="800" src="bench/figures/fig6_matched_budget_pareto.png" />
</p>

The full 12-cell matched-budget matrix (three systems × four budgets, one
box) shows every system peaks at the same budget (K=4 F=3), the kernel
gain grows with speculation depth (+25% → +31%), and the full stack owns
the entire hit-rate/throughput Pareto frontier. The allocator's hit
ceiling (.879–.884) is invariant to engine path, budget, and batch size.

Also included: two upstream engine fixes found during the batch sweeps
(scheduler admission thrash under deep queues — watermark guard; per-rank
KV-pool sizing asymmetry under tensor parallelism — all-reduce(MIN)), both
documented with evidence in `OPTIMIZATIONS.md`.

## Repository map

| file | what it is |
|---|---|
| `WRITEUP.md` | paper skeleton: every claim with its numbers |
| `OPTIMIZATIONS.md` | the ledger: every optimization/finding, wins AND losses, with measured impact |
| `bench/RESULTS_QUICK.md` | all result tables, newest first |
| `bench/figures/` | paper figures + `make_figures.py` (every number cited) |
| `DESIGN.md` | design document for both pillars |
| `AUDIT_AND_DEVIATIONS.md` | verification audit against arXiv 2603.03251v3 |
| `ssd/engine/spec_sched.py` | SpecSched++ allocator + acceptance priors |
| `ssd/engine/helpers/` | Flash-SSD kernels, mask helpers, CUDA-graph helpers |

## Setup

Requirements: Python 3.11+, CUDA ≥ 12.8. Developed and measured on A100s
(`SSD_CUDA_ARCH=8.0`); upstream was written on H100s (`9.0`).

```bash
git clone https://github.com/ttalati/ssd-flash-specsched && cd ssd-flash-specsched
uv sync                    # core deps
# uv sync --extra scripts  # add deps used by scripts/
source .venv/bin/activate
python -c "from ssd import LLM; print('ok')"
```

Environment: `SSD_HF_CACHE` points at the HuggingFace **hub** directory
(the one containing `models--org--name/`), `SSD_DATASET_DIR` at the
processed-dataset directory.

```bash
export SSD_HF_CACHE=/path/to/huggingface/hub
export SSD_DATASET_DIR=/path/to/processed_datasets
export SSD_CUDA_ARCH=8.0   # 8.0=A100, 9.0=H100, 8.9=L40/4090
```

Models and datasets download as upstream:
`python scripts/download_from_hf.py qwen` and
`python scripts/get_data_from_hf.py --num-samples 10000`.

## Usage

From `bench/`, always with `python -O`. `--numseqs` is per-dataset
(`--numseqs 128 --all` = 512 prompts).

```bash
cd bench

# Autoregressive baseline — Qwen3-14B TP=2
python -O bench.py --qwen --size 14 --gpus 2 --b 8 --numseqs 128 --output_len 256 --all

# Vanilla SSD (authors' algorithm) — +1 draft GPU
python -O bench.py --qwen --size 14 --gpus 3 --spec --async --k 6 --f 3 --backup fast --b 8 --numseqs 128 --output_len 256 --all

# Ours (full stack): Flash-SSD kernels + SpecSched++ intra allocator at the
# best budget (raw-confidence acceptance prior ships by default)
python -O bench.py --qwen --size 14 --gpus 3 --spec --async --k 4 --f 3 --backup fast --flash-ssd --dynamic-mode intra_seq --b 8 --numseqs 128 --output_len 256 --all

# Kernels-only ablation rung (no allocator)
python -O bench.py --qwen --size 14 --gpus 3 --spec --async --k 4 --f 3 --backup fast --flash-ssd --b 8 --numseqs 128 --output_len 256 --all

# Geometric static baseline (Thm 12) — fan-out list per depth
python -O bench.py --qwen --size 14 --gpus 3 --spec --async --k 4 --backup fast --flh 6 4 2 2 1 --b 8 --numseqs 128 --output_len 256 --all
```

For 32B: `--size 32 --gpus 5` (TP=4 target + 1 draft GPU).

### Flags and environment knobs added by this fork

| knob | effect |
|---|---|
| `--flash-ssd` | mask-free 3-stage draft attention (Flash-SSD kernels) |
| `--dynamic-mode intra_seq` | SpecSched++ per-request fan-out allocation (default off) |
| `--dynamic-mode batch_global` | level-2 cross-request auction (opt-in; parity-class, best hit) |
| `--flh f1 f2 ...` | static per-depth fan-out list (geometric baselines) |
| `SSD_ALLOC_PRIOR` | acceptance prior: `rawc` (default), `gamma`, `gamma_ema`, `abar` |
| `SSD_STAGE1` | stage-1 kernel dispatch: `auto` (default) / `triton` / `fi` |
| `SSD_MASTER_PORT` | rendezvous port (parallel bench lanes on one box) |
| `SSD_GREEDY_ADMIT=1` | restore upstream admission (disable thrash watermark) |
| `SSD_VERIFY_DEBUG=1` | pre-replay input validation on verify CUDA graphs |

A manuscript for Flash-SSD & SpecSched++ is in preparation; `WRITEUP.md`
is its working skeleton.
