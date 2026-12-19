# Mask-Free Kernels and Dynamic Speculation Scheduling for Speculative-Speculative Decoding

**Sara Kothari, Julian Reed, Tanush Talati**

This repository implements **Flash-SSD** and a **Dynamic Speculation Scheduler** on top of **Speculative Speculative Decoding (SSD / Saguaro)** ([Kumar, Dao, May — arXiv:2603.03251](https://arxiv.org/abs/2603.03251), upstream: [tanishqkumar/ssd](https://github.com/tanishqkumar/ssd)):

1. **Dynamic Speculation Scheduler (`ssd/engine/spec_sched.py`)** — replaces SSD's static $(K+1) \times F$ fan-out grid with an online per-round, per-request policy. Using the draft model's own raw softmax confidence $c(j)$ to form a stopping distribution $P(\text{stop at } k)$ and scoring each candidate branch by $G(k, m) = P(\text{stop at } k) \cdot g(k, m)$, a two-level GPU-native top-$k$ places the branch budget where verification is most likely to land. Requires no offline fitting or calibration. Also includes an opt-in cross-request auction (`batch_global`).
2. **Flash-SSD (`ssd/engine/flash_ssd_attn.py`, `ssd/engine/flash_ssd_graphs.py`)** — rewrites the draft model's tree attention into three mask-free stages:
   - **Stage 1 (prefix):** dense, unmasked paged attention over the frozen verified prefix, planned once per round and reused across all $K$ decode steps, with shape-based dispatch between custom Triton split-KV kernels and FlashInfer.
   - **Stage 2 (glue) & Stage 3 (tree decode):** a fused Triton kernel encoding the glue staircase (`col <= parent_k`) and branch-major scratchpad (`0..t`) as loop bounds rather than a materialized boolean mask, with exact base-2 log-sum-exp recombination against Stage 1 fused into the epilogue.
3. **Engine optimizations** — includes greedy fast paths, a CUDA-graph-compatible 1-barrier P2P NVLink all-reduce (`ssd/layers/p2p_allreduce.py`), small-batch BF16 GEMV kernels (`ssd/layers/gemv.py`), and two upstream engine fixes (KV-pool admission watermark and TP-consistent KV pool sizing via `all_reduce(MIN)`).

## Headline Results

Qwen3-32B target (`TP=4`) with Qwen3-0.6B draft (`1` GPU) on `5× NVIDIA A100-SXM4-40GB`, greedy decoding, decode-only throughput (tok/s) across 128 prompts (32 each from HumanEval, GSM8K, Alpaca, UltraFeedback), 256 output tokens each:

| Implementation | B=1 | B=2 | B=4 | B=8 | B=16 |
|---|---:|---:|---:|---:|---:|
| Custom Engine AR | 62.80 | 119.83 | 222.55 | 434.38 | 830.94 |
| Custom Engine SD (K=5) | 101.87 | 188.06 | 348.07 | 669.19 | 1070.36 |
| SGLang AR | 60.75 | 121.27 | 237.78 | 463.52 | 880.95 |
| SGLang SD (K=5) | 106.23 | 178.38 | 325.96 | 593.18 | 1024.23 |
| Uniform SSD (untuned) | 119.97 | 196.07 | 354.60 | 651.71 | 1153.10 |
| Uniform SSD (tuned) | 131.29 | 226.39 | 394.75 | 709.42 | 1269.77 |
| Uniform + Flash-SSD | 146.26 | 256.43 | 452.62 | 789.47 | 1305.18 |
| **Dynamic Schedule + Flash-SSD** | **146.87** | **259.96** | **460.70** | **810.18** | **1340.69** |

Up to **2.3×** autoregressive throughput, **1.4×** synchronous speculative decoding, and **+6–17%** over the best-tuned static SSD configuration.

## Repository Layout

| Path | Description |
|---|---|
| `ssd/engine/spec_sched.py` | Online dynamic speculation scheduler (`intra_seq` and `batch_global`) |
| `ssd/engine/flash_ssd_attn.py` | Mask-free Flash-SSD Triton kernels, split-KV Stage 1, and branch-major scratchpad |
| `ssd/engine/flash_ssd_graphs.py` | CUDA graph capture and shape-based Stage-1 dispatch for Flash-SSD |
| `ssd/engine/draft_runner.py` | Asynchronous draft loop integrating Flash-SSD and dynamic scheduling |
| `ssd/layers/p2p_allreduce.py` | 1-barrier P2P NVLink all-reduce kernel for TP=4 |
| `ssd/layers/gemv.py` | Small-batch BF16 GEMV and decode-state update kernels |
| `bench/bench.py` | End-to-end benchmark driver |
| `scripts/` | Model (`download_from_hf.py`) and dataset (`get_data_from_hf.py`) download helpers |
| `tests/` | Unit tests for the dynamic scheduler and Flash-SSD attention kernels |

## Setup

Requirements: Python 3.11–3.12, CUDA ≥ 12.8. Developed and benchmarked on NVIDIA A100-SXM4-40GB (`SSD_CUDA_ARCH=8.0`).

```bash
uv sync                    # core dependencies
# uv sync --extra scripts  # optional deps for scripts/
# uv sync --extra test     # optional deps for pytest
source .venv/bin/activate
python -c "from ssd import LLM; print('ok')"
```

Set environment variables for model and dataset paths:

```bash
export SSD_HF_CACHE=/path/to/huggingface/hub
export SSD_DATASET_DIR=/path/to/processed_datasets
export SSD_CUDA_ARCH=8.0   # 8.0=A100, 9.0=H100, 8.9=L40/4090
```

Download models and datasets:

```bash
python scripts/download_from_hf.py qwen
python scripts/get_data_from_hf.py --num-samples 10000
```

## Usage

Run from `bench/` with `python -O`. Use `--backup jit` at `B=1` and `--backup fast` at `B>=2`.

```bash
cd bench

# Autoregressive baseline (Qwen3-32B, TP=4)
python -O bench.py --qwen --size 32 --gpus 4 --b 8 --numseqs 32 --output_len 256 --all

# Vanilla SSD baseline (TP=4 target + 1 draft GPU)
python -O bench.py --qwen --size 32 --gpus 5 --spec --async --k 3 --f 2 --backup fast --b 8 --numseqs 32 --output_len 256 --all

# Uniform + Flash-SSD
python -O bench.py --qwen --size 32 --gpus 5 --spec --async --k 4 --f 3 --backup fast --flash-ssd --b 8 --numseqs 32 --output_len 256 --all

# Full stack: Dynamic Schedule + Flash-SSD
python -O bench.py --qwen --size 32 --gpus 5 --spec --async --k 4 --f 3 --backup fast --flash-ssd --dynamic-mode intra_seq --b 8 --numseqs 32 --output_len 256 --all
```

### Key Flags and Environment Variables

| Flag / Env Var | Effect |
|---|---|
| `--flash-ssd` | Enable mask-free 3-stage Flash-SSD draft attention kernels |
| `--dynamic-mode intra_seq` | Enable per-request online dynamic speculation scheduling |
| `--dynamic-mode batch_global` | Enable opt-in cross-request auction (requires `--flash-ssd`) |
| `--f-max N` | Optional per-position branch cap for dynamic scheduling |
| `--flh f0 f1 ...` | Static per-depth fan-out list |
| `SSD_STAGE1` | Stage-1 kernel dispatch: `auto` (default), `triton`, or `fi` |
| `SSD_FAST_GEMV` | Enable small-batch BF16 GEMV kernel (`1` default, `0` to disable) |
| `SSD_P2P_AR` | Enable TP=4 P2P NVLink all-reduce (`1` default, `0` to disable) |
| `SSD_MASTER_PORT` | Rendezvous port for distributed workers |

## Tests

CPU unit tests run without a GPU (CUDA kernel tests run automatically when a GPU is available):

```bash
pytest tests/ -q
```

## License

MIT — see [LICENSE](LICENSE).
