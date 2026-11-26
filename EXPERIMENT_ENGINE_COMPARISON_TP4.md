# TP=4 Engine Comparison: Custom SSD Engine vs. SGLang vs. vLLM

## Research question

How does the custom speculative-decoding engine in this repository (`ssd`,
including vanilla async SSD and the full SpecSched++ + Flash-SSD stack)
perform relative to **SGLang** and **vLLM** when serving TP=4 target models on
A100-SXM4-40GB GPUs across the paper's model and batch-size operating points?

Primary outcomes per `(model, batch_size)` cell:
- **Decode throughput** (generated tokens / wall-clock seconds, `tok/s`).
- **End-to-end throughput** (prompt + generated tokens / wall-clock seconds, `tok/s`).
- **Relative speedups**: `ssd` (Vanilla and Full-Stack) vs. SGLang-AR, SGLang-SD,
  vLLM-AR, vLLM-SD, and `ssd`'s own AR / Sync-SD baselines.

## Hardware & environment isolation

All runs execute on one 8x NVIDIA A100-SXM4-40GB node with identical GPU
ordering and local-disk compiler caches:

| Setting | Value |
| --- | --- |
| GPUs | 4x A100-SXM4-40GB (`TP=4`) for AR, Sync-SD, SGLang, vLLM; 5x A100-SXM4-40GB (`TP=4` verifier ranks 0-3 + 1 draft GPU rank 4) for async SSD |
| `SSD_CUDA_ARCH` | `8.0` (Ampere `sm_80`) |
| Compiler caches | Local `/tmp` (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`) |
| Python environments | Three isolated envs per `bench/README.md` (FlashInfer versions conflict): `ssd` (`/tmp/specsched-env`), `sglang` (`sglang[all]==0.5.9`), `vllm` (`vllm==0.16.0`) |

> [!NOTE]
> The extra draft GPU used by async SSD (`5` GPUs vs. `4` GPUs for SGLang/vLLM/AR/Sync-SD)
> must be stated explicitly alongside all reported numbers, matching `paper/main.tex`.

## Model & batch-size matrix (TP=4)

On 40 GB A100s, `TP=4` provides 160 GB aggregate VRAM (40 GB/GPU). Model and
batch-size combinations are chosen to cover the paper's TP=4 models while
respecting 40 GB/GPU memory limits:

| Model pair | Target BF16 footprint (`TP=4`) | Draft model | Batch sizes (`B`) | Async SSD backup | Notes |
| --- | --- | --- | --- | --- | --- |
| **Qwen3-32B** | ~64 GB (~16 GB/GPU) | Qwen3-0.6B | `1, 2, 4, 8, 16` | `jit` at `B=1`; `fast` at `B>=2` | Paper's primary TP=4 setup (`paper/main.tex` Table `tab:32b`, `EXPERIMENT_SPECSCHED_VS_THEOREM12.md`). Already cached in `/tmp/specsched-hf/hub`. |
| **Llama-3.3-70B-Instruct** *(or 3.1-70B)* | ~140 GB (~35 GB/GPU) | Llama-3.2-1B-Instruct | `1` *(+ `2` feasibility probe)* | `jit` at `B=1` | ~5 GB/GPU headroom for KV cache, activations, and CUDA graphs. Run `B=1` as primary cell; probe `B=2` only if KV pool fits without OOM/thrashing. |

### Pre-flight requirements for Llama-70B
1. **Model alignment**: `bench/bench_paths.py` currently points `llama_70b` to
   `Llama-3.3-70B-Instruct`, whereas `bench/bench_helpers.py` resolves `--size 70`
   (non-EAGLE) to `Llama-3.1-70B-Instruct`. Pin **one identical 70B snapshot**
   across all three engines before running.
2. **Storage & download**: Only `Qwen3-32B` and `Qwen3-0.6B` are currently
   present in `/tmp/specsched-hf/hub`. Download the 70B target and 1B draft
   into `/tmp` (335 GB tmpfs available; `/` root has ~53 GB free).
3. **Memory flags**: Tune `--max_model_len` (e.g., `2048` or `4096`) and
   `--mem_frac` / `--gpu-memory-utilization` consistently so 70B fits cleanly at
   `TP=4` on 40 GB cards across all three engines.

## Engine arms

For each `(Model, B)` cell, evaluate up to eight arms:

| Arm | Engine | Mode | GPUs | Speculation config |
| --- | --- | --- | --- | --- |
| `vllm-ar` | vLLM `0.16.0` | Autoregressive | 4 (`TP=4`) | None |
| `vllm-sd` | vLLM `0.16.0` | Standalone draft SD | 4 (`TP=4`) | `method="draft_model"`, `num_speculative_tokens=K` |
| `sglang-ar` | SGLang `0.5.9` | Autoregressive | 4 (`TP=4`) | `--disable-radix-cache` |
| `sglang-sd` | SGLang `0.5.9` | Standalone draft SD | 4 (`TP=4`) | `--speculative-algorithm STANDALONE`, `--speculative-num-steps K-1`, `--speculative-eagle-topk 1`, `--speculative-num-draft-tokens K`, `--disable-radix-cache` |
| `ssd-ar` | `ssd` | Autoregressive | 4 (`TP=4`) | `--gpus 4` |
| `ssd-sync-sd` | `ssd` | Sync SD | 4 (`TP=4`) | `--gpus 4 --spec --k K` |
| `ssd-vanilla` | `ssd` | Async SSD (baseline) | 5 (`TP=4` + 1) | `--gpus 5 --spec --async --k K --f F --backup {jit\|fast}` |
| `ssd-fullstack` | `ssd` | Async SSD + SpecSched++ + Flash-SSD | 5 (`TP=4` + 1) | `--gpus 5 --spec --async --dynamic-mode intra_seq --flash-ssd --k K --f F --backup {jit\|fast}` |

### Lookahead `K` and fan-out `F` selection
- **Qwen3-32B**: Use `K=5` for `vllm-sd` / `sglang-sd` / `ssd-sync-sd` (matching
  `bench/run_sglang_bench.py`, `bench/run_vllm_bench.py`, and `paper/main.tex`
  Table `tab:grid`), and test `ssd-vanilla` at `(K=6, F=3)` (authors' default)
  and `ssd-fullstack` at the tuned operating point `(K=4, F=3)` / `(K=6, F=3)`.
- **Llama-70B (`B=1`)**: Use `K=5` across `vllm-sd`, `sglang-sd`, and `ssd-sync-sd`;
  for async `ssd`, profile `(K, F) in {(4, 3), (6, 3)}` on a short warmup split
  and freeze the best qualifying budget before the full run.

## Workload & fairness controls

- **Dataset**: Interleaved 4-dataset instrument (`humaneval`, `alpaca`, `gsm8k`,
  `ultrafeedback`), **128 prompts per dataset (512 total)**, raw prompts without
  chat template (`--all --numseqs 128`).
- **Generation**: Greedy (`temp = 0.0`), `ignore_eos = True`, `output_len = 256`
  (131,072 total generated tokens per run, matching `paper/main.tex` §3.2).
- **Warmup**: Run at least one full-batch warmup request before starting the
  timed loop (exclude server startup, weight loading, and CUDA graph capture).
- **Clean GPU state**: Between every run, terminate stale server/worker
  processes (`pkill`) and verify zero residual GPU memory via `nvidia-smi`.

## Required harness fixes before running `B > 1`

Inspection of `bench/` revealed three existing gaps that must be fixed in this
worktree before executing `B > 1` comparisons:

1. **Batch-size hardcoding in launchers**: `bench/run_sglang_bench.py` hardcodes
   `--max-running-requests 1` and `--b 1`; `bench/run_vllm_bench.py` hardcodes
   `--max-num-seqs 1` and `--b 1`. Both must accept `--b` and pass it to the
   server concurrency limit and eval client.
2. **Sequential client loop in `bench/vllm_eval_client.py`**: Lines 84-93 send
   requests sequentially (`for prompt in batch: requests.post(...)`) even when
   `--b > 1`. Update `vllm_eval_client.py` to dispatch each batch concurrently
   via `asyncio` + `aiohttp` (matching `bench/sglang_eval_client.py`).
3. **Token-count & EOS consistency**: Verify `ignore_eos=True` is honored by
   both SGLang and vLLM so every arm generates the same `512 x 256 = 131,072`
   completion tokens, and log server-reported completion token counts alongside
   wall-clock time.

## Execution & reporting protocol

1. **Preflight smoke test**: Run `16` prompts (`--numseqs 4 --all`, `output_len=64`)
   on Qwen3-32B (`B=1` and `B=8`) and Llama-70B (`B=1`) across all three engines
   to verify VRAM fit, `ignore_eos`, and concurrent batching.
2. **Paired repetitions**: Run **3 repetitions** per `(Model, B, Arm)` cell,
   alternating engine order to control for thermal/system drift.
3. **Metrics to record**:
   - Decode throughput (`tok/s`), end-to-end throughput (`tok/s`), mean/median
     across repetitions, and min-max spread.
   - Latency per request (`s/req`).
   - Speedup of `ssd-fullstack` and `ssd-vanilla` vs. `vllm-ar`, `vllm-sd`,
     `sglang-ar`, `sglang-sd`, `ssd-ar`, and `ssd-sync-sd`.
   - For `ssd` arms: cache hit rate, accepted tokens per round, and draft/verify
     timing breakdown.
4. **Correctness check**: Spot-check greedy output parity across engines on a
   shared prompt subset and flag any tokenizer/template discrepancies.
