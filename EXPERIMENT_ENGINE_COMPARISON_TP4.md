# TP=4 Engine Comparison (Proof of Concept): Custom Engine (`ssd`) vs. SGLang vs. vLLM

## Research question

How does the custom inference engine in this repository (`ssd`) perform
relative to **SGLang** and **vLLM** on **basic autoregressive decoding (`ar`)**
and **normal (synchronous) speculative decoding (`sd`)** when serving `TP=4`
target models on A100-SXM4-40GB GPUs at batch sizes `1` and `2`?

Primary outcomes per `(model, batch_size)` cell:
- **Decode-only throughput** (generated tokens / decode-only seconds, `tok/s`,
  excluding prefill time).
- **Relative speedups**: `ssd` vs. SGLang and vLLM in both `ar` and `sd` modes,
  and each engine's `sd` speedup over its own `ar` baseline.

## Hardware & environment isolation

All runs use the **exact same 4 GPUs (`TP=4`)** across every engine and mode on
one 8x NVIDIA A100-SXM4-40GB node, with local-disk compiler caches:

| Setting | Value |
| --- | --- |
| GPUs | 4x A100-SXM4-40GB (`TP=4`) for every arm (`ssd`, SGLang, vLLM). In `ssd` sync-SD, `DraftRunner` is colocated on rank 0 (`--gpus 4 --spec`). |
| `SSD_CUDA_ARCH` | `8.0` (Ampere `sm_80`) |
| Compiler caches | Local `/tmp` (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_BASE`) |
| Python environments | Three isolated envs per `bench/README.md` (FlashInfer versions conflict): `ssd` (`/tmp/specsched-env`), `sglang` (`sglang[all]==0.5.9`), `vllm` (`vllm==0.16.0`) |

## Model & batch-size matrix (`TP=4`)

Per the original SSD paper (`paper/Speculative Speculative Decoding.pdf`,
pp. 2, 29-30), the Llama-3 70B pair is **`Llama-3.1-70B-Instruct`** with
**`Llama-3.2-1B-Instruct`** as the standalone draft model. Both model families
are tested at **`B ∈ {1, 2}`** for this proof-of-concept comparison:

| Model pair | Target BF16 footprint (`TP=4`) | Draft model | Batch sizes (`B`) | Notes |
| --- | --- | --- | --- | --- |
| **Qwen3-32B** | ~64 GB (~16 GB/GPU) | Qwen3-0.6B | `1, 2` | ~24 GB/GPU headroom on 40 GB A100s. Already cached in `/tmp/specsched-hf/hub`. |
| **Llama-3.1-70B-Instruct** | ~140 GB (~35 GB/GPU) | Llama-3.2-1B-Instruct | `1, 2` | Original SSD paper's exact 70B/1B pair. ~5 GB/GPU headroom on 40 GB A100s; in `ssd` sync-SD, GPU 0 also holds the 1B draft (~2.5 GB) + draft KV cache, so preflight memory sizing (`max_model_len`, `gpu_memory_utilization`) is required. |

### Pre-flight requirements & known limitations
1. **Path alignment**: `bench/bench_paths.py` currently defaults `llama_70b` to
   `Llama-3.3-70B-Instruct`, whereas `bench/bench_helpers.py` resolves `--size 70`
   (non-EAGLE) to `Llama-3.1-70B-Instruct`. Set `BENCH_LLAMA_70B` (and/or update
   `bench/bench_paths.py`) to `Llama-3.1-70B-Instruct` so all three engines load
   the exact same snapshot.
2. **Llama-3.1-70B-Instruct host blocker**: Only `Qwen3-32B` and `Qwen3-0.6B` are
   currently cached in `/tmp/specsched-hf/hub`. On the current host, `/dev/root`
   has ~33–53 GB free (vs. ~140 GB needed for BF16 70B weights) and no HF auth
   token is configured, so `Llama-3.1-70B-Instruct` cannot be downloaded on this
   host without additional disk and `HF_TOKEN`.
3. **vLLM `0.16.0` `draft_model` limitations**: In `vllm==0.16.0`,
   `DraftModelProposer` (`vllm/v1/spec_decode/draft_model.py`) forces
   `draft_tensor_parallel_size == tensor_parallel_size` (sharding the tiny 0.6B
   draft across `TP=4` GPUs, adding `280` TP all-reduces per `K=5` round) and
   disables async scheduling (`Async scheduling not supported with draft_model-based
   speculative decoding`). As a result, `vllm-sd` is slower than `vllm-ar` at
   `TP=4` (consistent with `paper/main.tex`).
4. **Memory flags on 40 GB A100s**: Set a shared conservative `--max_model_len`
   (e.g., `4096`) and tune `--mem_frac` / `--gpu-memory-utilization`
   so both `B=1` and `B=2` fit without OOM or KV-pool thrashing.

## Engine arms

For each `(Model, B)` cell (`4` cells total: `{Qwen3-32B, Llama-3.1-70B} × {B=1, B=2}`),
evaluate **6 arms** (all on 4 GPUs, `TP=4`):

| Arm | Engine | Mode | Speculation config |
| --- | --- | --- | --- |
| `vllm-ar` | vLLM `0.16.0` | Autoregressive | None (`--tensor-parallel-size 4`) |
| `vllm-sd` | vLLM `0.16.0` | Standalone draft SD | `method="draft_model"`, `num_speculative_tokens=K` |
| `sglang-ar` | SGLang `0.5.9` | Autoregressive | `--tp 4 --disable-radix-cache` |
| `sglang-sd` | SGLang `0.5.9` | Standalone draft SD | `--tp 4 --speculative-algorithm STANDALONE --speculative-num-steps K-1 --speculative-eagle-topk 1 --speculative-num-draft-tokens K --disable-radix-cache` |
| `ssd-ar` | `ssd` | Autoregressive | `--gpus 4` |
| `ssd-sync-sd` | `ssd` | Sync SD (`SpeculatorSync`) | `--gpus 4 --spec --k K` |

### Speculative lookahead `K`
- Use **`K = 5`** across all `sd` arms (`num_draft_tokens=5` / `num_steps=4` in
  SGLang, `num_speculative_tokens=5` in vLLM, `--k 5` in `ssd`), matching the
  defaults in `bench/run_sglang_bench.py`, `bench/run_vllm_bench.py`, and
  `sync-SD (K=5)` in `paper/main.tex` Table `tab:grid`.

## Workload & fairness controls

- **Dataset**: Interleaved 4-dataset instrument (`humaneval`, `alpaca`, `gsm8k`,
  `ultrafeedback`), **128 prompts per dataset (512 total)**, raw prompts without
  chat template (`--all --numseqs 128`).
- **Generation**: Greedy (`temp = 0.0`), `ignore_eos = True`, `output_len = 512`
  (262,144 total generated tokens per run, matching `bench/bench.py` and
  `bench/README.md`).
- **Decode-only timing (excluding prefill)**:
  - In `ssd`: use `METRICS["decode_total_tokens"] / METRICS["decode_total_time"]`
    (already excludes prefill steps in `ssd/engine/llm_engine.py`).
  - In SGLang and vLLM: `bench/sglang_eval_client.py` and
    `bench/vllm_eval_client.py` currently divide `total_completion_tokens` by
    end-to-end request wall-clock time (which includes prefill). Update both
    clients to measure decode-only time (e.g., via `stream=True` to subtract
    time-to-first-token per batch/request, or server `/metrics` decode ITL) so
    prefill is excluded consistently across all three engines.
- **Warmup**: Run at least one full-batch warmup request before starting the
  timed loop (exclude server startup, weight loading, and CUDA graph capture).
- **Clean GPU state**: Between every run, terminate stale server/worker
  processes (`pkill`) and verify zero residual GPU memory via `nvidia-smi`.

## Required harness fixes before running `B = 2`

Inspection of `bench/` revealed three existing gaps that must be fixed in this
worktree before executing `B = 2` comparisons:

1. **Batch-size hardcoding in launchers**: `bench/run_sglang_bench.py` hardcodes
   `--max-running-requests 1` and `--b 1`; `bench/run_vllm_bench.py` hardcodes
   `--max-num-seqs 1` and `--b 1`. Both must accept `--b` and pass it to the
   server concurrency limit and eval client.
2. **Sequential client loop in `bench/vllm_eval_client.py`**: Lines 84-93 send
   requests sequentially (`for prompt in batch: requests.post(...)`) even when
   `--b > 1`. Update `vllm_eval_client.py` to dispatch each batch concurrently
   via `asyncio` + `aiohttp` (matching `bench/sglang_eval_client.py`).
3. **Token-count, EOS, & decode-only timing**: Verify `ignore_eos=True` is
   honored by both SGLang and vLLM so every arm generates the same
   `512 × 512 = 262,144` completion tokens, log server-reported completion token
   counts, and exclude prefill time (via streaming TTFT subtraction or `/metrics`)
   to match `ssd`'s decode-only metric.

## Execution & reporting protocol

1. **Preflight smoke test**: Run `16` prompts (`--numseqs 4 --all`, `output_len=64`)
   on Qwen3-32B and Llama-3.1-70B at `B=1` and `B=2` across all three engines
   to verify VRAM fit (especially GPU 0 for `ssd-sync-sd` on 70B), `ignore_eos`,
   and concurrent batching.
2. **Paired repetitions**: Run **3 repetitions** per `(Model, B, Arm)` cell,
   alternating engine order to control for thermal/system drift.
3. **Metrics to record**:
   - Decode-only throughput (`tok/s`, excluding prefill), mean/median across
     repetitions, and min-max spread.
   - Decode latency per request (`s/req`).
   - Speedup of `ssd-ar` / `ssd-sync-sd` vs. `vllm-ar` / `vllm-sd` and
     `sglang-ar` / `sglang-sd`, plus `sd / ar` speedup within each engine.
   - For `ssd-sync-sd`: mean accepted tokens per verification step.
4. **Correctness check**: Spot-check greedy output parity across engines on a
   shared prompt subset and flag any tokenizer/template discrepancies.
