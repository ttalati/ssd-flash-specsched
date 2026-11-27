# TP=4 Engine Optimizations (`ssd` vs. SGLang & vLLM)

This document records the optimizations applied to the `ssd` engine on branch
`engine_comparison_tp4` to close the throughput gap with SGLang `0.5.9` and
vLLM `0.16.0` on `Qwen3-32B` (`TP=4`, `4× NVIDIA A100-SXM4-40GB`, `Qwen3-0.6B`
draft at `K=5`, `output_len=512`, decode-only throughput excluding prefill).

## Summary of Results (`Qwen3-32B`, `TP=4`, `32` interleaved prompts, `output_len=512`, `K=5`)

| Batch Size | Mode | Baseline `ssd` *(64 tok)* | Optimized `ssd` *(512 tok)* | SGLang `0.5.9` *(512 tok)* | vLLM `0.16.0` *(512 tok / 64 tok)* | `ssd` vs. `max(SGLang, vLLM)` |
| --- | --- | --- | --- | --- | --- | --- |
| `B=1` | `AR` | `50.64` | **`62.71 tok/s`** | `60.69 tok/s` | `59.89 tok/s` | **`+2.02 tok/s`** *(faster)* |
| `B=1` | `SD` | `83.90` | **`108.50 tok/s`** | `109.39 tok/s` | `14.54` *(64 tok)* | `-0.89 tok/s` *(within 1 tok/s)* |
| `B=2` | `AR` | `100.41` | **`119.01 tok/s`** | `121.18 tok/s` | `118.15 tok/s` | `-2.17 tok/s` *(within 5 tok/s)* |
| `B=2` | `SD` | `149.14` | **`197.78 tok/s`** | `175.96 tok/s` | `25.51` *(64 tok)* | **`+21.82 tok/s`** *(faster)* |
| `B=4` | `AR` | — | **`221.47 tok/s`** | `237.43 tok/s` | `233.77 tok/s` | `-15.96 tok/s` |
| `B=4` | `SD` | — | **`347.94 tok/s`** | `334.84 tok/s` | — | **`+13.10 tok/s`** *(faster)* |
| `B=8` | `AR` | — | **`430.89 tok/s`** | `461.80 tok/s` | `457.81 tok/s` | `-30.91 tok/s` |
| `B=8` | `SD` | — | **`623.04 tok/s`** | `594.11 tok/s` | — | **`+28.93 tok/s`** *(faster)* |
| `B=16` | `AR` | — | **`822.93 tok/s`** | `879.56 tok/s` | `873.87 tok/s` | `-56.63 tok/s` |
| `B=16` | `SD` | — | **`931.30 tok/s`** | `1006.20 tok/s` | — | `-74.90 tok/s` |

*(All Optimized `ssd`, SGLang `0.5.9`, and vLLM `0.16.0` `AR` cells above were measured on commit `d9cf4c8` with identical settings: `32` interleaved prompts = `8` per dataset across HumanEval, Alpaca, GSM8K, UltraFeedback, `output_len=512`, `K=5`, `max_model_len=4096`, `temp=0.0`, `TP=4` on `4× A100-SXM4-40GB` GPUs `4,5,6,7`, decode-only throughput excluding prefill. Results saved in `bench/results/tp4-uniform-512/`.)*

## Optimizations Applied

### 1. Custom 1-Barrier Multi-CTA P2P NVLink All-Reduce ([ssd/layers/p2p_allreduce.py](ssd/layers/p2p_allreduce.py), [ssd/layers/linear.py](ssd/layers/linear.py))
- **Bottleneck**: `RowParallelLinear` called `torch.distributed.all_reduce` (NCCL) 128 times per forward pass on `Qwen3-32B` (`64` layers × `2`), taking `~2.37 ms/step` at `B=1` and `~2.90 ms/step` at `B=4`.
- **Change**: Implemented a CUDA-graph-compatible 1-barrier ping-pong P2P NVLink all-reduce kernel (`p2p_ar4_mcta_bf16_kernel`) using `cudaIpcMemHandle_t` peer buffers (`2` alternating slots of `524,288` `bf16` elements) and per-CTA system-fence flags (`4` CTAs × `256` threads for `numel < 20480`; `16` CTAs × `256` threads for `numel >= 20480`).
- **Measured impact**: Reduced 128× all-reduce latency to `1.01 ms` (`M=1`), `1.07 ms` (`M=2`), `1.09 ms` (`M=4`), `1.19 ms` (`M=8`), and `1.41 ms` (`M=16`).

### 2. Warp-Level BF16 GEMV Kernel for `M ∈ {1, 2}` ([ssd/layers/gemv.py](ssd/layers/gemv.py), [ssd/layers/linear.py](ssd/layers/linear.py), [ssd/layers/embed_head.py](ssd/layers/embed_head.py))
- **Bottleneck**: For `M ∈ {1, 2}`, `F.linear` (cuBLAS) used `128×64` Tensor-Core tiles, taking `25.0 µs` on `qkv_proj` (`5120 → 2560`) and `20.5 µs` on `o_proj` (`1280 → 5120`).
- **Change**: Added `bf16_gemv_kernel<1>` and `<2>` (`4` warps/block, 1 warp per output row, `uint4` vectorized loads, warp-shuffle reduction) in `fast_linear` for `M ∈ {1, 2}`. (Tested `M=4, 8, 16` as well: `F.linear` cuBLAS Tensor Cores remain faster overall at `M ≥ 4`.)
- **Measured impact**: `1.89–2.26×` faster than `F.linear` on `QKV`/`O` projections at `M=1, 2` (`~2.5 ms/step` saved at `M=1`).

### 3. Zero-Pickle Raw-SHM Decode IPC & Spin-Poll Wakeup ([ssd/engine/model_runner.py](ssd/engine/model_runner.py))
- **Bottleneck**: Every decode step pickled full `Sequence` objects (`token_ids` lists up to 4096 ints) into `SharedMemory`, signaled 3 worker processes via `mp.Event` (`sem_post`/`sem_wait` syscalls), and ran `prepare_decode()` on all 4 ranks.
- **Change**: Added `_pack_decode_to_shm` / `run_decode_raw` to pack the 5 decode index arrays into contiguous `int64` + `int32` views in `shm.buf` without `pickle`, and replaced `mp.Event` with a hybrid spin-poll `uint64` sequence counter at `shm.buf[0:8]`.

### 4. Zero-Copy `Q`/`K` Head Views in Attention ([ssd/models/qwen3.py](ssd/models/qwen3.py))
- **Bottleneck**: For `B ≥ 2`, `q` and `k` split from `qkv` are non-contiguous (`stride(0) = 2560`), so `q.reshape(-1, self.head_dim)` and `k.reshape(-1, self.head_dim)` triggered 128 `elementwise_kernel` D2D copies per step (`~0.40 ms/step` at `B=16`).
- **Change**: Replaced `.reshape(-1, self.head_dim)` with zero-copy `.view(q.size(0), -1, self.head_dim)` before `q_norm`/`k_norm`.

### 5. GPU-Resident Sync-SD Rollout & Greedy Fast-Paths ([ssd/engine/model_runner.py](ssd/engine/model_runner.py), [ssd/engine/speculator_sync.py](ssd/engine/speculator_sync.py), [ssd/layers/sampler.py](ssd/layers/sampler.py), [ssd/utils/verify.py](ssd/utils/verify.py), [ssd/engine/helpers/cudagraph_helpers.py](ssd/engine/helpers/cudagraph_helpers.py))
- **GPU-resident draft rollout (`run_sync_spec_rollout`)**: Replaced the `K+1 = 6` separate `draft_model_runner.call("run", ...)` + `.tolist()` CPU syncs in `SpeculatorSync.speculate()` with a single GPU-resident loop using `advance_decode_state_kernel` (`1` kernel instead of `8` PyTorch index/update ops per draft step) and skipping `logits_q` stacking when greedy.
- **Greedy `Sampler` & `verify()` fast-paths**: Added `greedy=True` to `Sampler.forward` (`logits.argmax(dim=-1)`, skipping float32 softmax + exponential race) and `verify()` (`temperatures=None`, eliminating two `.any().item()` GPU syncs).
- **CUDA graph `v.zero_()` removal**: Skipped zeroing `graph_vars` before `graph.replay()` in `run_decode_cudagraph` and `run_verify_cudagraph` when `wrapper_bs == orig_bs`.

## Remaining Gap Analysis (`B=4, 8, 16 AR` and `B=16 SD`)
At `B=4, 8, 16 AR`, `ssd` trails SGLang by `~1.1–1.4 ms/step` (`~15.6–63.0 tok/s`). Profiling `B=16 AR` confirmed that `95%` of step time is GPU execution (`cuBLAS` GEMMs + FlashAttention + `torch.compile` norms/RoPE + `1.41 ms` P2P all-reduce), with the remaining `~1.0 ms/step` coming from `ssd`'s synchronous per-step CPU loop (`sampler().tolist()` -> `Scheduler` -> `_pack_decode_to_shm`) vs. SGLang's CPU-GPU overlap scheduler (`--enable-overlap`).
