# Experiment queue

This file is the index of planned experiments. Keep each experiment's protocol
in its own `EXPERIMENT_*.md` file and link it here. The first experiment is the
SpecSched++ versus Theorem 12 comparison.

1. [SpecSched++ vs. Theorem 12 fan-out](EXPERIMENT_SPECSCHED_VS_THEOREM12.md)
   compares held-out throughput on Qwen3-32B using one shared, profiled
   branch-row budget per batch size. [Full experiment results](EXPERIMENT_SPECSCHED_VS_THEOREM12.md#full-experiment-results)
   record all five selected budgets and the correctness failure that stopped
   held-out evaluation.
2. [TP=4 Engine Comparison: Custom Engine vs. SGLang vs. vLLM](EXPERIMENT_ENGINE_COMPARISON_TP4.md)
   designs the TP=4 A100-40GB proof-of-concept comparison of `ssd`, SGLang,
   and vLLM in autoregressive (`ar`) and normal synchronous speculative decoding
   (`sd`) modes on Qwen3-32B and Llama-3.1-70B-Instruct at `B ∈ {1, 2}`.

