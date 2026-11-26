# Experiment queue

This file is the index of planned experiments. Keep each experiment's protocol
in its own `EXPERIMENT_*.md` file and link it here. The first experiment is the
SpecSched++ versus Theorem 12 comparison.

1. [SpecSched++ vs. Theorem 12 fan-out](EXPERIMENT_SPECSCHED_VS_THEOREM12.md)
   compares held-out throughput on Qwen3-32B using one shared, profiled
   branch-row budget per batch size. [Full experiment results](EXPERIMENT_SPECSCHED_VS_THEOREM12.md#full-experiment-results)
   record all five selected budgets and the correctness failure that stopped
   held-out evaluation.
2. [TP=4 Engine Comparison: Custom SSD Engine vs. SGLang vs. vLLM](EXPERIMENT_ENGINE_COMPARISON_TP4.md)
   designs the TP=4 A100-40GB comparison of `ssd` (AR, Sync-SD, Vanilla SSD,
   and Full-Stack SpecSched++ + Flash-SSD) against SGLang and vLLM on
   Qwen3-32B (`B ∈ {1, 2, 4, 8, 16}`) and Llama-70B (`B = 1`).

