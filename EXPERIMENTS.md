# Experiment queue

This file is the index of planned experiments. Keep each experiment's protocol
in its own `EXPERIMENT_*.md` file and link it here. The first experiment is the
SpecSched++ versus Theorem 12 comparison.

1. [SpecSched++ vs. Theorem 12 fan-out](EXPERIMENT_SPECSCHED_VS_THEOREM12.md)
   compares held-out throughput on Qwen3-32B using one shared, profiled
   branch-row budget per batch size. [Full experiment results](EXPERIMENT_SPECSCHED_VS_THEOREM12.md#full-experiment-results)
   record all five selected budgets and the correctness failure that stopped
   held-out evaluation.
2. [Underallocated-request bonus for batch-global allocation](EXPERIMENT_BATCH_GLOBAL_FAIRNESS.md)
   tests whether a modest priority boost for requests receiving fewer surplus
   branches improves end-to-end performance at a fixed batch branch budget.

