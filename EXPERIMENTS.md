# Experiment queue

The first two stages establish the draft budgets and the inference engine
baseline. The remaining entries track comparisons that use or build on that
setup.

1. **Draft budget profiling.** For each tested lookahead `K` and batch size,
   select a branch-row budget near the verifier overlap limit. The initial
   sweep records the selected budgets, cases where no tested budget fits,
   and the adjacent probes used to check the timing limit.
   [Initial sweep and results](budget_test.md)
2. **TP=4 inference engine optimization and baseline comparison.** Optimize
   `ssd` and compare decode-only throughput with SGLang and vLLM in
   autoregressive decoding (AR) and synchronous speculative decoding (SD).
   After the optimizations shortened verifier time, rerun the draft budget
   sweep on the optimized engine. The results table includes matched
   512-token measurements for optimized `ssd`, SGLang, and vLLM AR.
   Its vLLM SD entries use 64 tokens at B=1 and B=2, with no reported
   values at larger batch sizes.
   [Comparison protocol](https://github.com/ttalati/ssd-flash-specsched/blob/main/EXPERIMENT_ENGINE_COMPARISON_TP4.md) ·
   [Optimization results](https://github.com/ttalati/ssd-flash-specsched/blob/main/OPTIMIZATIONS_TP4_ENGINE.md) ·
   [Optimized-engine budget sweep](https://github.com/ttalati/ssd-flash-specsched/blob/main/budget_test.md#optimized-engine-re-run-main-commit-d48dacb-2026-11-27)
3. **Rank-CDF blend sweep (running).** Test whether blending live draft candidate
   probabilities with a fitted entropy-conditioned rank table improves
   throughput or cache hits. The B=2, K=3 evaluation is complete, and the
   expansion uses optimized-engine budgets.
   [Blend sweep protocol](EXPERIMENT_RANKCDF_BLEND.md)
4. **SpecSched++ architecture improvements.** Test a token-only greedy
   response, fused candidate scoring and compact cache reuse, higher-`k`
   branch weights, and draft stream scheduling. Start at matched branch
   budgets and measure which changes shorten rounds or advance more tokens.
   [Architecture experiment protocol](EXPERIMENT_SPECSCHED_ARCHITECTURE.md)
5. **Batch-global auction scaling factor.** Test whether unfloored weighting
   can outperform the shipped per-request floor at a fixed batch budget.
   Compare 5%, 10%, and 20% least-count boosts, share-aware weighting, and
   an unweighted auction with no floor.
   [Auction protocol](EXPERIMENT_BATCH_GLOBAL_FAIRNESS.md)
6. **SpecSched++ vs. Theorem 12 fan-out.** Compare dynamic and static
   fan-out on Qwen3-32B using the same branch-row budget within each cell.
   The protocol records earlier profiling and pilot results. The initial
   held-out evaluation stopped at the greedy correctness gate.
   [Protocol and results to date](EXPERIMENT_SPECSCHED_VS_THEOREM12.md)
