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
   [Comparison protocol](EXPERIMENT_ENGINE_COMPARISON_TP4.md) ·
   [Optimization results](OPTIMIZATIONS_TP4_ENGINE.md) ·
   [Optimized-engine budget sweep](budget_test.md#optimized-engine-re-run-main-commit-d48dacb-2026-11-27)
3. **Rank-CDF blend sweep (results recorded).** Test whether blending live
   draft candidate probabilities with a fitted entropy-conditioned rank table
   improves throughput or cache hits. The run stopped after 21 of 25 planned
   blocks. All B=2 comparisons passed greedy equivalence. The other batch
   sizes failed the correctness gate.
   [Blend sweep protocol](EXPERIMENT_RANKCDF_BLEND.md) ·
   [Results](RESULTS_RANKCDF_BLEND.md)
4. **SpecSched++ architecture improvements (pilot results recorded).** The
   token-only response and stopping-depth boosts (`lambda` = 0.25, 0.50, 1.0)
   were screened across five batch sizes. The depth boosts produced small,
   mixed throughput changes. The fused-scoring and compact-cache pilot passed
   the greedy gate but showed no consistent throughput gain: fused scoring
   ranged from -0.90% to +0.11%, and compact reuse from -0.87% to -0.23%.
   Downstream hit-value weighting, timeline analysis, and held-out comparisons
   remain pending.
   [Architecture experiment protocol](EXPERIMENT_SPECSCHED_ARCHITECTURE.md) ·
   [Results](RESULTS_SPECSCHED_ARCHITECTURE.md)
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
