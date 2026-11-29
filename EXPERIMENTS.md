# Experiment queue

The first two stages establish the draft budgets and the inference engine
baseline. The remaining entries track comparisons that use or build on that
setup.

1. **Draft budget profiling — completed 2026-11-26; optimized-engine rerun
   completed 2026-11-27.** The sweeps selected branch-row budgets near the
   verifier overlap limit and recorded cases where no tested budget fit. The
   optimized verifier reduced available draft overlap, so fitting budgets
   fell sharply (for example, B=1/K=4 went from 15 rows to 6, and K=5–6 had
   no fit in any tested batch). This stage profiles budgets rather than
   end-to-end speedups; the result shows why faster verification can require
   a smaller speculative tree.
   [Budget sweep and results](budget_test.md)
2. **TP=4 inference engine optimization and comparison — results recorded
   2026-11-27.** Custom kernels and GPU-resident rollout improved the engine,
   but performance depended on mode and batch size: synchronous speculative
   decoding beat SGLang at B=2, 4, and 8, was near a tie at B=1, and trailed
   at B=16. Autoregressive `ssd` was slightly faster at B=1 but slower from
   B=2 onward; at larger batches the remaining gap was attributed mainly to
   synchronous CPU scheduling overhead.
   [Comparison protocol](EXPERIMENT_ENGINE_COMPARISON_TP4.md) ·
   [Optimization results](OPTIMIZATIONS_TP4_ENGINE.md)
3. **Rank-CDF blend sweep — stopped with results recorded 2026-11-29
   (21/25 blocks).** All blend settings passed greedy equivalence at B=2,
   but reduced throughput there by about 0.42–0.74%, so that cell showed no
   speedup. Every completed comparison at B=1, 4, 8, and 16 failed the
   greedy correctness gate, so their timing changes do not support a
   performance claim.
   [Blend sweep protocol](EXPERIMENT_RANKCDF_BLEND.md) ·
   [Results](RESULTS_RANKCDF_BLEND.md)
4. **SpecSched++ architecture improvements — pilot results recorded
   2026-11-29; follow-ups ongoing.** The token-only response matched outputs
   and raised pilot throughput by 0.28–1.58% across the five batches while
   reducing target wait, but each cell had only one prompt block.
   Stopping-depth boosts had small, mixed effects. Fused scoring and compact
   cache reuse showed no consistent throughput gain: the fused kernel was
   slower at B=2, 4, and 8, and compact metadata did not repay its rollout
   cost. Offline scorer differences were limited to a few near-tie token
   sets; online outputs matched production. Downstream hit-value weighting,
   additional timeline traces, and held-out comparisons remain pending.
   [Architecture protocol](EXPERIMENT_SPECSCHED_ARCHITECTURE.md) ·
   [Results](RESULTS_SPECSCHED_ARCHITECTURE.md)
5. **Batch-global auction scaling factor — planned; not yet run.** The
   protocol tests priority boosts against the shipped per-request floor at
   fixed batch budgets. There are no experiment results or speedup claims
   yet.
   [Auction protocol](EXPERIMENT_BATCH_GLOBAL_FAIRNESS.md)
6. **SpecSched++ vs. Theorem 12 fan-out — profiling completed; held-out
   comparison stopped at the correctness gate.** Refined profiling favored
   Theorem 12 by 2.62%, 3.05%, and 2.92% at B=2, 4, and 16, while SpecSched++
   was 5.57% faster at B=8; these were separate profiling runs, not held-out
   pairs. The first B=1 held-out pair showed Theorem 12 1.88% faster, but
   failed D10 tie adjudication, so no correctness-qualified throughput
   conclusion is available.
   [Protocol and results to date](EXPERIMENT_SPECSCHED_VS_THEOREM12.md)
