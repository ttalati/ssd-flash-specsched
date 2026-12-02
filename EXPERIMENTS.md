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
5. **Batch-global auction scaling factor — partial held-out results recorded
   2026-12-01; experiment incomplete.** The three-category budget sweep is
   complete and records separate fitting budgets for no-Flash SpecSched,
   Flash SpecSched, and the global auction in [`budget_test.md`](budget_test.md).
   The fairness held-out run has 59/448 planned arm results, all at `B=16`,
   `K=2`, `mq_len=21` (seven complete block/repetition units and one partial
   unit). Interim unpaired means favor the floored auction: 1,178 tok/s and
   94.3% cache hits, versus 958–1,024 tok/s and 61.1–72.4% for the unfloored
   and boosted arms. Instrumented candidate runs show zero-branch request
   rounds in roughly 25–45% of rounds. Greedy correctness is not established:
   some gates failed, some were tie-adjudicated, and resumed runs skipped
   further gate replays. Treat these as exploratory, not confirmatory results.
   [Fairness protocol](EXPERIMENT_BATCH_GLOBAL_FAIRNESS.md) ·
   [Committed interim results](EXPERIMENT_BATCH_GLOBAL_FAIRNESS_RESULTS.md)
6. **Comparison against baselines — revised protocol completed 2026-12-01.**
   The experiment compared uniform and geometric fan-out,
   Flash-SSD SpecSched++, and Flash-SSD global auction. It uses 128 held-out
   prompts (32 per dataset), 256 generated tokens per prompt, one timed
   repetition per arm, and the largest `K` that fits all four primary arms at each
   batch size. Each arm uses its own maximum fitting budget at that common `K`.
   There are no separate correctness-gate runs or replays; exact token
   equivalence is checked from the timed outputs.
   All 20 arm runs completed across batch sizes 1, 2, 4, 8, and 16. Timed
   outputs matched the uniform outputs exactly at batches 1, 2, and 4. At
   batches 8 and 16, all three speculative arms had token mismatches; because
   this protocol skips gate replays, those mismatches remain unadjudicated and
   their timings are exploratory. An earlier partial batch-1 run used a
   superseded five-arm, 512-prompt, shared-budget plan and is excluded. A
   supplemental no-Flash SpecSched++ arm was then run once at every batch
   size on the same prompts and budgets. It matched uniform at batches 1, 2,
   and 4; it differed on 24 prompts at batch 8 and 17 prompts at batch 16,
   so those latter timings are not correctness-qualified.
   [Comparison protocol](EXPERIMENT_COMPARISON_AGAINST_BASELINES.md) ·
   [Results and branch-allocation data](EXPERIMENT_COMPARISON_AGAINST_BASELINES_RESULTS.md) ·
   [No-Flash supplemental results](EXPERIMENT_COMPARISON_NO_FLASH_RESULTS.md) ·
   [Budget sweep](budget_test.md)
7. **SGLang/vLLM engine matrix — partial results recorded 2026-12-02.** The
   TP=4 comparison used Qwen3-32B with 128 held-out prompts and 256 output
   tokens per prompt. All four arms (AR and draft speculative for SGLang and
   vLLM) completed at batch sizes 1, 2, 4, and 8. SGLang AR also completed at
   batch size 16 before the requested stop; the other batch-16 cells are
   incomplete or not run. Seventeen of 20 cells have valid result JSONs.
   [Protocol and results](EXPERIMENT_ENGINE_FULL_MATRIX.md)
