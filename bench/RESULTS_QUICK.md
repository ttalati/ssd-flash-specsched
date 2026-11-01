# Quick-sweep results — 4× A100-SXM4-40GB (ee339), Qwen3-14B TP=2 + Qwen3-0.6B draft

32 prompts/dataset × 4 datasets × 256 decode tokens, K=6, F=3 (MQ_LEN=21),
f_max=8. Iteration-grade numbers (noisy); reportable numbers come from the full
`baseline`/`ablation` runbook. Date: 2026-11-01.

## Speedup chain (B=1, T=0, jit backup)

| config | tok/s | vs AR |
|---|---|---|
| AR (TP=2)            | 66.4  | 1.00× |
| sync-SD (k=6)        | 92.0  | 1.38× |
| vanilla SSD (async)  | 110.7 | 1.67× |
| + SpecSched++ intra  | 107.2 | 1.61× |

Paper (Qwen3-32B, 5×H100): SSD/AR ≈ 2.3×. Lower here as expected: a 14B
target leaves less verify latency to hide behind drafting.

## Head-to-heads: vanilla vs intra_seq

| regime | vanilla tok/s | intra tok/s | p_hit van | p_hit intra | draft ms van | draft ms intra |
|---|---|---|---|---|---|---|
| B=1  T=0   jit  | 110.7 | 107.2 | 0.78 | 0.84 | 29.3 | 30.5 |
| B=8  T=0   jit  | 446.7 | 445.1 | 0.78 | —    | 54.3 | 54.6 |
| B=8  T=0.7 jit  | 409.7 | 407.0 | —    | —    | 63.0 | 63.6 |
| B=8  T=0   fast | 557.9 | 541.4 | 0.80 | 0.85 | 36.3 | 39.1 |

E[tokens/round], fast backup: vanilla 0.80·3.64 + 0.20·1.00 = 3.11;
intra 0.85·3.63 + 0.15·1.00 = 3.24 (**+4%**).

## Findings

1. **The allocator math is validated**: +5–6 pts cache-hit rate in every
   head-to-head, worth +4% tokens/round under fast backup — the regime the
   Level-1/2 objective targets.
2. **Under jit backup hit-rate gains cannot convert**: misses still yield
   2.8–2.95 tokens vs ~3.7 on hits, so +6 pts p_hit moves tokens/round ≤1.5%.
   Head-to-heads vs vanilla must use `--backup fast` at B≥2 (consistent with
   the paper's Theorem 17).
3. **Current net is −3% because of implementation overhead, not math**:
   +2.8 ms/draft-step at B=8 from riding the legacy mask path (per-round
   counts D2H sync, NumPy mask packing, per-step replan). This is exactly the
   overhead Pillar 2 (Flash-SSD mask-free kernel, plan-once-per-round)
   removes; wiring it is the next milestone, after which this table gets
   re-measured (ablation rungs 2 and 2+3).
4. One real bug found & fixed by the B=8 sweep: dynamic counts needed padding
   to the CUDA-graph batch size (commit 87b8237).
