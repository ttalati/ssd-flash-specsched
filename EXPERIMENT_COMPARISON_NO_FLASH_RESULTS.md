# No-Flash SpecSched++ comparison results

Completed 2026-12-01 as a supplemental arm to the baseline comparison. It used
the same 128 held-out prompts (32 per dataset), batch groups, 256 generated
tokens per prompt, model snapshots, and seed as the saved comparison. This was
one timed repetition per batch size. SpecSched++ ran `intra_seq` with
`flash_ssd=False`; `K` and the maximum fitting `MQ` came from the no-Flash
budget sweep. Each result's output tokens were compared with the existing
timed uniform run for that batch. No gate replay was run.

| Batch | `K` / `MQ` | No-Flash tok/s | Time (s) | Cache hits / lookups | Hit rate | Exact match to uniform |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 4 / 6 | 118.99 | 275.4 | 7,666 / 10,568 | 72.54% | Yes |
| 2 | 3 / 16 | 195.46 | 167.6 | 11,178 / 12,526 | 89.24% | Yes |
| 4 | 3 / 12 | 341.72 | 95.9 | 11,036 / 12,689 | 86.97% | Yes |
| 8 | 3 / 8 | 585.00 | 56.0 | 10,788 / 12,972 | 83.16% | No: 24 prompts, 820 tokens differ |
| 16 | 2 / 15 | 1,001.64 | 32.7 | 13,399 / 14,727 | 90.98% | No: 17 prompts, 258 tokens differ |

The B=8 and B=16 outputs fail exact greedy equivalence to the uniform timed
outputs. Their measured throughput is included for reference, but should not
be treated as a correctness-qualified speedup. These mismatches were not
adjudicated with separate replays.

## Branch allocation across active requests

The no-Flash `intra_seq` run retained the configured per-request budget, while
the number of active requests changed as prompts completed. The allocation
profile `[a,b,…]` records rows assigned to active requests for a scheduler
round; full profiles and per-round branch vectors are in each evaluation JSON
under `branch_accounting.branch_allocation_distribution`.

| Batch | Distinct observed profiles | Most common profiles (rounds) |
| ---: | ---: | --- |
| 1 | 1 | `[6]` (9,283) |
| 2 | 2 | `[16,16]` (4,706); `[16]` (1,573) |
| 4 | 4 | `[12,12,12,12]` (2,232); `[12]` (458); `[12,12]` (434) |
| 8 | 8 | `[8,8,8,8,8,8,8,8]` (1,099); `[8,8,8,8]` (191); `[8]` (191) |
| 16 | 16 | `[15 × 16]` (644); `[15 × 8]` (56); `[15 × 2]` (46) |

## Artifacts

Raw outputs, correctness summaries, manifests, frozen fan-out vectors, and
worker logs are in
[`bench/results/comparison_against_baselines-noflash-20261201/`](bench/results/comparison_against_baselines-noflash-20261201/).
The manifest's evaluation prompt hash matches the original comparison
manifest. Every run produced 32,768 output tokens.

This run predates per-round cache-stall tracking; its stall-rate percentage
cannot be reconstructed from the pooled cache-hit counts. Future comparison
runs now record stalled batch rounds and total batch rounds.
