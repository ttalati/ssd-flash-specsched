# Batch-1 comparison results: 512 prompts

Updated: 2026-12-02 00:56:31 UTC  
Status: **All continuation arms complete**  
Setup: one repetition, batch size 1, K=4, 256 generated tokens per prompt. The first 128 prompts are preserved from the original runs; the remaining 384 are being collected in this continuation.

| Arm | Initial 128 throughput (tok/s) | Initial cache hit rate | Remaining 384 status | Remaining 384 throughput (tok/s) | Remaining cache hit rate | Remaining cache stall rate |
|---|---:|---:|---|---:|---:|---:|
| Uniform | 118.23 | 61.77% | Complete | 105.60 | 61.27% | 38.73% |
| Geometric | 118.16 | 61.77% | Complete | 101.32 | 61.27% | 38.73% |
| SpecSched, no Flash | 118.99 | 72.54% | Complete | 46.87 | 92.86% | 7.14% |
| SpecSched, Flash | 129.18 | 95.06% | Complete | 126.62 | 94.80% | 5.20% |
| Global auction, Flash | 129.00 | 94.39% | Complete | 126.36 | 94.19% | 5.81% |

Throughput is measured across the full system for each arm. Cache stall rate is the share of decode batch rounds where at least one request missed the cache; `—` means the run artifact does not contain that field.

## No-Flash independent repeat

Repeat complete: 116.57 tok/s end-to-end; 71.91% cache hit rate; 28.09% cache stall rate; 32253 target decode rounds. Output tokens match the original continuation: yes. The original no-Flash measurement ran after two arms in a persistent worker; the repeat used a fresh worker.
