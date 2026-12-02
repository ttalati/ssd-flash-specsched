# Comparison continuation: remaining 384 prompts

Updated: 2026-12-02 04:31:16 UTC  
Progress: **16/16 cells complete**. Batch sizes 2, 4, 8, and 16; prompt indices 128–511; 256 output tokens; one repetition.

| Batch | Arm | K | Budget rows/request | Status | Throughput (tok/s) | Cache hit rate | Cache stall rate | Output vs uniform |
|---:|---|---:|---:|---|---:|---:|---:|---|
| 2 | Uniform | 3 | 16 | Complete | 191.97 | 84.38% | 25.39% | Baseline |
| 2 | Geometric | 3 | 16 | Complete | 90.46 | 96.18% | 7.09% | Yes |
| 2 | SpecSched, Flash | 3 | 118 | Complete | 204.12 | 97.02% | 4.42% | Yes |
| 2 | Global auction, Flash | 3 | 120 | Complete | 203.74 | 97.13% | 4.21% | Yes |
| 4 | Uniform | 3 | 12 | Complete | 332.57 | 81.04% | 47.55% | Baseline |
| 4 | Geometric | 3 | 12 | Complete | 172.18 | 94.60% | 18.83% | Yes |
| 4 | SpecSched, Flash | 3 | 64 | Complete | 363.91 | 95.60% | 11.75% | Yes |
| 4 | Global auction, Flash | 3 | 60 | Complete | 366.58 | 95.91% | 10.55% | Yes |
| 8 | Uniform | 3 | 8 | Complete | 316.08 | 86.59% | 66.64% | Baseline |
| 8 | Geometric | 3 | 8 | Complete | 579.21 | 76.06% | 77.09% | No (1496 tokens) |
| 8 | SpecSched, Flash | 3 | 32 | Complete | 631.80 | 93.13% | 32.07% | No (1438 tokens) |
| 8 | Global auction, Flash | 3 | 32 | Complete | 643.07 | 94.16% | 26.52% | No (1365 tokens) |
| 16 | Uniform | 2 | 15 | Complete | 1001.96 | 87.82% | 76.01% | Baseline |
| 16 | Geometric | 2 | 15 | Complete | 570.55 | 96.06% | 43.22% | No (3089 tokens) |
| 16 | SpecSched, Flash | 2 | 20 | Complete | 1001.03 | 92.71% | 56.18% | No (2259 tokens) |
| 16 | Global auction, Flash | 2 | 21 | Complete | 1027.39 | 94.26% | 46.51% | No (2262 tokens) |

Rates use the full system decoding window and the worker's pooled request metrics.
