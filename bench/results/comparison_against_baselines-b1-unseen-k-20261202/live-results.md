# Batch-1 comparison at untested K values

Updated: 2026-12-02 02:44:24 UTC  
Progress: **6/6 cells complete**  
128 held-out prompts, 256 generated tokens per prompt. K=4 already has the baseline result. This sweep covers fitting K=1, 2, and 3 cells only.

| Arm | K | Branch rows/request | Status | Throughput (tok/s) | Cache hit rate | Cache stall rate | Output vs uniform K=4 |
|---|---:|---:|---|---:|---:|---:|---|
| SpecSched, Flash | 1 | 864 | Complete | 81.45 | 99.15% | 0.85% | 17231 differing tokens |
| SpecSched, Flash | 2 | 400 | Complete | 100.50 | 98.56% | 1.44% | 15821 differing tokens |
| SpecSched, Flash | 3 | 240 | Complete | 118.49 | 97.83% | 2.17% | 16019 differing tokens |
| Global auction, Flash | 1 | 864 | Complete | 82.34 | 99.15% | 0.85% | 17231 differing tokens |
| Global auction, Flash | 2 | 384 | Complete | 101.24 | 98.57% | 1.43% | 15821 differing tokens |
| Global auction, Flash | 3 | 197 | Complete | 118.65 | 97.59% | 2.41% | 16019 differing tokens |
