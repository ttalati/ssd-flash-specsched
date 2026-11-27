# Draft-size ablation

tok/s (cache-hit rate); 131k-token instrument, greedy, F=3. Commit(s): 199026c.

## Qwen3-32B target, B=1, K=4

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | 111.7 (0.796) | 96.7 (0.851) |
| + kernels | 111.5 (0.796) | 109.3 (0.852) |
| *kernel effect (kernels vs vanilla)* | -0.2% | +13.1% |
| *draft step, vanilla (ms)* | 20.23 | 26.97 |
| *target verify, vanilla (ms)* | 21.38 | 21.36 |

## Qwen3-32B target, B=8, K=4

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | 705.4 (0.796) | 608.2 (0.853) |
| full stack | 775.7 (0.859) | 720.0 (0.903) |
| *full stack vs vanilla* | +10.0% | +18.4% |
| *draft step, vanilla (ms)* | 25.22 | 32.87 |
| *target verify, vanilla (ms)* | 22.56 | 22.52 |

