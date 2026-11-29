# Draft-size ablation

tok/s (cache-hit rate); 131k-token instrument, greedy. Budget = (K+1) x F branches. Commit(s): 199026c, 1cea2ab, 22d1ade, 2ce1afc.

## Qwen3-32B target, B=1, K=3, F=3 (budget 12)

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | 102.1 (0.810) | 107.8 (0.867) |
| + kernels | 102.0 (0.810) | 114.0 (0.868) |
| *kernel effect (kernels vs vanilla)* | -0.2% | +5.8% |
| *draft step, vanilla (ms)* | 16.10 | 20.76 |
| *draft step, kernels (ms)* | 9.27 | 11.06 |
| *target verify, vanilla (ms)* | 21.29 | 21.28 |

## Qwen3-32B target, B=1, K=4, F=3 (budget 15)

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | 111.7 (0.796) | 98.1 [96.7–99.4, n=2] (0.851) |
| + kernels | 111.5 (0.796) | 109.4 [109.3–109.5, n=2] (0.852) |
| *kernel effect (kernels vs vanilla)* | -0.2% | +11.6% |
| *draft step, vanilla (ms)* | 20.23 | 26.54 |
| *draft step, kernels (ms)* | 10.37 | 11.54 |
| *target verify, vanilla (ms)* | 21.38 | 21.42 |

## Qwen3-32B target, B=8, K=2, F=3 (budget 9)

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | — | 671.6 (0.882) |
| + kernels | — | 667.6 (0.883) |
| full stack | — | 665.7 (0.920) |
| *kernel effect (kernels vs vanilla)* | — | -0.6% |
| *full stack vs vanilla* | — | -0.9% |
| *draft step, vanilla (ms)* | — | 17.91 |
| *draft step, kernels (ms)* | — | 11.32 |
| *target verify, vanilla (ms)* | — | 21.95 |

## Qwen3-32B target, B=8, K=3, F=3 (budget 12)

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | 696.0 (0.811) | 682.1 (0.867) |
| + kernels | 702.4 (0.810) | 771.3 (0.866) |
| full stack | 709.1 (0.868) | 779.3 (0.910) |
| *kernel effect (kernels vs vanilla)* | +0.9% | +13.1% |
| *full stack vs vanilla* | +1.9% | +14.2% |
| *draft step, vanilla (ms)* | 19.89 | 25.01 |
| *draft step, kernels (ms)* | 10.28 | 11.56 |
| *target verify, vanilla (ms)* | 22.37 | 22.26 |

## Qwen3-32B target, B=8, K=4, F=3 (budget 15)

| system | 0.6B draft | 1.7B draft |
|---|---|---|
| vanilla SSD | 702.8 [700.2–705.4, n=2] (0.796) | 607.5 [606.8–608.2, n=2] (0.853) |
| + scheduler | 715.4 [713.9–716.9, n=2] (0.860) | 598.1 [586.8–609.5, n=2] (0.902) |
| + kernels | 754.2 [749.2–759.2, n=2] (0.794) | 718.3 [713.8–722.8, n=2] (0.852) |
| full stack | 776.0 [775.7–776.3, n=2] (0.859) | 724.5 [720.0–728.9, n=2] (0.903) |
| *kernel effect (kernels vs vanilla)* | +7.3% | +18.2% |
| *scheduler effect (scheduler vs vanilla)* | +1.8% | -1.5% |
| *full stack vs vanilla* | +10.4% | +19.3% |
| *draft step, vanilla (ms)* | 25.33 | 32.91 |
| *draft step, kernels (ms)* | 10.42 | 12.07 |
| *target verify, vanilla (ms)* | 22.63 | 22.48 |

