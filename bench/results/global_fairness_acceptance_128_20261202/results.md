# 128-prompt global fairness and fan-out acceptance study

Each cell uses 128 held-out prompts and 256 output tokens per prompt. Hit rate is cached proposal lookups divided by eligible lookups. Accepted draft tokens exclude the target recovery token.

| Batch | K | Arm | Fan-out vector | Throughput (tok/s) | Cache hit rate | Batch stall rate | Mean accepted draft tokens / verifier round | Per-step accepted fraction (1-based) |
| ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1 | uniform | 320,320 | 85.74 | 0.9899 | 0.0101 | 0.763 | 1: 0.763 |
| 1 | 1 | geometric | 424,216 | 85.45 | 0.9900 | 0.0100 | 0.766 | 1: 0.766 |
| 1 | 1 | specsched_flash | 432,432 | 82.83 | 0.9912 | 0.0088 | 0.763 | 1: 0.763 |
| 1 | 1 | global_auction_flash | 432,432 | 82.70 | 0.9912 | 0.0088 | 0.763 | 1: 0.763 |
| 1 | 2 | uniform | 86,85,85 | 105.42 | 0.9792 | 0.0208 | 1.337 | 1: 0.751, 2: 0.586 |
| 1 | 2 | geometric | 148,72,36 | 105.33 | 0.9793 | 0.0207 | 1.333 | 1: 0.746, 2: 0.587 |
| 1 | 2 | specsched_flash | 134,133,133 | 101.72 | 0.9856 | 0.0144 | 1.334 | 1: 0.750, 2: 0.584 |
| 1 | 2 | global_auction_flash | 128,128,128 | 101.66 | 0.9854 | 0.0146 | 1.334 | 1: 0.749, 2: 0.585 |
| 1 | 3 | uniform | 8,8,8,8 | 120.52 | 0.8964 | 0.1036 | 1.787 | 1: 0.743, 2: 0.578, 3: 0.466 |
| 1 | 3 | geometric | 18,8,4,2 | 120.06 | 0.8751 | 0.1249 | 1.783 | 1: 0.746, 2: 0.575, 3: 0.462 |
| 1 | 3 | specsched_flash | 60,60,60,60 | 118.53 | 0.9786 | 0.0214 | 1.788 | 1: 0.744, 2: 0.579, 3: 0.466 |
| 1 | 3 | global_auction_flash | 50,49,49,49 | 118.53 | 0.9767 | 0.0233 | 1.788 | 1: 0.744, 2: 0.578, 3: 0.465 |
| 1 | 4 | uniform | 2,1,1,1,1 | 128.42 | 0.6217 | 0.3783 | 2.107 | 1: 0.736, 2: 0.559, 3: 0.444, 4: 0.367 |
| 1 | 4 | geometric | 2,1,1,1,1 | 118.66 | 0.6217 | 0.3783 | 2.107 | 1: 0.736, 2: 0.559, 3: 0.444, 4: 0.367 |
| 1 | 4 | specsched_flash | 15,15,14,14,14 | 130.21 | 0.9506 | 0.0494 | 2.120 | 1: 0.736, 2: 0.565, 3: 0.450, 4: 0.370 |
| 1 | 4 | global_auction_flash | 12,12,12,12,12 | 129.98 | 0.9439 | 0.0561 | 2.123 | 1: 0.735, 2: 0.566, 3: 0.451, 4: 0.371 |
| 2 | 3 | uniform | 4,4,4,4 | 194.51 | 0.8409 | 0.2555 | 1.545 | 1: 0.634, 2: 0.501, 3: 0.410 |
| 2 | 3 | geometric | 9,4,2,1 | 212.07 | 0.8201 | 0.2916 | 1.506 | 1: 0.623, 2: 0.487, 3: 0.396 |
| 2 | 3 | specsched_flash | 30,30,29,29 | 207.33 | 0.9698 | 0.0441 | 1.743 | 1: 0.724, 2: 0.562, 3: 0.458 |
| 2 | 3 | global_auction_flash | 30,30,30,30 | 207.61 | 0.9707 | 0.0427 | 1.744 | 1: 0.724, 2: 0.562, 3: 0.458 |
| 4 | 3 | uniform | 3,3,3,3 | 344.34 | 0.8125 | 0.4732 | 1.504 | 1: 0.614, 2: 0.488, 3: 0.401 |
| 4 | 3 | geometric | 6,3,2,1 | 379.78 | 0.8069 | 0.4886 | 1.489 | 1: 0.612, 2: 0.482, 3: 0.394 |
| 4 | 3 | specsched_flash | 16,16,16,16 | 373.38 | 0.9589 | 0.1083 | 1.730 | 1: 0.717, 2: 0.558, 3: 0.456 |
| 4 | 3 | global_auction_flash | 15,15,15,15 | 374.57 | 0.9597 | 0.1055 | 1.732 | 1: 0.718, 2: 0.558, 3: 0.456 |
| 8 | 3 | uniform | 2,2,2,2 | 585.30 | 0.7601 | 0.7682 | 1.422 | 1: 0.582, 2: 0.462, 3: 0.378 |
| 8 | 3 | geometric | 4,2,1,1 | 663.33 | 0.7692 | 0.7551 | 1.421 | 1: 0.582, 2: 0.461, 3: 0.377 |
| 8 | 3 | specsched_flash | 8,8,8,8 | 640.14 | 0.9329 | 0.3018 | 1.692 | 1: 0.700, 2: 0.548, 3: 0.444 |
| 8 | 3 | global_auction_flash | 8,8,8,8 | 652.76 | 0.9456 | 0.2491 | 1.715 | 1: 0.710, 2: 0.556, 3: 0.450 |
| 16 | 2 | uniform | 5,5,5 | 1018.50 | 0.8804 | 0.7460 | 1.199 | 1: 0.668, 2: 0.531 |
| 16 | 2 | geometric | 9,4,2 | 1192.84 | 0.8714 | 0.7703 | 1.187 | 1: 0.661, 2: 0.526 |
| 16 | 2 | specsched_flash | 7,7,6 | 1021.53 | 0.9266 | 0.5706 | 1.249 | 1: 0.697, 2: 0.552 |
| 16 | 2 | global_auction_flash | 7,7,7 | 1042.42 | 0.9446 | 0.4621 | 1.267 | 1: 0.709, 2: 0.558 |

## Conditional acceptance by draft position

The rate at position j is conditional on the verifier having accepted every prior draft token; the trials column counts rounds that reached that position.

| Batch | K | Arm | Position | Accepted / reached | Conditional rate |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 1 | uniform | 1 | 14203 / 18615 | 0.7630 |
| 1 | 1 | geometric | 1 | 14236 / 18582 | 0.7661 |
| 1 | 1 | specsched_flash | 1 | 14201 / 18617 | 0.7628 |
| 1 | 1 | global_auction_flash | 1 | 14201 / 18617 | 0.7628 |
| 1 | 2 | uniform | 1 | 10562 / 14065 | 0.7509 |
| 1 | 2 | uniform | 2 | 8238 / 10562 | 0.7800 |
| 1 | 2 | geometric | 1 | 10514 / 14093 | 0.7460 |
| 1 | 2 | geometric | 2 | 8268 / 10514 | 0.7864 |
| 1 | 2 | specsched_flash | 1 | 10563 / 14083 | 0.7501 |
| 1 | 2 | specsched_flash | 2 | 8223 / 10563 | 0.7785 |
| 1 | 2 | global_auction_flash | 1 | 10551 / 14082 | 0.7493 |
| 1 | 2 | global_auction_flash | 2 | 8236 / 10551 | 0.7806 |
| 1 | 3 | uniform | 1 | 8779 / 11815 | 0.7430 |
| 1 | 3 | uniform | 2 | 6826 / 8779 | 0.7775 |
| 1 | 3 | uniform | 3 | 5508 / 6826 | 0.8069 |
| 1 | 3 | geometric | 1 | 8815 / 11821 | 0.7457 |
| 1 | 3 | geometric | 2 | 6796 / 8815 | 0.7710 |
| 1 | 3 | geometric | 3 | 5465 / 6796 | 0.8041 |
| 1 | 3 | specsched_flash | 1 | 8789 / 11809 | 0.7443 |
| 1 | 3 | specsched_flash | 2 | 6832 / 8789 | 0.7773 |
| 1 | 3 | specsched_flash | 3 | 5498 / 6832 | 0.8047 |
| 1 | 3 | global_auction_flash | 1 | 8789 / 11810 | 0.7442 |
| 1 | 3 | global_auction_flash | 2 | 6832 / 8789 | 0.7773 |
| 1 | 3 | global_auction_flash | 3 | 5497 / 6832 | 0.8046 |
| 1 | 4 | uniform | 1 | 7802 / 10604 | 0.7358 |
| 1 | 4 | uniform | 2 | 5931 / 7802 | 0.7602 |
| 1 | 4 | uniform | 3 | 4713 / 5931 | 0.7946 |
| 1 | 4 | uniform | 4 | 3894 / 4713 | 0.8262 |
| 1 | 4 | geometric | 1 | 7802 / 10604 | 0.7358 |
| 1 | 4 | geometric | 2 | 5931 / 7802 | 0.7602 |
| 1 | 4 | geometric | 3 | 4713 / 5931 | 0.7946 |
| 1 | 4 | geometric | 4 | 3894 / 4713 | 0.8262 |
| 1 | 4 | specsched_flash | 1 | 7771 / 10565 | 0.7355 |
| 1 | 4 | specsched_flash | 2 | 5964 / 7771 | 0.7675 |
| 1 | 4 | specsched_flash | 3 | 4757 / 5964 | 0.7976 |
| 1 | 4 | specsched_flash | 4 | 3907 / 4757 | 0.8213 |
| 1 | 4 | global_auction_flash | 1 | 7758 / 10553 | 0.7351 |
| 1 | 4 | global_auction_flash | 2 | 5973 / 7758 | 0.7699 |
| 1 | 4 | global_auction_flash | 3 | 4758 / 5973 | 0.7966 |
| 1 | 4 | global_auction_flash | 4 | 3918 / 4758 | 0.8235 |
| 2 | 3 | uniform | 1 | 8199 / 12930 | 0.6341 |
| 2 | 3 | uniform | 2 | 6478 / 8199 | 0.7901 |
| 2 | 3 | uniform | 3 | 5304 / 6478 | 0.8188 |
| 2 | 3 | geometric | 1 | 8177 / 13131 | 0.6227 |
| 2 | 3 | geometric | 2 | 6394 / 8177 | 0.7819 |
| 2 | 3 | geometric | 3 | 5206 / 6394 | 0.8142 |
| 2 | 3 | specsched_flash | 1 | 8686 / 12000 | 0.7238 |
| 2 | 3 | specsched_flash | 2 | 6743 / 8686 | 0.7763 |
| 2 | 3 | specsched_flash | 3 | 5492 / 6743 | 0.8145 |
| 2 | 3 | global_auction_flash | 1 | 8686 / 11999 | 0.7239 |
| 2 | 3 | global_auction_flash | 2 | 6745 / 8686 | 0.7765 |
| 2 | 3 | global_auction_flash | 3 | 5491 / 6745 | 0.8141 |
| 4 | 3 | uniform | 1 | 8072 / 13141 | 0.6143 |
| 4 | 3 | uniform | 2 | 6414 / 8072 | 0.7946 |
| 4 | 3 | uniform | 3 | 5274 / 6414 | 0.8223 |
| 4 | 3 | geometric | 1 | 8095 / 13217 | 0.6125 |
| 4 | 3 | geometric | 2 | 6369 / 8095 | 0.7868 |
| 4 | 3 | geometric | 3 | 5210 / 6369 | 0.8180 |
| 4 | 3 | specsched_flash | 1 | 8643 / 12055 | 0.7170 |
| 4 | 3 | specsched_flash | 2 | 6722 / 8643 | 0.7777 |
| 4 | 3 | specsched_flash | 3 | 5493 / 6722 | 0.8172 |
| 4 | 3 | global_auction_flash | 1 | 8648 / 12048 | 0.7178 |
| 4 | 3 | global_auction_flash | 2 | 6726 / 8648 | 0.7778 |
| 4 | 3 | global_auction_flash | 3 | 5488 / 6726 | 0.8159 |
| 8 | 3 | uniform | 1 | 7898 / 13580 | 0.5816 |
| 8 | 3 | uniform | 2 | 6272 / 7898 | 0.7941 |
| 8 | 3 | uniform | 3 | 5139 / 6272 | 0.8194 |
| 8 | 3 | geometric | 1 | 7920 / 13601 | 0.5823 |
| 8 | 3 | geometric | 2 | 6271 / 7920 | 0.7918 |
| 8 | 3 | geometric | 3 | 5133 / 6271 | 0.8185 |
| 8 | 3 | specsched_flash | 1 | 8556 / 12227 | 0.6998 |
| 8 | 3 | specsched_flash | 2 | 6700 / 8556 | 0.7831 |
| 8 | 3 | specsched_flash | 3 | 5431 / 6700 | 0.8106 |
| 8 | 3 | global_auction_flash | 1 | 8604 / 12122 | 0.7098 |
| 8 | 3 | global_auction_flash | 2 | 6737 / 8604 | 0.7830 |
| 8 | 3 | global_auction_flash | 3 | 5453 / 6737 | 0.8094 |
| 16 | 2 | uniform | 1 | 9986 / 14946 | 0.6681 |
| 16 | 2 | uniform | 2 | 7937 / 9986 | 0.7948 |
| 16 | 2 | geometric | 1 | 9939 / 15028 | 0.6614 |
| 16 | 2 | geometric | 2 | 7899 / 9939 | 0.7947 |
| 16 | 2 | specsched_flash | 1 | 10187 / 14619 | 0.6968 |
| 16 | 2 | specsched_flash | 2 | 8067 / 10187 | 0.7919 |
| 16 | 2 | global_auction_flash | 1 | 10275 / 14501 | 0.7086 |
| 16 | 2 | global_auction_flash | 2 | 8091 / 10275 | 0.7874 |

## Exact output comparison

Timed outputs are compared token-for-token against uniform fanout within each B/K cell.

| Batch | K | SpecSched exact | SpecSched mismatches (prompts / tokens) | Auction exact | Auction mismatches (prompts / tokens) |
| ---: | ---: | :---: | ---: | ---: | :---: |
| 1 | 1 | yes | 0 prompts / 0 tokens | yes | 0 prompts / 0 tokens |
| 1 | 2 | yes | 0 prompts / 0 tokens | yes | 0 prompts / 0 tokens |
| 1 | 3 | yes | 0 prompts / 0 tokens | yes | 0 prompts / 0 tokens |
| 1 | 4 | yes | 0 prompts / 0 tokens | yes | 0 prompts / 0 tokens |
| 2 | 3 | yes | 0 prompts / 0 tokens | yes | 0 prompts / 0 tokens |
| 4 | 3 | yes | 0 prompts / 0 tokens | yes | 0 prompts / 0 tokens |
| 8 | 3 | no | 20 prompts / 778 tokens | no | 20 prompts / 841 tokens |
| 16 | 2 | no | 15 prompts / 247 tokens | no | 19 prompts / 334 tokens |

## Geometric output comparison

Geometric timed outputs are compared token-for-token with uniform in the same B/K cell. For B=1/K=4, the comparison uses the separately rerun uniform output; other rows use their original uniform cell.

| Batch | K | Exact match | Mismatched prompts | Mismatched output tokens |
| ---: | ---: | :---: | ---: | ---: |
| 1 | 1 | no | 100 | 14925 |
| 1 | 2 | no | 95 | 14899 |
| 1 | 3 | no | 105 | 16019 |
| 1 | 4 | yes | 0 | 0 |
| 2 | 3 | no | 106 | 16229 |
| 4 | 3 | no | 101 | 16250 |
| 8 | 3 | no | 102 | 17052 |
| 16 | 2 | no | 96 | 14764 |

## B=1/K=4 uniform rerun

Uniform and geometric both use fan-out `[2, 1, 1, 1, 1]` in this cell, so matching allocation profiles are expected. The uniform rerun measured 128.42 output tokens/s with cache hit rate 0.6217. Its output is identical to the existing geometric result (0 mismatched prompts, 0 mismatched tokens). Compared with the prior uniform result, it differs on 105 prompts and 16019 output tokens. This is recorded as a separate repetition and does not replace the original same-run correctness comparison.

## Branch allocation charts

The companion notebook has one executable bar-chart cell per B/K cell. Its panels show mean branches assigned at each drafter depth k, the most common per-request allocation vectors across k, and total branches allocated across active requests per round. The profile panels show the top 20 pooled values plus Other; exact per-round vectors remain in the JSON results.
