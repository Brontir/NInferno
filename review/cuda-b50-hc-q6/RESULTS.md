# Real-weight Q6_K Up

The timings compare the deployed #2449 kernel to the proposed change on five admitted GPU models, including a separate repeat on RTX 4070 Ti. Each run contributes one cell per width from one to eight and per cache mode. There are six runs of eight cells in each admitted row below. Ratios use the median of paired old time divided by new time. GM is the geometric mean of those ratios across cells, expressed as speedup.

| Workload | Cases | GM vs #2449 | Min | GM vs control | >=5% vs control | Losses vs control |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Up rotating | 48 | +30.09% | +15.90% | +10.93% | 44 | 2 |
| Mix rotating | 48 | +12.35% | +7.24% | +4.38% | 17 | 2 |
| Up repeated | 48 | +32.79% | +11.77% | +15.04% | 46 | 1 |
| Mix repeated | 48 | +13.27% | +5.20% | +5.81% | 34 | 1 |

All admitted cases gained over 5% against #2449. The control column allows an extra build with the register limit relaxed on its own and another with twice as many warps, whichever was faster than the parent for the given cell. Those alternatives also appeared in the pilot. The 5080 trial is shown separately at the bottom of each table. Its early launch remains unchanged in the final proposal.

## Rotating addresses

Up alone on the activations computed by the original Down.

| GPU and run | Cases | GM vs parent | Min | >=5% | Losses | GM vs control | Min | >=5% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 (confirm) | 8 | +48.09% | +34.19% | 8 | 0 | +20.11% | +16.77% | 8 | 0 |
| RTX 3080 (confirm) | 8 | +30.87% | +21.14% | 8 | 0 | +9.54% | -4.72% | 7 | 1 |
| RTX 3090 (real) | 8 | +31.60% | +19.58% | 8 | 0 | +10.74% | -5.06% | 7 | 1 |
| RTX 4070 Ti (real) | 8 | +22.03% | +16.50% | 8 | 0 | +9.53% | +4.86% | 7 | 0 |
| RTX 4070 Ti (confirm) | 8 | +21.56% | +15.90% | 8 | 0 | +9.36% | +4.88% | 7 | 0 |
| RTX 4090 (real) | 8 | +28.09% | +23.55% | 8 | 0 | +6.77% | +5.63% | 8 | 0 |
| All admitted | 48 | +30.09% | +15.90% | 48 | 0 | +10.93% | -5.06% | 44 | 2 |
| RTX 5080 (real) | 8 | -5.61% | -10.98% | 0 | 7 | -10.96% | -14.88% | 0 | 8 |

The captured pair of kernels, including Combine, Q8 Down and Q6 Up.

| GPU and run | Cases | GM vs parent | Min | >=5% | Losses | GM vs control | Min | >=5% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 (confirm) | 8 | +19.06% | +13.37% | 8 | 0 | +6.56% | +4.00% | 6 | 0 |
| RTX 3080 (confirm) | 8 | +12.50% | +8.75% | 8 | 0 | +3.55% | -1.50% | 1 | 1 |
| RTX 3090 (real) | 8 | +13.20% | +8.35% | 8 | 0 | +4.46% | -1.91% | 4 | 1 |
| RTX 4070 Ti (real) | 8 | +9.19% | +7.53% | 8 | 0 | +4.47% | +3.19% | 3 | 0 |
| RTX 4070 Ti (confirm) | 8 | +9.10% | +7.24% | 8 | 0 | +4.39% | +3.11% | 3 | 0 |
| RTX 4090 (real) | 8 | +11.34% | +10.00% | 8 | 0 | +2.87% | +2.44% | 0 | 0 |
| All admitted | 48 | +12.35% | +7.24% | 48 | 0 | +4.38% | -1.91% | 17 | 2 |
| RTX 5080 (real) | 8 | -2.57% | -8.81% | 0 | 5 | -3.79% | -8.81% | 0 | 7 |

## Absolute medians in microseconds on the rotating graph

T=4. Each percentage uses the paired measurements, which can differ slightly from a ratio of two marginal medians.

| GPU and run | Up before | Up after | Up gain | Mix before | Mix after | Mix gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 (confirm) | 12.160 | 8.784 | +38.62% | 27.360 | 23.568 | +16.14% |
| RTX 3080 (confirm) | 8.544 | 6.416 | +33.17% | 19.040 | 16.960 | +12.17% |
| RTX 3090 (real) | 10.368 | 7.888 | +31.38% | 21.408 | 19.024 | +12.54% |
| RTX 4070 Ti (real) | 9.168 | 7.664 | +19.62% | 18.656 | 17.344 | +7.56% |
| RTX 4070 Ti (confirm) | 9.136 | 7.632 | +19.21% | 18.496 | 17.248 | +7.24% |
| RTX 4090 (real) | 6.208 | 4.960 | +25.24% | 14.176 | 12.848 | +10.45% |

T=8.

| GPU and run | Up before | Up after | Up gain | Mix before | Mix after | Mix gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 (confirm) | 14.128 | 10.528 | +34.19% | 32.736 | 28.832 | +13.37% |
| RTX 3080 (confirm) | 10.160 | 8.384 | +21.14% | 21.872 | 20.112 | +8.75% |
| RTX 3090 (real) | 12.864 | 10.768 | +19.58% | 24.896 | 22.960 | +8.35% |
| RTX 4070 Ti (real) | 9.408 | 8.064 | +16.50% | 20.176 | 18.720 | +7.69% |
| RTX 4070 Ti (confirm) | 9.344 | 8.048 | +15.90% | 20.000 | 18.560 | +7.78% |
| RTX 4090 (real) | 6.864 | 5.536 | +23.99% | 14.800 | 13.360 | +10.91% |

## Repeated address

Up alone.

| GPU and run | Cases | GM vs parent | Min | >=5% | Losses | GM vs control | Min | >=5% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 (confirm) | 8 | +55.07% | +30.25% | 8 | 0 | +18.93% | +10.00% | 8 | 0 |
| RTX 3080 (confirm) | 8 | +27.30% | +12.02% | 8 | 0 | +13.38% | -0.62% | 7 | 1 |
| RTX 3090 (real) | 8 | +26.32% | +11.77% | 8 | 0 | +13.37% | +2.08% | 7 | 0 |
| RTX 4070 Ti (real) | 8 | +33.34% | +21.02% | 8 | 0 | +16.93% | +13.39% | 8 | 0 |
| RTX 4070 Ti (confirm) | 8 | +33.29% | +21.13% | 8 | 0 | +17.24% | +13.60% | 8 | 0 |
| RTX 4090 (real) | 8 | +23.71% | +11.79% | 8 | 0 | +10.59% | +8.43% | 8 | 0 |
| All admitted | 48 | +32.79% | +11.77% | 48 | 0 | +15.04% | -0.62% | 46 | 1 |
| RTX 5080 (real) | 8 | +0.80% | -5.56% | 2 | 4 | -0.99% | -14.05% | 2 | 5 |

Both kernels together.

| GPU and run | Cases | GM vs parent | Min | >=5% | Losses | GM vs control | Min | >=5% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 (confirm) | 8 | +19.07% | +13.31% | 8 | 0 | +6.60% | +3.46% | 6 | 0 |
| RTX 3080 (confirm) | 8 | +14.01% | +7.32% | 8 | 0 | +5.23% | -0.27% | 6 | 1 |
| RTX 3090 (real) | 8 | +11.67% | +5.89% | 8 | 0 | +5.75% | +1.19% | 5 | 0 |
| RTX 4070 Ti (real) | 8 | +12.86% | +7.90% | 8 | 0 | +6.57% | +5.22% | 8 | 0 |
| RTX 4070 Ti (confirm) | 8 | +12.79% | +8.04% | 8 | 0 | +6.56% | +5.15% | 8 | 0 |
| RTX 4090 (real) | 8 | +9.48% | +5.20% | 8 | 0 | +4.14% | +3.45% | 1 | 0 |
| All admitted | 48 | +13.27% | +5.20% | 48 | 0 | +5.81% | -0.27% | 34 | 1 |
| RTX 5080 (real) | 8 | -2.97% | -7.91% | 1 | 6 | -3.60% | -7.91% | 0 | 6 |

## Every loss against an alternative on the admitted route

| GPU and run | Job | Cache | Tokens | Control | Control us | After us | Speed change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3090 (real) | mix | cold | 5 | E | 22.176 | 22.592 | -1.91% |
| RTX 3090 (real) | up | cold | 5 | E | 9.920 | 10.448 | -5.06% |
| RTX 3080 (confirm) | mix | cold | 5 | E | 19.904 | 20.208 | -1.50% |
| RTX 3080 (confirm) | mix | warm | 5 | E | 17.760 | 17.808 | -0.27% |
| RTX 3080 (confirm) | up | cold | 5 | E | 8.064 | 8.480 | -4.72% |
| RTX 3080 (confirm) | up | warm | 5 | E | 7.696 | 7.744 | -0.62% |

At T=5 on the two larger Ampere boards, the uncompressed eight-warp control wins in the rotating case. These losses are against the alternative kernel. The four-warp proposal beats the production launch there. The experiment keeps the same algorithm for all serial builds.

## Excluded route

The initial synthetic SM120a pilot used RDC. The follow-up compared real matrices under the deployment compiler mode without RDC. It lost 5.61% on rotating Up and 2.57% on the rotating pair. The compiler mode and input changed together, so this is not a causal attribution to either. Keep the parent on the PDL path. The code check found all 118 device sections unchanged there.

## Scope of verification

The six admitted runs and the excluded one passed the input-code, intermediate, output, guard and ticket checks. The code audit compares the same two public matrices repeated at separate addresses on each GPU. The operator layer uses generated residuals. No serving speedup, whole-model token rate, or time to first token is measured here. See README.md for raw records, selection rules, footprint and reproduction.
