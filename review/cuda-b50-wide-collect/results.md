# WideMma final collector

Rows give the median of each cell's absolute times and paired gains. One cell is a GPU, weight, operation and width. A loss is any negative paired gain. See cells.csv for the individual times, raw launch sizes and wins per turn.

## Isolated collector after an actual projection

| Population | Cells | Stock us | Arm us | Gain | Worst | Best | >=5% | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 24 | 8.875 | 7.083 | +16.87% | +4.86% | +83.95% | 23 | 0 |
| RTX 4060 Ti | 26 | 6.630 | 5.077 | +19.31% | -0.08% | +60.66% | 22 | 1 |
| RTX 4090 | 32 | 6.976 | 5.760 | +11.40% | +1.91% | +29.84% | 25 | 0 |
| RTX 5080 | 27 | 8.192 | 6.219 | +31.73% | -0.87% | +66.23% | 16 | 1 |
| All planned calls | 109 | 7.364 | 6.144 | +17.81% | -0.87% | +83.95% | 86 | 2 |
| Of which split | 106 | 7.339 | 6.137 | +17.92% | -0.87% | +83.95% | 86 | 1 |
| Of which original width | 3 | 10.372 | 10.411 | +0.00% | -0.08% | +0.00% | 0 | 1 |
| Columns 32 | 26 | 4.138 | 3.648 | +16.27% | +4.44% | +22.21% | 25 | 0 |
| Columns 64 | 35 | 6.955 | 6.219 | +16.47% | +0.00% | +47.61% | 22 | 0 |
| Columns 96 | 48 | 8.265 | 6.229 | +25.69% | -0.87% | +83.95% | 39 | 2 |
| Alternative kept | 109 | 7.364 | 5.919 | +16.76% | -20.58% | +80.61% | 91 | 8 |
| Alternative thin | 109 | 7.364 | 5.853 | +18.70% | -42.39% | +116.55% | 83 | 17 |

Worst cell on RTX 5080, down17408, T per pass 65, group count 3, 8.192 to 8.264 us.

## Whole projection with rotating weight addresses

| Population | Cells | Stock us | Arm us | Gain | Worst | Best | >=5% | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 24 | 215.040 | 212.053 | +0.92% | +0.34% | +2.36% | 0 | 0 |
| RTX 4060 Ti | 26 | 484.949 | 482.048 | +0.41% | -0.18% | +1.92% | 0 | 2 |
| RTX 4090 | 32 | 53.184 | 51.584 | +1.38% | -0.22% | +4.70% | 0 | 3 |
| RTX 5080 | 27 | 125.440 | 123.396 | +0.82% | +0.16% | +2.41% | 0 | 0 |
| All planned calls | 109 | 125.696 | 124.676 | +0.92% | -0.22% | +4.70% | 0 | 5 |
| Of which split | 106 | 124.926 | 122.990 | +0.94% | -0.22% | +4.70% | 0 | 3 |
| Of which original width | 3 | 996.011 | 996.352 | -0.10% | -0.18% | +0.03% | 0 | 2 |
| Alternative kept | 109 | 125.696 | 125.924 | +0.88% | -3.54% | +5.02% | 1 | 10 |
| Alternative thin | 109 | 125.696 | 127.488 | +0.94% | -7.14% | +5.61% | 1 | 16 |

Worst cell on RTX 4090, down17408, T per pass 128, group count 2, 133.325 to 132.915 us.

## 4096-token graph, four 1024-token passes

| Population | Cells | Stock us | Arm us | Gain | Worst | Best | >=5% | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 2 | 1287.936 | 1283.072 | +0.41% | +0.37% | +0.44% | 0 | 0 |
| RTX 4060 Ti | 2 | 7016.192 | 7011.584 | +0.04% | -0.04% | +0.12% | 0 | 1 |
| RTX 5080 | 3 | 884.736 | 880.128 | +0.48% | +0.36% | +0.52% | 0 | 0 |
| All planned calls | 7 | 1533.440 | 1528.320 | +0.37% | -0.04% | +0.52% | 0 | 1 |
| Of which split | 6 | 1287.936 | 1283.072 | +0.41% | +0.12% | +0.52% | 0 | 0 |
| Of which original width | 1 | 2298.880 | 2304.000 | -0.04% | -0.04% | -0.04% | 0 | 1 |
| Alternative kept | 7 | 1533.440 | 1529.344 | +0.36% | +0.07% | +0.49% | 0 | 0 |
| Alternative thin | 7 | 1533.440 | 1525.248 | +0.44% | +0.15% | +0.94% | 0 | 0 |

Worst cell on RTX 4060 Ti, q5k_q4, T per pass 1024, group count 1, 2298.880 to 2304.000 us.

## 8192-token graph, eight 1024-token passes

| Population | Cells | Stock us | Arm us | Gain | Worst | Best | >=5% | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 2 | 2568.192 | 2558.464 | +0.41% | +0.34% | +0.49% | 0 | 0 |
| RTX 4060 Ti | 2 | 14077.952 | 14035.456 | +0.07% | -0.02% | +0.16% | 0 | 1 |
| RTX 5080 | 3 | 1782.784 | 1774.592 | +0.41% | +0.35% | +0.46% | 0 | 0 |
| All planned calls | 7 | 3065.856 | 3055.616 | +0.35% | -0.02% | +0.49% | 0 | 1 |
| Of which split | 6 | 2568.192 | 2558.464 | +0.38% | +0.16% | +0.49% | 0 | 0 |
| Of which original width | 1 | 4673.536 | 4626.432 | -0.02% | -0.02% | -0.02% | 0 | 1 |
| Alternative kept | 7 | 3065.856 | 3056.640 | +0.32% | +0.14% | +0.46% | 0 | 0 |
| Alternative thin | 7 | 3065.856 | 3048.448 | +0.46% | +0.16% | +0.95% | 0 | 0 |

Worst cell on RTX 4060 Ti, q5k_q4, T per pass 1024, group count 1, 4673.536 to 4626.432 us.

## Pilot on generated sums

| Population | Cells | Stock us | Arm us | Gain | Worst | Best | >=5% | Losses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| half | 83 | 8.172 | 7.030 | +9.43% | -18.93% | +49.95% | 48 | 13 |
| thin | 83 | 8.172 | 6.400 | +9.38% | -42.12% | +94.90% | 50 | 16 |
| coarse | 83 | 8.172 | 6.400 | +10.12% | -20.18% | +89.36% | 53 | 11 |
| group | 83 | 8.172 | 6.272 | +9.52% | -5.67% | +218.02% | 52 | 5 |

The pilot uses generated partial sums, so its gains are excluded from the final results. The separate 4096 and 8192 windows apply only to projections that launch the second kernel at T = 1024. The RTX 4090 did not select that launch for these nine weights at 1024.
