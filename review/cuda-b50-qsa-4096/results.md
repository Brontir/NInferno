# Qwen4 35B INT8 gated sparse attention replay

A is the original two-warp launcher in #2449. B forces four warps with the original addressing.
C is #2456. For each window and arm the reported milliseconds cover all ten layers together.
The strict comparison uses the lower time of A and B in each trial before taking the window median.
Speed change is control time divided by C time minus one. The rows/s column counts sparse prompt
positions once across ten layers. These are isolated attention rates on generated masks and data.

## Correlated pools

| Device | Tokens | Chunk | Calls | A ms | B ms | C ms | vs A | vs B | vs strict | C rows/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5070 Ti | 8,192 | 2048 | 30 | 46.404 | 46.785 | 45.559 | +1.85% | +2.69% | +1.85% | 134,794 |
| RTX 5070 Ti | 8,192 | 4096 | 20 | 45.925 | 46.496 | 45.355 | +1.26% | +2.52% | +1.26% | 135,400 |
| RTX 5070 Ti | 16,384 | 2048 | 70 | 109.579 | 110.103 | 107.332 | +2.09% | +2.58% | +2.09% | 133,539 |
| RTX 5070 Ti | 16,384 | 4096 | 40 | 107.835 | 109.191 | 106.681 | +1.08% | +2.35% | +1.08% | 134,353 |
| RTX 5070 Ti | 37,000 | 2048 | 180 | 270.913 | 271.388 | 264.636 | +2.37% | +2.55% | +2.32% | 132,064 |
| RTX 5070 Ti | 37,000 | 4096 | 100 | 265.617 | 268.673 | 262.660 | +1.13% | +2.29% | +1.13% | 133,058 |
| RTX 5070 Ti | 37,888 | 2048 | 180 | 278.320 | 278.462 | 271.528 | +2.50% | +2.55% | +2.36% | 131,982 |
| RTX 5070 Ti | 37,888 | 4096 | 100 | 273.025 | 275.739 | 269.557 | +1.29% | +2.29% | +1.19% | 132,948 |
| RTX 5090 | 8,192 | 2048 | 30 | 25.097 | 25.458 | 24.737 | +1.45% | +2.91% | +1.45% | 248,249 |
| RTX 5090 | 8,192 | 4096 | 20 | 24.713 | 25.075 | 24.420 | +1.20% | +2.68% | +1.20% | 251,476 |
| RTX 5090 | 16,384 | 2048 | 70 | 59.112 | 59.844 | 58.319 | +1.36% | +2.62% | +1.36% | 245,768 |
| RTX 5090 | 16,384 | 4096 | 40 | 57.856 | 58.687 | 57.315 | +0.94% | +2.39% | +0.94% | 250,073 |
| RTX 5090 | 37,000 | 2048 | 180 | 145.225 | 147.063 | 143.105 | +1.48% | +2.77% | +1.43% | 244,220 |
| RTX 5090 | 37,000 | 4096 | 100 | 141.667 | 143.969 | 140.371 | +0.92% | +2.56% | +0.87% | 248,975 |
| RTX 5090 | 37,888 | 2048 | 180 | 149.027 | 150.861 | 146.771 | +1.54% | +2.79% | +1.48% | 244,169 |
| RTX 5090 | 37,888 | 4096 | 100 | 145.464 | 147.756 | 144.042 | +0.99% | +2.58% | +0.93% | 248,796 |

## What widening the chunk changes

The first three columns of changes compare 4096 to 2048 for each arm on identical rows.
The final column compares C at 4096 with a stricter control, taking the fastest of A and B
at either chunk within each trial. Positive is faster.

| Device | Tokens | A 4096 vs 2048 | B 4096 vs 2048 | C 4096 vs 2048 | C 4096 vs fastest control |
|---|---:|---:|---:|---:|---:|
| RTX 5070 Ti | 8,192 | +1.04% | +0.62% | +0.45% | +1.22% |
| RTX 5070 Ti | 16,384 | +1.62% | +0.84% | +0.61% | +1.06% |
| RTX 5070 Ti | 37,000 | +1.99% | +1.01% | +0.75% | +1.12% |
| RTX 5070 Ti | 37,888 | +1.94% | +0.99% | +0.73% | +1.18% |
| RTX 5090 | 8,192 | +1.55% | +1.53% | +1.30% | +1.19% |
| RTX 5090 | 16,384 | +2.17% | +1.97% | +1.75% | +0.94% |
| RTX 5090 | 37,000 | +2.51% | +2.15% | +1.95% | +0.87% |
| RTX 5090 | 37,888 | +2.45% | +2.10% | +1.89% | +0.93% |

## Complete 4096-row windows only

Eight correlated windows cover rows 4096 through 36,863. The stress cases use three
windows each, ending at 8192, 16,384 and 36,864. The last two columns report the
worst single-window speed change versus the strict reference and the number of losses.

| Device | Pools | Chunk | A ms | B ms | C ms | vs A | vs B | vs strict | Worst | Losses |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5070 Ti | correlated | 2048 | 254.461 | 254.665 | 248.404 | +2.44% | +2.52% | +2.38% | +2.03% | 0/8 |
| RTX 5070 Ti | correlated | 4096 | 249.151 | 251.951 | 246.430 | +1.10% | +2.24% | +1.10% | +0.84% | 0/8 |
| RTX 5070 Ti | random | 2048 | 93.810 | 92.259 | 89.927 | +4.32% | +2.59% | +2.59% | +2.57% | 0/3 |
| RTX 5070 Ti | random | 4096 | 91.865 | 91.422 | 89.332 | +2.84% | +2.34% | +2.34% | +2.32% | 0/3 |
| RTX 5070 Ti | earliest | 2048 | 94.354 | 93.595 | 90.636 | +4.10% | +3.27% | +3.17% | +2.95% | 0/3 |
| RTX 5070 Ti | earliest | 4096 | 92.742 | 92.519 | 90.092 | +2.94% | +2.69% | +2.44% | +1.94% | 0/3 |
| RTX 5090 | correlated | 2048 | 136.124 | 137.974 | 134.314 | +1.35% | +2.72% | +1.35% | +0.87% | 0/8 |
| RTX 5090 | correlated | 4096 | 132.563 | 134.877 | 131.584 | +0.74% | +2.50% | +0.74% | +0.45% | 0/8 |
| RTX 5090 | random | 2048 | 50.146 | 50.808 | 48.682 | +3.01% | +4.37% | +3.01% | +2.98% | 0/3 |
| RTX 5090 | random | 4096 | 48.897 | 50.328 | 48.237 | +1.37% | +4.33% | +1.37% | +1.10% | 0/3 |
| RTX 5090 | earliest | 2048 | 48.397 | 50.614 | 48.172 | +0.47% | +5.07% | +0.47% | -0.40% | 1/3 |
| RTX 5090 | earliest | 4096 | 48.026 | 50.251 | 48.176 | -0.31% | +4.31% | -0.31% | -0.86% | 2/3 |

The primary sums include one shared 2045-row window and, at 37K, one shared tail of 136 or 1024
rows. The two chunk arms independently time the same launch size on those windows. Small differences
there reflect measurement variability. See cells.csv for every trial range and all partial windows.
A prefix ends at exactly 37,000 or 37 × 1024. The two tails are alternatives and never added together.
