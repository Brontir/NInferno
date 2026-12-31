### INT8 QSA row launcher, non-RDC confirmation

The initial replay used -rdc=true. These repeat the order-balanced
suite with -rdc=false, matching the QSA object library, CUDA 12.8
with -lineinfo. Same source, seed 30293 and nine mirrored trials.
A is the original launcher at b62d9c432, B the proposal. Each
launch includes the selected rows, scratch partials when needed,
merge and output gate. Synthetic paged KV data, no index creation.

Long grids span 8,192 to 262,144 keys at 16/2 and 24/2 heads.
Times in µs are geometric means of cell medians. Ratios use the
geometric mean of paired median speedups.

| RTX | A → B | All long | Uniform | Partly clustered | Correlated | Min | ≥5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3090 | 33.341 → 29.272 | 1.1392× | 1.0923× | 1.2189× | 1.1104× | 1.0068× | 177 / 216 |
| 4090 | 20.027 → 17.254 | 1.1608× | 1.0953× | 1.2775× | 1.1177× | 1.0078× | 167 / 216 |
| 5070 Ti | 23.874 → 20.435 | 1.1683× | 1.1054× | 1.2623× | 1.1429× | 1.0090× | 191 / 216 |
| 5080 | 22.367 → 19.041 | 1.1747× | 1.1008× | 1.2943× | 1.1377× | 1.0128× | 190 / 216 |
| 5090 | 16.249 → 13.634 | 1.1919× | 1.1265× | 1.3091× | 1.1482× | 1.0065× | 203 / 216 |

Over 1080 long cases, 1.1668×, 928 gained at least 5%,
0 lost. All 1320 affected cells, including single-word
and dense 33–64-word dispatches, averaged 1.1657×,
minimum 1.0065×, 0 losses. The 60 unchanged cells
measured 1.00043×, minimum 0.9989×.

Projected savings for ten Qwen4 35B trunk calls at 16/2
in µs, widths 3 / 4, using the median across the three mask
patterns. The 0.3% review level is 21 µs for a 7 ms round.

| RTX | B1 65,536 keys | B1 131,072 | B4 131,072 |
|---|---:|---:|---:|
| 3090 | 23.81 / 23.30 | 25.09 / 24.58 | 23.04 / 20.48 |
| 4090 | 14.59 / 16.38 | 16.38 / 19.20 | 15.36 / 30.72 |
| 5070 Ti | 19.46 / 19.46 | 19.97 / 20.48 | 34.13 / 34.13 |
| 5080 | 16.38 / 18.94 | 17.92 / 18.43 | 34.13 / 30.72 |
| 5090 | 14.35 / 15.87 | 15.87 / 17.42 | 13.87 / 13.65 |

All 3,010 byte comparisons of partials, maxima, sums and BF16 outputs
over 1,750 checks passed. The ten-call estimates exclude the rest of
the round. No end-to-end throughput measurement.
