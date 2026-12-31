# Selection timings

These are the proof runs, with nine paired rounds and the #2422 score path on both sides. Speedup is the ratio of old to new time minus one, reported as a percentage. GM is the geometric mean of the case ratios minus one. The minima and counts refer to individual case medians. Cells cover 14 capacities from 517 to 16,384 pools on each GPU. See cells.csv for every workload, including the two earlier pilots.

Stock is A, control chooses between stock and the smaller register sizes alone (A/C), and strong also admits the intermediate hardware reduction (A/C/D). The latter isolates how much is left after adopting part of the patch. See README.md for arm definitions and the comparison procedure.

## Selector on generated paged-cache scores

| GPU | Cases | GM stock | Min stock | >=5% | Losses | GM control | Min control | >=5% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 350 | +30.89% | +7.08% | 350 | 0 | +20.06% | +7.08% | 350 | 0 |
| RTX 3090 | 70 | +30.49% | +10.93% | 70 | 0 | +17.01% | +10.93% | 70 | 0 |
| RTX 4070 Ti | 70 | +29.83% | +9.80% | 70 | 0 | +16.66% | +9.80% | 70 | 0 |
| RTX 4090 | 70 | +26.58% | +9.09% | 70 | 0 | +14.93% | +9.09% | 70 | 0 |
| RTX 5080 | 70 | +36.06% | +19.08% | 70 | 0 | +27.95% | +17.73% | 70 | 0 |
| RTX 5090 | 70 | +31.69% | +7.08% | 70 | 0 | +24.28% | +7.08% | 70 | 0 |

| GPU | Cases | GM strong | Min strong | >=5% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 350 | +8.71% | -1.51% | 266 | 5 |
| RTX 3090 | 70 | +5.49% | -0.19% | 44 | 2 |
| RTX 4070 Ti | 70 | +5.46% | -1.51% | 42 | 3 |
| RTX 4090 | 70 | +5.32% | +0.00% | 42 | 0 |
| RTX 5080 | 70 | +14.09% | +0.15% | 69 | 0 |
| RTX 5090 | 70 | +13.58% | +2.00% | 69 | 0 |

## Combined score and selector

| GPU | Cases | GM stock | Min stock | >=5% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 350 | +13.91% | +3.21% | 332 | 0 |
| RTX 3090 | 70 | +13.71% | +3.43% | 67 | 0 |
| RTX 4070 Ti | 70 | +12.63% | +3.28% | 64 | 0 |
| RTX 4090 | 70 | +12.75% | +3.21% | 65 | 0 |
| RTX 5080 | 70 | +15.47% | +3.79% | 69 | 0 |
| RTX 5090 | 70 | +15.02% | +3.62% | 67 | 0 |

The full public call includes the unchanged score kernel. There is no C or D combined timing. This is an operator benchmark on generated paged inputs.

## Selector on synthetic fixtures

| GPU | Cases | GM stock | Min stock | >=5% | Losses | GM control | Min control | >=5% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 1260 | +28.43% | +7.69% | 1260 | 0 | +19.04% | +2.11% | 1259 | 0 |
| RTX 3090 | 252 | +28.90% | +9.80% | 252 | 0 | +16.78% | +9.80% | 252 | 0 |
| RTX 4070 Ti | 252 | +28.83% | +9.91% | 252 | 0 | +16.64% | +9.68% | 252 | 0 |
| RTX 4090 | 252 | +24.45% | +7.69% | 252 | 0 | +14.47% | +6.25% | 252 | 0 |
| RTX 5080 | 252 | +31.88% | +12.87% | 252 | 0 | +25.32% | +12.87% | 252 | 0 |
| RTX 5090 | 252 | +28.20% | +8.22% | 252 | 0 | +22.36% | +2.11% | 251 | 0 |

| GPU | Cases | GM strong | Min strong | >=5% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 1260 | +9.40% | -3.29% | 1060 | 21 |
| RTX 3090 | 252 | +6.99% | -2.56% | 202 | 8 |
| RTX 4070 Ti | 252 | +6.92% | -2.71% | 194 | 8 |
| RTX 4090 | 252 | +6.18% | -3.29% | 173 | 5 |
| RTX 5080 | 252 | +14.14% | +0.00% | 248 | 0 |
| RTX 5090 | 252 | +13.06% | +0.00% | 243 | 0 |

Worst cases when the control may adopt the intermediate reduction were scored RTX 4070 Ti, 517 pools, width 1, batch 1, kind 12, -1.51% vs D and fixture RTX 4090, 1024 pools, width 128, batch 1, kind 4, -3.29% vs D. Neither a universal win over the ablation nor a 5% floor for the combined call is implied.

## Absolute times in microseconds

For 4,096 pools, width 8, batch 1, each card processes the same shape. A is the original implementation and B is the proposed change. Each time is a median. Percentage changes use medians of paired ratios.

| GPU | Select A | Select B | Change | Combined A | Combined B | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3090 | 5.855 | 3.642 | +61.06% | 9.376 | 7.168 | +30.67% |
| RTX 4070 Ti | 4.096 | 2.624 | +56.10% | 7.040 | 5.568 | +26.44% |
| RTX 4090 | 4.288 | 2.781 | +55.15% | 6.784 | 5.280 | +28.48% |
| RTX 5080 | 3.602 | 2.314 | +55.67% | 6.035 | 4.758 | +26.82% |
| RTX 5090 | 3.617 | 2.328 | +54.73% | 6.041 | 4.742 | +27.35% |

For 16,384 pools, width 1, batch 1, the public combined call includes the score launch for the same row.

| GPU | Select A | Select B | Change | Combined A | Combined B | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3090 | 7.552 | 6.459 | +16.92% | 12.764 | 11.678 | +9.33% |
| RTX 4070 Ti | 5.276 | 4.544 | +16.11% | 9.664 | 8.928 | +8.30% |
| RTX 4090 | 5.504 | 4.767 | +15.48% | 8.383 | 7.616 | +10.06% |
| RTX 5080 | 4.876 | 3.979 | +22.06% | 7.434 | 6.554 | +13.43% |
| RTX 5090 | 4.883 | 3.984 | +22.19% | 7.332 | 6.483 | +12.87% |

## Unchanged streaming fallback

At 16,553 and 32,768 pools both variants use the original streaming algorithm. These cases are kept outside the selector gain tables. Small positive and negative timing differences remain.

| Workload | Cases | GM stock | Min stock | >=5% | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| scored | 50 | -0.02% | -0.69% | 0 | 18 |
| chain | 50 | +0.01% | -0.34% | 0 | 15 |
| fixture | 180 | -0.03% | -1.05% | 0 | 72 |

## Exactness

The final five proof runs had 20,400 bitmap comparisons and no mismatches. The oracle ranks generated device scores with an independent CPU nth_element partition. The combined workload also compares score bytes. Inactive rows, ties, padding and pending pools are checked. No real prompt trace, model weights, end-to-end throughput, or SM75 timings are inferred from this run.
