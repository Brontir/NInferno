# Paired NT8 results

Each measurement cell is one GPU, bank, token width and assignment pattern. Ratios above one favor P. All means are geometric means of paired speedups. The count column uses the original kernel A for the 5% threshold. The last column compares P to the best measured control per cell, including the experimental register-tail alternatives. See README.md for test scope and limitations.

| GPU | Banks | Scatter | Skew 48 | Repeat | All vs A | ≥1.05× vs A | Worst vs A | All vs best A/C/E/G |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 2 | 1.2412 | 1.3258 | 1.4103 | 1.3240 | 66/66 | 1.1944 | 0.9651 |
| RTX 3090 | 2 | 1.2014 | 1.2651 | 1.3886 | 1.2827 | 66/66 | 1.1647 | 0.9617 |
| RTX 4070 Ti | 2 | 1.0328 | 1.1859 | 1.4199 | 1.2026 | 41/66 | 1.0067 | 0.9760 |
| RTX 4090 | 2 | 1.0354 | 1.1384 | 1.2977 | 1.1522 | 47/66 | 1.0125 | 0.9353 |
| RTX 5080 | 2 | 1.1492 | 1.2955 | 1.5789 | 1.3296 | 66/66 | 1.0929 | 1.0557 |
| RTX 5090 | 2 | 1.1854 | 1.2865 | 1.5377 | 1.3286 | 66/66 | 1.1188 | 1.0510 |
| All | 2 | 1.1380 | 1.2478 | 1.4358 | 1.2680 | 352/396 | 1.0067 | 0.9897 |

## Width and assignment patterns

| Pattern | Width | A/P | ≥1.05× vs A | C/P | E/P | G/P | Best/P | P fastest |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| scatter | T5–8 | 1.1110 | 32/48 | 1.0383 | 1.0540 | 1.0291 | 1.0184 | 29/48 |
| scatter | T12–32 | 1.1270 | 32/48 | 1.0397 | 1.0695 | 1.0543 | 1.0321 | 40/48 |
| scatter | T48–80 | 1.1904 | 34/36 | 1.0480 | 1.0885 | 1.0873 | 1.0440 | 35/36 |
| scatter | All | 1.1380 | 98/132 | 1.0415 | 1.0689 | 1.0539 | 1.0303 | 104/132 |
| skew48 | T5–8 | 1.1598 | 38/48 | 1.0486 | 1.0662 | 1.0578 | 1.0363 | 38/48 |
| skew48 | T12–32 | 1.2457 | 48/48 | 1.0602 | 1.0711 | 1.0572 | 1.0283 | 37/48 |
| skew48 | T48–80 | 1.3786 | 36/36 | 1.0873 | 0.9737 | 0.9513 | 0.9413 | 6/36 |
| skew48 | All | 1.2478 | 122/132 | 1.0632 | 1.0419 | 1.0274 | 1.0066 | 81/132 |
| repeat | T5–8 | 1.4375 | 48/48 | 1.0931 | 1.0148 | 1.0293 | 0.9827 | 16/48 |
| repeat | T12–32 | 1.4356 | 48/48 | 1.0744 | 0.9751 | 0.9465 | 0.9368 | 12/48 |
| repeat | T48–80 | 1.4338 | 36/36 | 1.0868 | 0.9061 | 0.8816 | 0.8720 | 4/36 |
| repeat | All | 1.4358 | 132/132 | 1.0845 | 0.9698 | 0.9571 | 0.9348 | 32/132 |

## Slowest cases

* Versus A, qwen4 on RTX 4070 Ti, scatter, T16. A took 153.088 µs, P took 151.808 µs. Paired speedup 1.0067×, p10–p90 1.0064–1.0112, 13/13 P wins.
* Versus best control, qwen36_mtp on RTX 4090, repeat, T8. E took 12.685 µs, P took 16.000 µs. Paired speedup 0.7937×, p10–p90 0.7914–0.7950, 0/13 P wins.

## Coverage

* qwen36_mtp has 198 cells, 13 paired samples per comparison and seed 61439. A/P is 1.2694×.
* qwen4 has 198 cells, 13 paired samples per comparison and seed 61429. A/P is 1.2667×.
