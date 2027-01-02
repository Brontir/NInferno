# Extra coverage · 2830

This is an additional rerun of the **original draft** with fresh seed 91837 and 15 pairs. It is not pooled into the primary table. Use the same candidate and case tags as the first confirmation in [#2830](https://github.com/Brontir/NInferno/pull/2830). Adjacent CSV files include controls as well as active cases.

| GPU | Stock µs | Draft µs | Paired × | Strict × | ≥1.05× | Cases | Slower | Worst × |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX_3060 | 8.838 | 6.929 | 1.276 | 1.267 | 196 | 200 | 2 | 0.99 |
| RTX_3080 | 4.849 | 4.001 | 1.212 | 1.198 | 187 | 200 | 7 | 0.846 |
| RTX_4090 | 3.028 | 2.682 | 1.128 | 1.111 | 194 | 200 | 0 | 1.0 |
| RTX_5080 | 3.23 | 2.779 | 1.163 | 1.137 | 167 | 200 | 9 | 0.921 |
| RTX_5090 | 2.364 | 2.096 | 1.129 | 1.106 | 121 | 200 | 26 | 0.934 |
| All | 3.974 | 3.368 | 1.18 | 1.162 | 865 | 1000 | 44 | 0.846 |

The previously slow case `2048_6_128_1_16` on RTX 3080 gave 2.048 → 2.422 µs, a strict ratio of 0.846×.

## Reproduction

Use the [original test kit](https://github.com/Brontir/NInferno/tree/436b291f6545b0e71dc27212e413163873ee08a1/review/cuda-b230-prefill-ggml32-pairs) with the seed and sample count above. The parent directory includes `verify_repeats.py` to recompute the displayed values from the exported rows. `primary.txt` is the set of original primary case tags. The first two columns are the geometric means of the per-cell median times. The next two use median paired ratios, with the faster of two stock timings used for the strict column and counts.
