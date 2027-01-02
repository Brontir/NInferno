# Extra coverage · 2833

This is an additional rerun of the **original draft** with fresh seed 91837 and 15 pairs. It is not pooled into the primary table. Use the same candidate and case tags as the first confirmation in [#2833](https://github.com/Brontir/NInferno/pull/2833). Adjacent CSV files include controls as well as active cases.

| GPU | Stock µs | Draft µs | Paired × | Strict × | ≥1.05× | Cases | Slower | Worst × |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX_3060 | 20.974 | 18.484 | 1.135 | 1.129 | 240 | 250 | 4 | 0.937 |
| RTX_3080 | 9.553 | 7.762 | 1.23 | 1.221 | 237 | 250 | 8 | 0.968 |
| RTX_4090 | 4.792 | 4.541 | 1.055 | 1.043 | 89 | 250 | 74 | 0.924 |
| RTX_5080 | 5.557 | 4.689 | 1.185 | 1.164 | 224 | 250 | 2 | 0.982 |
| RTX_5090 | 3.826 | 3.309 | 1.156 | 1.137 | 182 | 250 | 28 | 0.95 |
| All | 7.278 | 6.323 | 1.151 | 1.137 | 972 | 1250 | 116 | 0.924 |

The previously slow case `2048_5_512_1_16` on RTX 4090 gave 2.816 → 2.772 µs, a strict ratio of 1.016×.

## Reproduction

Use the [original test kit](https://github.com/Brontir/NInferno/tree/021807f6b7606b55253ba78a4ae397aadd672667/review/cuda-b230-prefill-nibble-gather) with the seed and sample count above. The parent directory includes `verify_repeats.py` to recompute the displayed values from the exported rows. `primary.txt` is the set of original primary case tags. The first two columns are the geometric means of the per-cell median times. The next two use median paired ratios, with the faster of two stock timings used for the strict column and counts.
