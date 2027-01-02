# Pack two inkling query heads per warp on saturated grids

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per batch row, batch the number of sequences, heads the query head count and arg the KV count. In kind bit 0 means paged, bit 2 full position scaling and bit 3 paired eligibility. The CPU reference uses a different accumulation and computes the factors in double. The stream graph is limited to the direct preparation kernel, without projections or attention.

Check the whole BF16 frame, both cache planes and their guards bitwise. Recompute sampled rows in FP64 for every head, including endpoints, interior positions, page boundaries and suppressed rows. Require absolute error below 0.00001 plus 0.5% of magnitude. Cover slots, backward page tables, partial stores, disabled rows, variable gains, clipping and position scaling. For timing, use unit gains, high clips and zero alpha to keep the in-place queries stable across launches. Odd heads and short grids serve as controls. Misaligned pointers take the old route by construction and were not timed.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u10f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 100 | 7.8232 | 6.4384 | 1.106x | 61 | 4 | 0.993x |
| screen | RTX 4060 Ti | 92 | 9.9760 | 7.5760 | 1.258x | 92 | 0 | 1.110x |
| screen | RTX 5080 | 92 | 4.5592 | 3.7424 | 1.184x | 92 | 0 | 1.080x |
| screen | RTX 5090 | 68 | 4.3376 | 4.0160 | 1.123x | 64 | 0 | 1.016x |
| confirm | RTX 3080 | 180 | 17.8624 | 17.4712 | 1.070x | 82 | 22 | 0.989x |
| confirm | RTX 4060 Ti | 196 | 12.1736 | 9.4584 | 1.267x | 196 | 0 | 1.110x |
| confirm | RTX 5080 | 168 | 6.3112 | 5.1992 | 1.189x | 168 | 0 | 1.061x |
| confirm | RTX 5090 | 120 | 5.5832 | 4.9592 | 1.142x | 119 | 0 | 1.048x |

Of 1016 target cases, 874 gained at least 5% and 26 measured slower. The worst paired ratio was 0.989x. The 436 control cases reached 1.000x overall with 197 slower, worst 0.964x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162882, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162882, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162882, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162882, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162883, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162883, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162883, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162883, samples=9
