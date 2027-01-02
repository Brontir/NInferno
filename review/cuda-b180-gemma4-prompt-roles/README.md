# Split complete gemma 4 prompt head groups by role

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width counts tokens, heads counts KV heads, arg is D256. Kind bits 0, 1, 2 and 3 mean paged, coded, active dispatch and a tight ring buffer with capacity equal to width. Four KV heads are control cases. R1 and R2 are separate measurement rounds with the same seed.

Checked all output bytes, row scales and guard regions against the mixed loop in both E4M3 and transformed INT8. A separate one-hot calculation checks query, key, value and scales for the first token. The confirmation includes random gains, distinct cache and angle positions, tightly wrapped and oversized images. The controls include write masks, paging, four KV heads and plain BF16. The same seed on a second set of machines checks timing stability.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac24g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| confirm-R1 | RTX 3080 | 68 | 27.2489 | 26.3680 | 1.038x | 28 | 13 | 0.979x |
| confirm-R1 | RTX 5080 | 64 | 10.0951 | 8.4942 | 1.198x | 64 | 0 | 1.108x |
| confirm-R1 | RTX 5090 | 40 | 8.8018 | 7.3182 | 1.192x | 40 | 0 | 1.101x |
| confirm-R2 | RTX 3080 | 68 | 27.3467 | 26.9013 | 1.038x | 29 | 13 | 0.978x |
| confirm-R2 | RTX 4060 Ti | 76 | 21.1363 | 19.3707 | 1.080x | 68 | 0 | 1.002x |
| confirm-R2 | RTX 4070 Ti | 68 | 15.2560 | 13.8809 | 1.089x | 64 | 0 | 1.001x |
| confirm-R2 | RTX 5070 Ti | 68 | 27.2649 | 23.2951 | 1.186x | 66 | 1 | 0.999x |

Of 452 target cases, 359 gained at least 5% and 27 measured slower. The worst paired ratio was 0.978x. The 1508 control cases reached 1.000x overall with 600 slower, worst 0.969x.

- confirm-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=123842, samples=9
- confirm-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=123842, samples=9
- confirm-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=123842, samples=9
- confirm-R2-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=123842, samples=9
- confirm-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=123842, samples=9
- confirm-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=123842, samples=9
- confirm-R2-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=123842, samples=9
