# Share dsa index butterflies across four lane groups

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width counts columns in each sequence, batch counts sequences, heads records 128 channels and arg is the total number of keys across sequences. kind is a flat reversed binding (0) or shuffled page table (1), plus 2 for the fallback below the occupancy threshold. The timed launch is the standalone prefill key normalization and cache write.

Compare the entire BF16 key buffer, inactive positions and guard bytes. Independently compute the reference mean, variance, gain and bias for all live keys in FP64 and check the BF16 values within 0.00002 + 0.5% of magnitude. Confirmation varies the seed, row count and batch, including incomplete CTAs and counts just below, at and above the device-scaled bound. Results cover finite inputs. No claim is made for NaN payload propagation.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r19f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 40 | 6.4833 | 5.5433 | 1.190x | 40 | 0 | 1.143x |
| screen | RTX 4060 Ti | 38 | 7.4667 | 6.1013 | 1.218x | 38 | 0 | 1.154x |
| screen | RTX 5080 | 38 | 4.0500 | 3.5013 | 1.178x | 38 | 0 | 1.125x |
| screen | RTX 5090 | 26 | 3.1493 | 2.6947 | 1.110x | 24 | 1 | 0.998x |
| confirm | RTX 3080 | 44 | 7.8473 | 6.4640 | 1.197x | 44 | 0 | 1.143x |
| confirm | RTX 4060 Ti | 40 | 10.9013 | 8.8087 | 1.228x | 40 | 0 | 1.153x |
| confirm | RTX 5080 | 40 | 4.5720 | 3.8893 | 1.194x | 40 | 0 | 1.128x |
| confirm | RTX 5090 | 32 | 4.0473 | 3.7147 | 1.114x | 28 | 0 | 1.001x |

Of 298 target cases, 292 gained at least 5% and 1 measured slower. The worst paired ratio was 0.998x. The 74 control cases reached 0.999x overall with 36 slower, worst 0.967x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=574113, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=574113, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=574113, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=574113, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=984771, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=984771, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=984771, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=984771, samples=9
