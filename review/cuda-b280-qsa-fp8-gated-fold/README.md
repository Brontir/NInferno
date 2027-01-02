# Merge and gate one fp8 qsa query tile in packets

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is prompt columns, batch is sequences, heads records active split count and arg is the context in keys. In kind the low bits mean full (0), truncated (1) or suppressed (2) sequences, and bit 2 restricts scratch to a single split. The fold uses generated FP32 partials with identical values per sequence, separate gates and validity limits. The CPU check uses natural exponentials and tolerance 0.00001 plus 0.9% of magnitude for the two BF16 boundaries. The GPU check is bitwise. No attention producer or projection is timed.

Compare the original tiled fold plus a single packed gate launch for the batch to one gated fold per sequence. Check all outputs bitwise and trailing guards. Sample full heads using a double-precision reference, including empty split rows, tight scratch, signed zero inputs and masked NaN gates. Both sweeps use the production FP8 route and partition rules. Widths above 128 serve as fallback controls. The engine fixture adds a short call and both sides of the one-tile boundary.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u31f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 3060 | 182 | 34.8844 | 31.8422 | 1.144x | 172 | 5 | 0.967x |
| screen-R1 | RTX 4060 Ti | 182 | 7.5404 | 5.9113 | 1.313x | 182 | 0 | 1.074x |
| screen-R1 | RTX 5080 | 182 | 5.9556 | 4.7542 | 1.310x | 182 | 0 | 1.126x |
| screen-R2 | RTX 3070 | 182 | 30.4269 | 27.9345 | 1.154x | 156 | 4 | 0.994x |
| screen-R2 | RTX 5090 | 182 | 6.5069 | 4.4749 | 1.446x | 182 | 0 | 1.199x |
| confirm-R1 | RTX 3060 | 348 | 48.4073 | 42.2538 | 1.155x | 337 | 4 | 0.996x |
| confirm-R1 | RTX 4060 Ti | 348 | 7.6102 | 5.9113 | 1.277x | 348 | 0 | 1.061x |
| confirm-R1 | RTX 5080 | 348 | 5.9636 | 4.7942 | 1.279x | 348 | 0 | 1.090x |
| confirm-R2 | RTX 3070 | 348 | 35.0015 | 33.5025 | 1.154x | 305 | 8 | 0.987x |
| confirm-R2 | RTX 5090 | 348 | 6.5440 | 4.6313 | 1.422x | 348 | 0 | 1.152x |

Of 2650 target cases, 2560 gained at least 5% and 21 measured slower. The worst paired ratio was 0.967x. The 900 control cases reached 1.000x overall with 405 slower, worst 0.985x.

- screen-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162902, samples=7
- screen-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162902, samples=7
- screen-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162902, samples=7
- screen-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162902, samples=7
- repeat-screen-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162902, samples=7, 182 target cases 1.309x worst 1.124x. Repeated GPU excluded from aggregate.
- screen-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162902, samples=7
- confirm-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162903, samples=9
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162903, samples=9
- confirm-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162903, samples=9
- confirm-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162903, samples=9
- repeat-confirm-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162903, samples=9, 348 target cases 1.279x worst 1.088x. Repeated GPU excluded from aggregate.
- confirm-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162903, samples=9
