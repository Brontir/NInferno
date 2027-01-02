# Resolve accepted cache batches with a single ballot and packet

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is layers, batch the scheduled rows, heads the KV count, arg the layout (0 BF16 D256, 1 BF16 D128, 2 FP8 D256, 3 INT8 D256, 4 INT8 D128, 5 K8V4 D256, 6 NVFP4 D256). kind 0 uses dependent moves, 1 masks alternating rows, 2 suppresses the entire batch and 3 uses alternate bindings. All seven layouts run on every GPU as raw byte moves.

Compare every cache byte, unused rows, scale words and guards against serial CPU moves in input order. Test overlapping chains through a page boundary, active and inactive bindings, alternate bindings, all-suppressed rows and the 32-entry limit. Include fallback controls at 33 and 34 rows and at 16 heads on BF16 D256. The single-row specialization changes another branch and neither proposal depends on the other.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u19g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3070 | 672 | 4.2718 | 3.4255 | 1.208x | 635 | 0 | 1.024x |
| screen | RTX 3080 | 672 | 4.3210 | 3.5261 | 1.197x | 601 | 0 | 1.014x |
| screen | RTX 4070 Ti | 672 | 3.2335 | 2.6909 | 1.188x | 560 | 0 | 1.003x |
| screen | RTX 5090 | 672 | 3.8017 | 3.1525 | 1.131x | 501 | 33 | 0.973x |
| confirm | RTX 3070 | 920 | 4.8846 | 3.8752 | 1.212x | 861 | 0 | 1.033x |
| confirm | RTX 3080 | 920 | 5.0393 | 3.9394 | 1.202x | 838 | 0 | 1.020x |
| confirm | RTX 4070 Ti | 920 | 3.8145 | 2.9166 | 1.193x | 776 | 0 | 1.019x |
| confirm | RTX 5090 | 920 | 4.1571 | 3.3712 | 1.138x | 691 | 46 | 0.973x |

Of 6368 target cases, 5463 gained at least 5% and 79 measured slower. The worst paired ratio was 0.973x. The 1584 control cases reached 1.000x overall with 568 slower, worst 0.952x.

- screen-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162896, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162896, samples=7
- screen-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=162896, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162896, samples=7
- confirm-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162897, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162897, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=162897, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162897, samples=9
