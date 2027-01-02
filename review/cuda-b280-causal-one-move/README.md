# Specialize a single scheduled causal cache move

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is layers, batch the scheduled rows, heads the KV count, arg the layout (0 BF16 D256, 1 BF16 D128, 2 FP8 D256, 3 INT8 D256, 4 INT8 D128, 5 K8V4 D256, 6 NVFP4 D256). kind 0 crosses a page and kind 2 suppresses the request. The batch harness retains independent experiments on larger batches to preserve the random stream. The branch and device function in the submitted patch are placed ahead of the generic loop to keep the separate batched experiment composable.

Compare every cache byte, inactive rows and trailing guards with a serial CPU move on reversed pages. Cover all seven fixed layouts, scale and payload planes, all-suppressed and page-crossing inputs. The wider confirmation includes 16 heads, beyond one stripe for BF16 D256. The test in the patch also captures a single request and replays it with changing metadata. CUDA events only measure the move. The kernel saves a fraction of a microsecond per launch. No acceptance or model-level speedup is implied.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u18 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash repeat.sh 89 > repeat.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 70 | 1.3021 | 1.2073 | 1.073x | 52 | 0 | 1.020x |
| screen | RTX 3080 | 70 | 1.4861 | 1.3927 | 1.059x | 35 | 0 | 1.025x |
| screen | RTX 4060 Ti | 70 | 1.1372 | 1.0802 | 1.052x | 33 | 0 | 1.001x |
| screen | RTX 5090 | 70 | 1.2921 | 1.2058 | 1.078x | 64 | 0 | 1.027x |
| repeat | RTX 3060 | 84 | 1.3069 | 1.2107 | 1.071x | 53 | 0 | 1.019x |
| repeat | RTX 3080 | 84 | 1.4417 | 1.3537 | 1.058x | 42 | 0 | 1.020x |
| repeat | RTX 4060 Ti | 84 | 1.1792 | 1.1093 | 1.049x | 36 | 0 | 1.001x |
| repeat | RTX 5090 | 84 | 1.1784 | 1.0904 | 1.080x | 75 | 0 | 1.012x |
| confirm | RTX 3060 | 126 | 1.2955 | 1.2095 | 1.071x | 86 | 0 | 1.026x |
| confirm | RTX 3080 | 126 | 1.4381 | 1.3467 | 1.058x | 63 | 0 | 1.020x |
| confirm | RTX 4060 Ti | 126 | 1.1559 | 1.0861 | 1.048x | 56 | 0 | 1.000x |
| confirm | RTX 5090 | 126 | 1.1770 | 1.0812 | 1.078x | 115 | 0 | 1.020x |

Of 1120 target cases, 710 gained at least 5% and 0 measured slower. The worst paired ratio was 1.000x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162887, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162887, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162887, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162887, samples=7
- repeat-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162890, samples=7
- repeat-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162890, samples=7
- repeat-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162890, samples=7
- repeat-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162890, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162891, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162891, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162891, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162891, samples=9
