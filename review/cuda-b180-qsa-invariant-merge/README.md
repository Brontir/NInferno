# Merge invariant qsa prefill in four independent warps

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width counts rows per request, heads is 16 or 24, arg is the union pool count or 0 for mixed synthetic counts, and kind marks a gate. For widths above 64 the measured launch is the final 64-row slice. Width > 8 defines the target.

All BF16 output bytes matched the existing merge. A separate double-precision normalized exponential reference checks every seventh column per head and row to 0.0040 times its magnitude plus 0.000002. Both sweeps vary gates, live split and pool counts and offsets. The second sweep changes widths and the active lengths of the tail requests. Widths at or below eight remain unchanged and are measured separately.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac4g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 152 | 15.8065 | 12.7980 | 1.352x | 138 | 0 | 1.025x |
| screen | RTX 4070 Ti | 152 | 6.9733 | 4.8468 | 1.418x | 152 | 0 | 1.094x |
| screen | RTX 5070 Ti | 152 | 14.1313 | 8.4013 | 1.667x | 152 | 0 | 1.236x |
| confirm | RTX 3060 | 200 | 26.8513 | 21.5005 | 1.451x | 183 | 0 | 1.019x |
| confirm | RTX 4060 Ti | 200 | 9.5360 | 6.5067 | 1.488x | 195 | 0 | 1.029x |
| confirm | RTX 4090 | 200 | 4.4373 | 3.2387 | 1.325x | 200 | 0 | 1.098x |
| confirm | RTX 5070 Ti | 200 | 12.5800 | 7.1507 | 1.706x | 200 | 0 | 1.267x |
| confirm | RTX 5060 Ti | 200 | 9.9960 | 5.3588 | 1.926x | 200 | 0 | 1.391x |
| confirm | RTX 5080 | 200 | 5.7862 | 3.3067 | 1.640x | 200 | 0 | 1.233x |
| confirm | RTX 5090 | 200 | 4.3308 | 3.1348 | 1.433x | 200 | 0 | 1.118x |

Of 1856 target cases, 1820 gained at least 5% and 0 measured slower. The worst paired ratio was 1.019x. The 696 control cases reached 1.000x overall with 276 slower, worst 0.978x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=348115, samples=9
- screen-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=348115, samples=9
- screen-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=348115, samples=9
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=723421, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=723421, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=723421, samples=9
- confirm-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=723421, samples=9
- confirm-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=723421, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=723421, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=723421, samples=9
