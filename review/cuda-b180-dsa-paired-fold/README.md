# Prefetch paired outputs in the 16-split dsa combine

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width counts queries. Heads is the head count and arg the split count. Kind 0 includes empty splits, kind 1 uses full rows. Each GPU takes the widths with ceil(2 SMs / width) at least sixteen.

All BF16 output bytes match the existing 256-thread multi-head kernel. A separate double-precision normalized exponential reference checks every element to 0.0040 times its magnitude plus 0.000002. Tests include all-empty heads, partially masked splits and a held-out sweep with every split live.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac1 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 4 | 2.9064 | 1.6631 | 1.773x | 4 | 0 | 1.653x |
| screen | RTX 3080 | 8 | 3.0880 | 1.7834 | 1.710x | 8 | 0 | 1.371x |
| screen | RTX 4060 Ti | 6 | 2.3240 | 1.3680 | 1.680x | 6 | 0 | 1.426x |
| screen | RTX 5080 | 8 | 2.2208 | 1.2414 | 1.747x | 8 | 0 | 1.571x |
| confirm | RTX 4090 | 27 | 2.5408 | 1.4464 | 1.716x | 27 | 0 | 1.389x |
| confirm | RTX 5070 Ti | 18 | 4.6386 | 2.3019 | 1.956x | 18 | 0 | 1.697x |
| confirm | RTX 3070 | 15 | 3.0336 | 1.7592 | 1.766x | 15 | 0 | 1.608x |
| confirm | RTX 3080 | 18 | 3.1581 | 1.7592 | 1.745x | 18 | 0 | 1.381x |
| confirm | RTX 3090 | 21 | 3.4176 | 1.9328 | 1.730x | 21 | 0 | 1.378x |

Of 125 target cases, 125 gained at least 5% and 0 measured slower. The worst paired ratio was 1.371x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=152180, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=152180, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=152180, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=152180, samples=7
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=542977, samples=9
- confirm-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=542977, samples=9
- confirm-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=542977, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=542977, samples=9
- confirm-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=542977, samples=9
