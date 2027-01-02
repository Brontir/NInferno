# Spread short paged bf16 appends across more ctas

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width counts token columns. Arg gives the number of warps per CTA in the new launch. The target has arg 2. Kind 1 has a valid-count vector and empty or partially filled requests. The control schedule is unchanged.

Both arms matched a full host reconstruction of K and V for every request. It includes permuted tables, a page crossing, partial requests, empty requests, saturated FP16 conversions, guards and untouched bytes. The table covers the fresh run after narrowing the dispatch rule.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac12g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| confirm | RTX 3080 | 98 | 1.4284 | 1.3114 | 1.094x | 98 | 0 | 1.074x |
| confirm | RTX 4070 Ti | 86 | 1.0809 | 1.0027 | 1.081x | 86 | 0 | 1.062x |
| confirm | RTX 4090 | 218 | 1.2160 | 1.1352 | 1.059x | 131 | 0 | 1.019x |
| confirm | RTX 5070 Ti | 102 | 2.1708 | 1.9246 | 1.133x | 102 | 0 | 1.069x |
| confirm | RTX 5080 | 138 | 1.1080 | 0.9861 | 1.134x | 138 | 0 | 1.058x |
| confirm | RTX 3060 | 16 | 1.3440 | 1.2174 | 1.110x | 16 | 0 | 1.094x |
| confirm | RTX 4060 Ti | 26 | 1.1490 | 1.0666 | 1.073x | 25 | 0 | 1.050x |
| confirm | RTX 5060 Ti | 32 | 1.0621 | 0.9182 | 1.143x | 32 | 0 | 1.085x |
| confirm | RTX 5090 | 270 | 1.1519 | 1.0039 | 1.146x | 265 | 0 | 1.026x |

Of 986 target cases, 893 gained at least 5% and 0 measured slower. The worst paired ratio was 1.019x. The 4558 control cases reached 1.000x overall with 1746 slower, worst 0.985x.

- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=227116, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=227116, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=227116, samples=9
- confirm-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=227116, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=227116, samples=9
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=227116, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=227116, samples=9
- confirm-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=227116, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=227116, samples=9
