# Schedule inkling 2 gate and value loads ahead of the split join

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width is launched columns, batch is one, heads counts query heads, arg is the split count and kind the first launch column. All records contain 130 floats with the partial starting at offset two, including on odd records. Results measure the aligned paired join only. Non-paired dispatch is unchanged and outside the timing comparison.

Compare every BF16 output byte and the guard, including a nonzero first column. Independently recompute the sink, softmax-weighted combination and sigmoid in FP64 for every live component. Empty splits include negative-infinity maxima and zero denominator. Confirmation varies seed, column counts, query head counts and empty split placement. The sweep invokes each production template directly, including split-count stress cases beyond the particular board’s preferred counts. The integrated tests also check the public gated call against the separate operators.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r5f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3070 | 159 | 2.2859 | 2.1648 | 1.054x | 78 | 0 | 1.000x |
| screen | RTX 3080 | 162 | 2.4048 | 2.2869 | 1.059x | 96 | 0 | 1.007x |
| screen | RTX 4060 Ti | 158 | 1.7917 | 1.7067 | 1.054x | 75 | 0 | 1.006x |
| screen | RTX 5080 | 165 | 1.6528 | 1.5189 | 1.080x | 149 | 0 | 1.018x |
| screen | RTX 5090 | 178 | 1.7203 | 1.5829 | 1.087x | 160 | 0 | 1.032x |
| confirm | RTX 3080 | 226 | 2.3893 | 2.2691 | 1.058x | 137 | 1 | 0.999x |
| confirm | RTX 4060 Ti | 205 | 1.8603 | 1.7749 | 1.052x | 93 | 1 | 0.999x |
| confirm | RTX 4090 | 259 | 2.0480 | 1.9456 | 1.057x | 155 | 0 | 1.014x |
| confirm | RTX 5080 | 237 | 2.2000 | 2.0267 | 1.075x | 218 | 0 | 1.018x |
| confirm | RTX 5090 | 277 | 1.8965 | 1.7579 | 1.077x | 255 | 0 | 1.036x |

Of 2026 target cases, 1416 gained at least 5% and 2 measured slower. The worst paired ratio was 0.999x.

- screen-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=991772, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=991772, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=991772, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=991772, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=991772, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=417512, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=417512, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=417512, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=417512, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=417512, samples=9
