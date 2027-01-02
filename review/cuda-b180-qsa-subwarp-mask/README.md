# Fill small qsa prefix masks in eight-lane groups

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width is rows per request. Arg is the number of 32-bit words. Kind 1 has a valid-count vector and kind 0 uses all rows. Heads is unused. Primary cells require width >= 128 and arg <= 8.

A host implementation sets individual bits for every visible four-key pool and compares both GPU results to every expected word, including inactive rows. A second sweep starts at position 19, with an additional batch size, fresh widths, fully active and partially masked requests. Width 127 and nine-word masks exercise the fallback.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac3 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 39 | 1.3173 | 1.1467 | 1.359x | 37 | 0 | 1.044x |
| screen | RTX 3080 | 39 | 1.3325 | 1.2480 | 1.159x | 31 | 0 | 1.005x |
| screen | RTX 4060 Ti | 39 | 1.0880 | 0.9760 | 1.278x | 34 | 0 | 1.030x |
| screen | RTX 5080 | 39 | 0.8833 | 0.8500 | 1.099x | 18 | 5 | 0.991x |
| confirm | RTX 4090 | 48 | 1.1680 | 0.9758 | 1.178x | 47 | 0 | 1.023x |
| confirm | RTX 5070 Ti | 48 | 1.6446 | 1.5165 | 1.116x | 29 | 4 | 0.987x |
| confirm | RTX 3070 | 48 | 1.1387 | 1.0211 | 1.190x | 41 | 0 | 1.028x |
| confirm | RTX 3080 | 48 | 1.2445 | 1.1598 | 1.145x | 39 | 0 | 1.006x |
| confirm | RTX 3090 | 48 | 1.2960 | 1.2053 | 1.143x | 40 | 0 | 1.013x |

Of 396 target cases, 316 gained at least 5% and 9 measured slower. The worst paired ratio was 0.987x. The 40 control cases reached 1.000x overall with 15 slower, worst 0.996x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=152180, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=152180, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=152180, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=152180, samples=7
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=542977, samples=9
- confirm-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=542977, samples=9
- confirm-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=542977, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=542977, samples=9
- confirm-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=542977, samples=9
