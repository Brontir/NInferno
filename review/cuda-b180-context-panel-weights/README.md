# Issue full dflash context partials before split weights

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width counts tokens, heads 32 means D128, heads 64 means D64. Arg is split capacity. Kind bit zero selects the window, bit two selects mixed lengths with a partial write count, and bit three selects a 64-key block. Bit four marks short live controls in a 32-slot capture. Bit five marks target shapes. Each target has at least one full panel.

Compared every output byte and trailing guard to master. A host double-precision reference recomputes weights directly from the scores for every thirteenth column in each head, offset by the row index, and checks all masked cells. The tolerance is 0.8% relative plus 1e-6 absolute. The harness covers both ordinary and windowed calls, mixed live lengths, a 4096-row window and split capacities on both sides of 32. The production context launch translation unit compiled locally for SM89. The shortest live control set on each GPU, still within the panel dispatch, reached 0.994x to 1.006x geometric mean. The weakest single fallback on the 5090 at 16 tokens and 64 query heads used the original dispatch in both arms.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac31f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| confirm | RTX 3080 | 48 | 2.9520 | 2.3529 | 1.228x | 45 | 0 | 1.043x |
| confirm | RTX 4060 Ti | 20 | 2.1065 | 1.7523 | 1.240x | 20 | 0 | 1.086x |
| confirm | RTX 5080 | 48 | 2.0729 | 1.5231 | 1.315x | 48 | 0 | 1.108x |
| confirm | RTX 5090 | 76 | 2.1892 | 1.6120 | 1.336x | 76 | 0 | 1.067x |

Of 192 target cases, 189 gained at least 5% and 0 measured slower. The worst paired ratio was 1.043x. The 448 control cases reached 1.000x overall with 196 slower, worst 0.931x.

- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=589133, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=589133, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=589133, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=589133, samples=9
