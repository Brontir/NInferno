# Keep short inverse attention folds in the rotating warp

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width is token count per request, heads is the query count and arg is split capacity. Kind bits 1, 2 and 3 denote masked, aligned and active. Head counts 8 and 16 use the K8V4 two-KV-head wave law. H24 uses four KV heads. R1 and R2 are two machine groups using the same seed.

Every output byte and guard matched the existing 256-thread kernel. A separate double-precision reference forms all weighted numerators and applies a 256-point Sylvester transform before dividing by the normalized denominator, with 1.3% relative plus 2e-6 absolute tolerance. The confirmation changes the score distribution, includes H8, ragged and fully masked rows, empty heads, NaN partials at zero weights, live and aligned partitions, and the five-slot boundary. Nonaligned shapes follow the K8V4 wave target. Only the shared merge is measured, not KV encoding or the attention producer. Both arms launch the same original kernel in the control cases. Single-case timing variation in these controls reached 0.873x on the 5090. The 4070 Ti had four slower active cases. At W11, batch 4, H8, three splits and kind 14 it measured 0.760x. Individual event intervals there varied between 5.38 and 13.04 us. The 4070 Ti control minimum was 0.904x. The active loss is included.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The SM89 object compiled locally from the updated CUDA test translation unit, including the production header. The full engine test was not linked or run.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac29f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| confirm-R1 | RTX 3070 | 592 | 6.5280 | 2.7150 | 2.391x | 592 | 0 | 1.351x |
| confirm-R1 | RTX 3090 | 520 | 5.7600 | 2.9440 | 2.005x | 520 | 0 | 1.300x |
| confirm-R1 | RTX 5080 | 520 | 4.2900 | 2.6490 | 1.674x | 491 | 3 | 0.978x |
| confirm-R1 | RTX 5090 | 336 | 3.4830 | 2.3730 | 1.517x | 332 | 0 | 1.015x |
| confirm-R2 | RTX 3080 | 500 | 5.7600 | 2.7320 | 2.146x | 500 | 0 | 1.281x |
| confirm-R2 | RTX 4060 Ti | 608 | 4.9920 | 2.2400 | 2.333x | 608 | 0 | 1.352x |
| confirm-R2 | RTX 4070 Ti | 546 | 4.4700 | 2.1720 | 2.069x | 537 | 4 | 0.760x |
| confirm-R2 | RTX 5070 Ti | 500 | 8.4650 | 4.5900 | 1.850x | 494 | 0 | 1.006x |
| confirm-R2 | RTX 5080 | 520 | 4.2430 | 2.5490 | 1.686x | 493 | 3 | 0.988x |

Of 4642 target cases, 4567 gained at least 5% and 10 measured slower. The worst paired ratio was 0.760x. The 5632 control cases reached 1.001x overall with 2023 slower, worst 0.873x.

- confirm-R1-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=991572, samples=7
- confirm-R1-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=991572, samples=7
- confirm-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=991572, samples=7
- confirm-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=991572, samples=7
- confirm-R2-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=991572, samples=7
- confirm-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=991572, samples=7
- confirm-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=991572, samples=7
- confirm-R2-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=991572, samples=7
- confirm-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=991572, samples=7
