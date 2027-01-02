# Publish all-visible QSA prefill masks during pooling

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per request. heads gives the RoPE axis count, arg the first request rank and kind the valid-prefix flag plus twice the baseline warp flag. BF16 pooled values use tolerance 0.0001 plus 0.005 times the FP64 magnitude. A separate generated query consumes a 513-pool cache via a fixed, previously validated score/selection kernel pair. Compare to a sorted host top-512 by the actual FP32 scores, with FP64 checks on those scores. The measured candidate is only the new pool+mask kernel, compared with the current joint query+pool and mask kernels. The linear op, model-level dispatch, consumer, allocations and transfers are outside the timer. The target of 3x concerned long calls of at least 512 rows. The primary table and all-width aggregate include short calls as well.

Time preparation plus mask generation, giving no credit for the skipped query projection. Test widths 1–2048, offsets 3/65 and held-out 7/132, one and three position axes, reversed paged mappings and masked or inactive requests. Compare the entire bitmap with a host rank enumerator and pooled cache bytes with the original operation, including unwritten slots. Check representative pools against FP64, then consume the cache in a separate 513-pool score and select operation and compare scores and masks byte for byte. The added engine test exercises a 17-word output including high zero words, three retained-tail lengths and an inactive row. The model translation unit also passed an MSVC syntax check.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w7f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 82 | 5.0269 | 2.2410 | 2.651x | 82 | 0 | 1.383x |
| screen | RTX 3080 | 82 | 4.1038 | 2.4979 | 2.075x | 82 | 0 | 1.372x |
| screen | RTX 4060 Ti | 82 | 3.3731 | 1.7488 | 2.235x | 82 | 0 | 1.396x |
| screen | RTX 5080 | 82 | 2.7379 | 1.7993 | 1.857x | 82 | 0 | 1.384x |
| confirm | RTX 3060 | 108 | 5.8024 | 2.2652 | 2.883x | 108 | 0 | 1.363x |
| confirm | RTX 3080 | 108 | 4.3110 | 2.4497 | 2.203x | 108 | 0 | 1.385x |
| confirm | RTX 4060 Ti | 108 | 4.4785 | 1.8982 | 2.364x | 108 | 0 | 1.407x |
| confirm | RTX 5080 | 108 | 3.1370 | 1.8015 | 1.909x | 108 | 0 | 1.393x |

Of 760 target cases, 760 gained at least 5% and 0 measured slower. The worst paired ratio was 1.363x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355004, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355004, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355004, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355004, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355005, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355005, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355005, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355005, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Wide prefill at W >= 512

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 52 | 18.4260 | 3.8613 | 5.096x | 52 | 0 | 2.681x |
| RTX 3080 | 52 | 7.7440 | 2.7307 | 3.282x | 52 | 0 | 1.913x |
| RTX 4060 Ti | 52 | 9.1040 | 2.5800 | 3.469x | 52 | 0 | 2.607x |
| RTX 5080 | 52 | 4.5367 | 1.9800 | 2.449x | 52 | 0 | 1.791x |
| Combined | 208 | 8.1661 | 2.6259 | 3.452x | 208 | 0 | 1.791x |

The complete confirmation sweep spans 432 active shapes (4.0665 to 2.1718 us, 2.314x, 0 slower, minimum 1.363x).
