# Apply the inkling 2 attention gate in the single-split store

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per batch row, batch is the number of such rows, heads encodes history length including the current tokens, arg is the split count and kind identifies flat storage (0), a sliding ring (1) or scattered pages (2). The query geometry is H24, K8, D128, Dr16 throughout. The baseline uses 256 threads per block for BF16x8 gate multiplication. Shapes with more than one split in the confirmation are controls on the unchanged partial producer. The screen includes two rejected experiments on that producer to preserve RNG order. No projection is running beside the tested operation.

Time the complete attention plus gate sequence against the single fused launch. Both use the same split formula and the baseline uses the aligned BF16x8 gate. Compare all output bytes and guard regions and independently recompute all 128 components for the first, interior and final query rows using FP64 QK, relative logits, sink, normalization and gating. The holdout changes history, batch, relative table and window lengths and adds unchanged split-producer controls. The largest gains are at short histories. At about 1K keys the saved launch is a small fraction of attention. The integrated cases also compare the two BF16 roundings directly against separate operator calls in a page pool and a sliding window.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r6 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 72 | 29.6440 | 28.7780 | 1.056x | 28 | 7 | 0.993x |
| screen | RTX 3080 | 72 | 27.3873 | 26.1687 | 1.070x | 36 | 9 | 0.995x |
| screen | RTX 4060 Ti | 72 | 22.1013 | 21.3760 | 1.061x | 30 | 7 | 0.994x |
| screen | RTX 5070 Ti | 72 | 34.1180 | 32.7487 | 1.062x | 35 | 0 | 1.007x |
| screen | RTX 5080 | 72 | 14.9333 | 13.9807 | 1.079x | 47 | 0 | 1.004x |
| confirm | RTX 3070 | 135 | 21.2907 | 20.2667 | 1.058x | 69 | 16 | 0.990x |
| confirm | RTX 4070 Ti | 135 | 13.7387 | 13.0133 | 1.072x | 84 | 12 | 0.991x |
| confirm | RTX 4090 | 135 | 14.4187 | 13.4253 | 1.085x | 94 | 7 | 0.993x |
| confirm | RTX 5090 | 135 | 11.6573 | 10.9067 | 1.077x | 98 | 0 | 1.006x |

Of 900 target cases, 521 gained at least 5% and 58 measured slower. The worst paired ratio was 0.990x. The 63 control cases reached 1.000x overall with 19 slower, worst 0.986x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=715923, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=715923, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=715923, samples=7
- screen-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=715923, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=715923, samples=7
- confirm-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=773821, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=773821, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=773821, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=773821, samples=9
