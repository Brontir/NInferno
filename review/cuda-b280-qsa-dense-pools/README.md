# Drop unused qsa index queries on wide dense passes

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per batch row, batch is sequences, heads records the number of RoPE axes and arg the initial context on the first sequence. In kind bit 0 marks a live-row mask, bit 1 the small-grid master and bit 2 an active replacement. R1 and R2 are two runs of the same sweep with the same seed. Each completed GPU and sweep contributes its own CSV. The extra u126f rows compare pool-only against the independent grouped joint preparer on their overlap. They run the same downstream score and mask checks. Pool FP64 tolerance is 0.0001 plus 0.5% of magnitude. The score reference rounds queries to BF16 and applies the four ReLUs in head order. A failed comparison exits nonzero.

Time the existing preparation kernels with and without queries. The omitted projection is outside both timing intervals. Start from the same raw keys, including incomplete earlier pools. Compare every cache byte and guard, sample normalized and rotated pools in FP64, then feed the two caches to the actual 513-pool score and top-512 mask kernels. Check bitwise equality and CPU dot products and rank order. The continuation uses generated intervening pool values to exercise the 2051 to 2052 transition. No query linear, full attention block, graph planner or full model was run. Small calls serve as unchanged controls.

The two QSA proposals overlap on dense, unmasked calls of at least sixteen columns per SM. In 324 separate comparisons against the grouped joint variant, omitting unused queries took 2.3893 us versus 5.6320 us (2.899x geometric mean, worst 1.709x). These comparisons are excluded from the master table.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production host dispatch and additional engine tests passed MSVC syntax checks only. No model was linked or run.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. u26f and u126f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 3080 | 80 | 5.7133 | 2.5047 | 2.416x | 80 | 0 | 1.278x |
| screen-R1 | RTX 4060 Ti | 88 | 4.4218 | 1.9549 | 2.522x | 88 | 0 | 1.195x |
| screen-R1 | RTX 5080 | 80 | 3.8540 | 1.7700 | 2.123x | 80 | 0 | 1.221x |
| screen-R2 | RTX 3070 | 88 | 5.2752 | 2.2652 | 2.854x | 88 | 0 | 1.303x |
| screen-R2 | RTX 5090 | 52 | 3.2713 | 1.9473 | 1.817x | 52 | 0 | 1.261x |
| confirm-R1 | RTX 3080 | 88 | 6.3493 | 2.5547 | 2.807x | 88 | 0 | 1.216x |
| confirm-R1 | RTX 4060 Ti | 100 | 6.0160 | 2.1333 | 2.918x | 100 | 0 | 1.213x |
| confirm-R1 | RTX 5080 | 80 | 4.1673 | 1.8753 | 2.362x | 80 | 0 | 1.284x |
| confirm-R2 | RTX 3070 | 96 | 6.4853 | 2.3893 | 3.556x | 96 | 0 | 1.221x |
| confirm-R2 | RTX 5090 | 56 | 3.7307 | 1.9360 | 1.940x | 56 | 0 | 1.275x |

Of 808 target cases, 808 gained at least 5% and 0 measured slower. The worst paired ratio was 1.195x. The 392 control cases reached 1.000x overall with 165 slower, worst 0.980x.

- screen-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162893, samples=7
- screen-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162893, samples=7
- screen-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162893, samples=7
- screen-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162893, samples=7
- screen-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162893, samples=7
- confirm-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162894, samples=9
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162894, samples=9
- confirm-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162894, samples=9
- confirm-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162894, samples=9
- confirm-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162894, samples=9
