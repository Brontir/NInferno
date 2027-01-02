# Use every warp in wide qsa pool blocks

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per batch row, batch is sequences, heads records the number of RoPE axes and arg the initial context on the first sequence. In kind bit 0 marks a live-row mask, bit 1 the small-grid master and bit 2 an active replacement. R1 and R2 are two runs of the same sweep with the same seed. Each completed GPU and sweep contributes its own CSV. The harness uses FP64 reference tolerance 0.00001 plus 0.001% for queries and 0.0001 plus 0.5% for pools. The query branch has the original rotation and the pool branch retains exactly the same contraction. The joint grid keeps the original unmasked dispatch for smaller shapes.

Compare every FP32 query and pooled BF16 key bitwise, plus untouched pages and trailing guards. Use one or three RoPE axes, retained members, nonzero starting ranks, reversed pages, incomplete groups, masked and undersubscribed controls. Sample all query heads and completed pools against a separate FP64 normalization and rotary reference. The active grid includes starts at 2155 and 3902, past the dense boundary. These timings cover joint index preparation alone. A fully dense pass may separately omit its queries. The savings overlap and should not be added.

The two QSA proposals overlap on dense, unmasked calls of at least sixteen columns per SM. In 324 separate comparisons against the grouped joint variant, omitting unused queries took 2.3893 us versus 5.6320 us (2.899x geometric mean, worst 1.709x). These comparisons are excluded from the master table.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. u27f and u126f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 3080 | 78 | 12.3260 | 10.8480 | 1.104x | 62 | 0 | 1.027x |
| screen-R1 | RTX 4060 Ti | 90 | 9.0647 | 7.5733 | 1.183x | 90 | 0 | 1.112x |
| screen-R1 | RTX 5080 | 70 | 5.3180 | 4.2680 | 1.266x | 70 | 0 | 1.235x |
| screen-R2 | RTX 3070 | 90 | 14.0547 | 11.6893 | 1.098x | 59 | 0 | 1.011x |
| screen-R2 | RTX 5090 | 54 | 4.5793 | 3.5560 | 1.268x | 54 | 0 | 1.204x |
| confirm-R1 | RTX 3080 | 106 | 13.7813 | 12.4200 | 1.109x | 100 | 0 | 1.039x |
| confirm-R1 | RTX 4060 Ti | 126 | 11.4967 | 9.6000 | 1.193x | 126 | 0 | 1.108x |
| confirm-R1 | RTX 5080 | 96 | 6.5913 | 5.2107 | 1.265x | 96 | 0 | 1.203x |
| confirm-R2 | RTX 3070 | 116 | 20.3927 | 19.2173 | 1.081x | 71 | 0 | 1.012x |
| confirm-R2 | RTX 5090 | 58 | 5.3547 | 4.2587 | 1.252x | 58 | 0 | 1.190x |

Of 884 target cases, 786 gained at least 5% and 0 measured slower. The worst paired ratio was 1.011x. The 1080 control cases reached 1.000x overall with 430 slower, worst 0.969x.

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
