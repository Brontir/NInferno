# Prepare Qwen4 pools across ragged dense clients in one grid

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width is the maximum segment length. batch counts clients, heads the four index heads and arg the initial position of client zero. Kind 0 is equal widths, 1 is ragged. Adding 2 replaces the serial baseline by pool-only preparation, a stronger hypothetical control. Count only kinds 0 and 1 in the main table. Normalization uses a double RMS and phase reference with 0.0001 absolute plus 0.5 percent relative allowance after BF16 rounding, plus mandatory exact comparison of all pool bits to both device references.

Time only pooled-key and query preparation. No credit for the skipped query projection or host-side savings. Compare against production per-client warp, balanced or packed preparation and separately against serial pool-only preparation, which removes query work already. Test 1 to 2050 columns, heterogeneous lengths, repeated page boundaries, reversed physical pages, permuted table rows and all retained prefix sizes. Compare every pool byte with each baseline including untouched pages and check completed pools against a double-precision reference. The integrated fixture adds unequal widths and a retained tail in four distinct sequences. The model dispatch passed a host syntax check.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w31f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 2080 Ti | 57 | 13.2924 | 3.2711 | 4.305x | 57 | 0 | 1.842x |
| screen | RTX 4060 Ti | 57 | 9.0187 | 2.0018 | 4.049x | 57 | 0 | 1.784x |
| screen | RTX 5080 | 57 | 6.2133 | 1.7227 | 3.797x | 57 | 0 | 1.702x |
| screen | RTX 5090 | 57 | 7.3618 | 2.0942 | 3.601x | 57 | 0 | 1.758x |
| confirm | RTX 2080 Ti | 138 | 16.3653 | 3.3902 | 4.830x | 138 | 0 | 1.835x |
| confirm | RTX 4060 Ti | 138 | 11.5956 | 2.0916 | 4.560x | 138 | 0 | 1.714x |
| confirm | RTX 5080 | 138 | 7.7760 | 1.7253 | 4.187x | 138 | 0 | 1.732x |
| confirm | RTX 5090 | 138 | 9.0613 | 2.0720 | 4.089x | 138 | 0 | 1.761x |

Of 780 target cases, 780 gained at least 5% and 0 measured slower. The worst paired ratio was 1.702x. The 780 control cases reached 3.325x overall with 0 slower, worst 1.363x.

- screen-RTX_2080_Ti device=NVIDIA GeForce RTX 2080 Ti, cc=75, sms=68, seed=355031, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355031, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355031, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355031, samples=7
- confirm-RTX_2080_Ti device=NVIDIA GeForce RTX 2080 Ti, cc=75, sms=68, seed=355032, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355032, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355032, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355032, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Four to eight clients through 256 columns

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 64 | 16.2080 | 2.8622 | 5.558x | 64 | 0 | 3.671x |
| RTX 4060 Ti | 64 | 11.3556 | 2.0267 | 5.165x | 64 | 0 | 3.412x |
| RTX 5080 | 64 | 8.5147 | 1.6933 | 5.188x | 64 | 0 | 3.216x |
| RTX 5090 | 64 | 10.0320 | 2.0400 | 5.173x | 64 | 0 | 3.293x |
| Combined | 256 | 11.7280 | 2.0329 | 5.268x | 256 | 0 | 3.216x |

The complete confirmation sweep spans 552 active shapes (11.4169 to 2.2116 us, 4.407x, 0 slower, minimum 1.714x).

## Counterfactual serial pools only

Confirmation only. For each shape, remove the query preparation from the original kernel before comparing against grouped preparation. Both sides do only pool work.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 138 | 12.8684 | 3.3733 | 3.522x | 138 | 0 | 1.464x |
| RTX 4060 Ti | 138 | 8.3849 | 2.0480 | 3.121x | 138 | 0 | 1.375x |
| RTX 5080 | 138 | 6.9627 | 1.7422 | 3.421x | 138 | 0 | 1.426x |
| RTX 5090 | 138 | 8.6240 | 2.0889 | 3.564x | 138 | 0 | 1.363x |
| Combined | 552 | 8.8133 | 2.2080 | 3.402x | 552 | 0 | 1.363x |
