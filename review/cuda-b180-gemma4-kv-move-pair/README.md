# Move paired gemma 4 key and value packets together

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width counts layers. Arg is bytes per head row. Kind 0 is fully active, 1 skips alternating rows and 2 is all idle. The primary band has four to eight active requests with no idle positions. Layers 28 and 48 use D256, 32 uses D256, 43 uses D512. One-byte rows have one scale per plane, two-byte rows have no scales.

Every destination byte and FP32 scale was checked against a host copy using the addressed page or ring image. The harness checks that all unrelated data, scales and guards retain their original bytes. The two sweeps use different layer and batch counts and include partial and fully idle replays. The second sweep adds odd head counts and D512.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac6 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 4090 | 24 | 2.4160 | 2.3160 | 1.046x | 11 | 1 | 0.992x |
| screen | RTX 5070 Ti | 24 | 5.3163 | 5.1314 | 1.112x | 19 | 0 | 1.016x |
| screen | RTX 3070 | 24 | 5.7516 | 5.3720 | 1.104x | 18 | 0 | 1.008x |
| screen | RTX 3080 | 24 | 4.0749 | 3.9240 | 1.080x | 16 | 0 | 1.003x |
| screen | RTX 3090 | 24 | 3.9160 | 3.7200 | 1.087x | 17 | 0 | 1.017x |
| confirm | RTX 3090 | 24 | 3.9320 | 3.7040 | 1.087x | 15 | 0 | 1.019x |
| confirm | RTX 4070 Ti | 24 | 2.9960 | 2.6200 | 1.100x | 16 | 0 | 1.033x |
| confirm | RTX 4090 | 24 | 2.3520 | 2.1958 | 1.063x | 15 | 0 | 1.008x |
| confirm | RTX 5070 Ti | 24 | 5.2607 | 4.8755 | 1.122x | 19 | 1 | 0.988x |
| confirm | RTX 5090 | 24 | 1.7599 | 1.6646 | 1.077x | 12 | 1 | 0.998x |

Of 240 target cases, 158 gained at least 5% and 3 measured slower. The worst paired ratio was 0.988x. The 720 control cases reached 1.054x overall with 3 slower, worst 0.983x.

- screen-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=152181, samples=7
- screen-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=152181, samples=7
- screen-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=152181, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=152181, samples=7
- screen-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=152181, samples=7
- confirm-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=789571, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=789571, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=789571, samples=9
- confirm-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=789571, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=789571, samples=9
