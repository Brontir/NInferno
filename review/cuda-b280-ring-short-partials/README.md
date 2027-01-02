# Overlap four dflash ring partials with the softmax fold

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is query tokens, batch is sequences, heads 16 and 32 denote D128 and heads 64 denotes D64. arg is the reserved split count. kind encodes the context upper bound multiplied by eight plus four for window 4096 (zero for 2048) plus mask 0 full, 1 heterogeneous, 2 short or 3 invalid. Up to four slots take the new path. Five to sixteen slots are controls. Direct plans and larger envelopes are skipped. Repeated devices for a sweep appear under repeat- and are excluded from aggregate counts. The FP64 sample tolerance is 0.00001 plus 0.004 times the reference magnitude.

Replay the production split plan and the current packed-versus-scalar decision on generated partials, with both windows, all three head geometries, full, heterogeneous, short and invalid contexts, masked columns and NaN-filled unused splits. Check every output byte and independently evaluate a double-precision normalized exponential reference on every 17th token-head row across all features. The integrated fixture adds graph replays with changing live counts. The benchmark times only the reduction, after the unchanged partial producer.

The worst active timing is the invalid-context zero-fill check on RTX 5090. Across the 8025 changed cases with valid lengths, 7995 reached 1.05x, 2 were slower and the worst reached 0.980x. The geometric mean was 1.432x. The weakest control was an unchanged, identical-kernel replay on RTX 3080. This highlights timing variation on very short launches.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM75 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u47g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 3080 | 158 | 5.2224 | 3.6864 | 1.398x | 153 | 0 | 1.000x |
| screen-R1 | RTX 4060 Ti | 158 | 5.1536 | 3.1688 | 1.559x | 157 | 0 | 1.048x |
| screen-R1 | RTX 5080 | 158 | 2.7864 | 2.1824 | 1.390x | 157 | 0 | 1.025x |
| screen-R2 | RTX 3070 | 158 | 5.3184 | 3.4096 | 1.481x | 157 | 0 | 1.043x |
| screen-R2 | RTX 5090 | 158 | 2.7096 | 1.9336 | 1.357x | 153 | 0 | 1.017x |
| confirm-R1 | RTX 3080 | 1470 | 4.1960 | 3.0696 | 1.400x | 1460 | 2 | 0.980x |
| confirm-R1 | RTX 4060 Ti | 1470 | 3.4544 | 2.3424 | 1.498x | 1461 | 0 | 1.000x |
| confirm-R1 | RTX 5080 | 1470 | 2.5632 | 1.8368 | 1.373x | 1466 | 0 | 1.013x |
| confirm-R2 | RTX 3070 | 1470 | 3.8616 | 2.6344 | 1.507x | 1469 | 0 | 1.040x |
| confirm-R2 | RTX 5090 | 1470 | 2.5296 | 1.7088 | 1.379x | 1448 | 1 | 0.965x |

Of 8140 target cases, 8081 gained at least 5% and 3 measured slower. The worst paired ratio was 0.965x. The 8090 control cases reached 1.000x overall with 3039 slower, worst 0.882x.

- screen-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162922, samples=7
- screen-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162922, samples=7
- screen-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162922, samples=7
- screen-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162922, samples=7
- repeat-screen-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162922, samples=7, 158 target cases 1.542x worst 1.005x. Repeated GPU excluded from aggregate.
- repeat-screen-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162922, samples=7, 158 target cases 1.368x worst 0.986x. Repeated GPU excluded from aggregate.
- screen-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162922, samples=7
- confirm-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162923, samples=9
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162923, samples=9
- confirm-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162923, samples=9
- confirm-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162923, samples=9
- repeat-confirm-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162923, samples=9, 1470 target cases 1.482x worst 1.000x. Repeated GPU excluded from aggregate.
- repeat-confirm-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162923, samples=9, 1470 target cases 1.348x worst 0.987x. Repeated GPU excluded from aggregate.
- confirm-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162923, samples=9
