# Prefetch page indices for long ada qsa score walks

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width counts queries in the scored tile, batch counts sequences, heads records the number of pooled keys, arg counts 64-pool steps per CTA. kind bit 0 marks a nonzero starting tile with row limits and bit 2 the target schedule. The index geometry has four heads of 128 features and four tokens per pool. Tables map pages in reverse order. Widths at the occupancy boundary can coincide with fixed widths. Each contiguous series of samples remains a separate trial.

Compare the complete FP32 scratch bytewise including guarded, untouched and negative-infinity regions. Independently compute nonnegative dot products of rounded BF16 query and key data and head weights in FP64 for the first three, last two, every 137th and every 511th visible pool of each query within 0.000005 absolute error. Confirmation varies seed, row count, batch, history, starting tile and masking. The measured stage ends before top-k selection. The engine tests exercise selection and attention as well. The clocked comparison uses the production page loop and dispatcher geometry. Only Ada exercises the new path. Other architectures run the unchanged code as controls in the screening sweep. Confirmation runs on those architectures have no applicable cells. Repeated devices from distinct groups use the same seed and are shown separately.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM86 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r28g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 4060 Ti | 165 | 38.4720 | 26.5387 | 1.213x | 164 | 0 | 1.025x |
| screen-R1 | RTX 4070 Ti | 142 | 26.2387 | 22.3147 | 1.213x | 141 | 0 | 1.039x |
| screen-R2 | RTX 4090 | 99 | 21.6747 | 18.8533 | 1.174x | 99 | 0 | 1.053x |
| confirm-R1 | RTX 4060 Ti | 169 | 39.0827 | 30.9760 | 1.215x | 163 | 2 | 0.985x |
| confirm-R1 | RTX 4070 Ti | 140 | 34.3040 | 26.1120 | 1.207x | 135 | 1 | 0.959x |
| confirm-R2 | RTX 4090 | 88 | 29.9453 | 24.0200 | 1.229x | 87 | 0 | 1.031x |

Of 803 target cases, 789 gained at least 5% and 3 measured slower. The worst paired ratio was 0.959x. The 659 control cases reached 1.000x overall with 220 slower, worst 0.973x.

- screen-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=572302, samples=7 (fallback only)
- screen-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=572302, samples=7
- screen-R1-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=572302, samples=7
- screen-R2-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=572302, samples=7 (fallback only)
- screen-R2-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=572302, samples=7
- screen-R2-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=572302, samples=7 (fallback only)
- screen-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=572302, samples=7 (fallback only)
- na36 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=573919, samples=9 (confirmation has no applicable shapes outside SM89)
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=573919, samples=9
- confirm-R1-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=573919, samples=9
- na36 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=573919, samples=9 (confirmation has no applicable shapes outside SM89)
- confirm-R2-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=573919, samples=9
- na36 device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=573919, samples=9 (confirmation has no applicable shapes outside SM89)
- na36 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=573919, samples=9 (confirmation has no applicable shapes outside SM89)
