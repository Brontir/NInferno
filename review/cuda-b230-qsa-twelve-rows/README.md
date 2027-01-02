# Shorten resident qwen4 qsa score panels to twelve rows

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width counts queries in the scored tile, batch counts sequences, heads records the number of pooled keys, arg counts 64-pool steps per CTA. kind bit 0 marks a nonzero starting tile with row limits and bit 2 the target schedule. The index geometry has four heads of 128 features and four tokens per pool. Tables map pages in reverse order. Widths at the occupancy boundary can coincide with fixed widths. Each contiguous series of samples remains a separate trial.

Compare the complete FP32 scratch bytewise including guarded, untouched and negative-infinity regions. Independently compute nonnegative dot products of rounded BF16 query and key data and head weights in FP64 for the first three, last two, every 137th and every 511th visible pool of each query within 0.000005 absolute error. Confirmation varies seed, row count, batch, history, starting tile and masking. The measured stage ends before top-k selection. The engine tests exercise selection and attention as well. Unchanged schedules are A/A noise controls. The 3080 screen had much higher absolute times than its confirmation and reached only 1.013x. Both runs are included.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM86 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r26f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 72 | 23.4837 | 23.2448 | 1.013x | 0 | 2 | 0.987x |
| screen | RTX 4070 Ti | 72 | 3.2768 | 3.0875 | 1.079x | 63 | 0 | 1.040x |
| screen | RTX 4090 | 88 | 3.3451 | 3.1819 | 1.070x | 69 | 0 | 1.019x |
| screen | RTX 5090 | 96 | 3.9627 | 3.6704 | 1.078x | 95 | 0 | 1.040x |
| confirm | RTX 3080 | 80 | 6.4512 | 5.9051 | 1.052x | 51 | 1 | 0.985x |
| confirm | RTX 4070 Ti | 72 | 3.3600 | 3.0720 | 1.080x | 63 | 0 | 1.043x |
| confirm | RTX 4090 | 92 | 3.3888 | 3.2085 | 1.065x | 77 | 0 | 1.024x |
| confirm | RTX 5090 | 100 | 4.0272 | 3.7536 | 1.081x | 100 | 0 | 1.053x |

Of 672 target cases, 518 gained at least 5% and 3 measured slower. The worst paired ratio was 0.985x. The 1200 control cases reached 1.000x overall with 445 slower, worst 0.938x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=572301, samples=7
- screen-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=572301, samples=7
- screen-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=572301, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=572301, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=573918, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=573918, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=573918, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=573918, samples=9
