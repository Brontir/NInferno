# Retain Inkling multi-query states through the token reduction

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width counts tokens, batch is the state count and heads the query count. kind selects the new dispatch. arg marks ordinary scratch (0) or independent gather (2). The generator uses independent query weights and a pseudorandom BF16 sequence repeated across input locations. The FP64 tolerance is 0.00005 plus 0.005 times the reference magnitude. The experiment includes both reduction launches on the baseline, without credit for any allocation changes.

Time the complete two-kernel mix against the new one-kernel mix. Compare every BF16 output byte and independently compute normalization, dot products, softmax and all weighted channels of sampled tokens in FP64. Exercise the device-dependent crossover and lengths above and below it. The added engine cases use the existing independent oracle for both three and four queries.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w17f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 4060 Ti | 30 | 133.4784 | 92.5984 | 1.438x | 28 | 0 | 1.045x |
| screen | RTX 5080 | 30 | 57.1344 | 41.0496 | 1.390x | 30 | 0 | 1.081x |
| screen | RTX 5090 | 24 | 38.1504 | 31.9424 | 1.391x | 24 | 0 | 1.095x |
| confirm | RTX 4060 Ti | 36 | 203.6512 | 155.4560 | 1.492x | 36 | 0 | 1.053x |
| confirm | RTX 5080 | 36 | 86.0000 | 63.6576 | 1.428x | 36 | 0 | 1.079x |
| confirm | RTX 5090 | 36 | 46.4528 | 35.1872 | 1.392x | 36 | 0 | 1.101x |

Of 192 target cases, 190 gained at least 5% and 0 measured slower. The worst paired ratio was 1.045x. The 114 control cases reached 1.000x overall with 53 slower, worst 0.992x.

- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355012, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355012, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355012, samples=7
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355013, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355013, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355013, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Three-query attention mixing

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4060 Ti | 18 | 202.1376 | 127.1232 | 1.631x | 18 | 0 | 1.284x |
| RTX 5080 | 18 | 85.6496 | 52.3712 | 1.574x | 18 | 0 | 1.318x |
| RTX 5090 | 18 | 46.0848 | 33.6064 | 1.531x | 18 | 0 | 1.333x |
| Combined | 54 | 81.4512 | 51.4224 | 1.578x | 54 | 0 | 1.284x |

The complete confirmation sweep spans 108 active shapes (81.9568 to 55.7216 us, 1.437x, 0 slower, minimum 1.053x).
