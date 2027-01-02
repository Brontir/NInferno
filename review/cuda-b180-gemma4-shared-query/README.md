# Reuse gemma 4 shared-kv gain and angles across query heads

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width counts tokens, heads counts query heads and arg is D. Kind bit 0 selects a basis change and bit 2 marks the new dispatch. Values 0 and 1 are fallback controls. H16 is the 12B shape.

Every BF16 element and output guard matched the existing dispatch. Both paths were checked against an independent first-token one-hot reference, including Walsh-Hadamard basis conversion. The remaining rows use random BF16 projections, padded strides, long positions and a random gain. The confirmation changes positions, lengths and fallback shapes. The engine regression also compares every shared query to jointly prepared QKV. For H16 alone in the second sweep, paired geometric means were 1.245x at D256 and 1.085x at D512. One D512 turned row on the RTX 3060 at width 76 measured 0.963x.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac25 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 96 | 19.1138 | 17.8062 | 1.106x | 61 | 1 | 0.999x |
| screen | RTX 4080S | 96 | 9.8524 | 8.0498 | 1.201x | 89 | 0 | 1.037x |
| screen | RTX 5060 Ti | 108 | 12.4958 | 10.0747 | 1.255x | 103 | 1 | 0.997x |
| screen | RTX 5090 | 60 | 6.7840 | 5.8044 | 1.149x | 58 | 0 | 1.034x |
| confirm | RTX 3060 | 156 | 36.0018 | 32.6196 | 1.091x | 84 | 2 | 0.963x |
| confirm | RTX 3080 | 132 | 22.1333 | 20.8142 | 1.111x | 87 | 0 | 1.011x |
| confirm | RTX 4090 | 108 | 9.3831 | 8.2987 | 1.166x | 106 | 0 | 1.036x |
| confirm | RTX 5090 | 84 | 6.9840 | 6.0756 | 1.145x | 80 | 0 | 1.031x |
| confirm | RTX 2080 Ti | 132 | 37.0960 | 29.2151 | 1.243x | 91 | 4 | 0.985x |
| confirm | RTX 3090 | 132 | 19.9396 | 17.6640 | 1.132x | 96 | 1 | 1.000x |
| confirm | RTX 5060 Ti | 156 | 13.4453 | 10.6507 | 1.250x | 148 | 1 | 0.995x |
| confirm | RTX 5070 Ti | 132 | 20.1716 | 16.6782 | 1.206x | 129 | 0 | 1.025x |

Of 1392 target cases, 1132 gained at least 5% and 10 measured slower. The worst paired ratio was 0.963x. The 1728 control cases reached 1.000x overall with 703 slower, worst 0.970x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=307851, samples=7
- screen-RTX_4080S device=NVIDIA GeForce RTX 4080 SUPER, cc=89, sms=80, seed=307851, samples=7
- screen-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=307851, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=307851, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=919222, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=919222, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=919222, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=919222, samples=9
- confirm-RTX_2080_Ti device=NVIDIA GeForce RTX 2080 Ti, cc=75, sms=68, seed=919222, samples=9
- confirm-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=919222, samples=9
- confirm-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=919222, samples=9
- confirm-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=919222, samples=9
