# Emit cached dsa selections from a single warp-prefix exchange

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is the score envelope, batch is columns, heads is the split count (one), arg is top-k. kind 0 is continuous signed weighted ReLU, 1 rounds those scores, 2 is constant and 3 uses signed zeros and a short row. The first envelope is offset by one column to detect stray writes. Both GPU arrays retain poison before and after each correctness launch.

Check the full index array and counts against CPU rank and stable index order. Include score ties, signed zeros, equal rows, rows shorter than top-k, partial last warps and the register limit. In confirmation, also test top-k values above 2048 on equal and signed-zero rows, plus 8193-key streaming controls. Inputs mix signed weighted ReLU scores and adversarial ties. Timings cover selection alone and exclude score formation.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM75 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u23 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3070 | 60 | 8.1387 | 7.3773 | 1.082x | 42 | 0 | 1.020x |
| screen | RTX 4070 Ti | 60 | 5.8027 | 5.2573 | 1.079x | 42 | 0 | 1.006x |
| screen | RTX 5080 | 60 | 5.5837 | 5.1773 | 1.077x | 43 | 0 | 1.000x |
| confirm | RTX 2080 Ti | 196 | 18.3040 | 15.6560 | 1.149x | 196 | 0 | 1.057x |
| confirm | RTX 3080 | 196 | 7.3280 | 6.9060 | 1.074x | 127 | 0 | 1.016x |
| confirm | RTX 4060 Ti | 196 | 5.5003 | 5.1193 | 1.072x | 124 | 0 | 1.011x |
| confirm | RTX 5080 | 196 | 5.1453 | 4.9763 | 1.071x | 126 | 7 | 0.995x |
| confirm | RTX 5090 | 196 | 5.3357 | 5.1360 | 1.072x | 130 | 4 | 0.997x |

Of 1160 target cases, 830 gained at least 5% and 11 measured slower. The worst paired ratio was 0.995x. The 70 control cases reached 1.000x overall with 25 slower, worst 0.998x.

- screen-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162889, samples=7
- screen-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=162889, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162889, samples=7
- confirm-RTX_2080_Ti device=NVIDIA GeForce RTX 2080 Ti, cc=75, sms=68, seed=162895, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162895, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162895, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162895, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162895, samples=9
