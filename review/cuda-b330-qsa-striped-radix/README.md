# Distribute QSA radix votes over four shared banks

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width counts score rows in this tile, batch counts sequences, heads records the SM count, arg is the number of complete pools and kind is the score distribution. 0 and 1 are generated score rows (0 full, 1 ragged). 2 is zero, 3 uniform positive, 4 low cardinality, 5 subnormal, 6 mostly equal and 7 tightly spaced. The FP64 score sample tolerance is 0.0001 plus 0.00001 times the reference. Cases below six rows per SM or above 4096 complete pools are controls. The 16-row score launcher includes the pending Ada page queue for the production inputs. Repeat GPUs appear in repeat- files and count only once.

Use the actual BF16 score producer for two distributions, including reversed tables, varying visibility and nonzero row offsets. For these, verify sampled scores against FP64 dots on BF16 inputs. Include all-zero, uniform, mixed tied, near-uniform and closely spaced scores. Subnormals are correctness-only. Check every mask word against stable CPU sorting, including dead rows and final partial pools. The engine test expands the one-hot boundary fixture across a full score tile and a short tail. Timing isolates selection after score production.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM75 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v21g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 84 | 24.9280 | 19.6480 | 1.289x | 84 | 0 | 1.148x |
| screen | RTX 4060 Ti | 84 | 18.3220 | 14.0710 | 1.329x | 84 | 0 | 1.168x |
| screen | RTX 5090 | 84 | 18.9670 | 14.0240 | 1.358x | 84 | 0 | 1.105x |
| confirm-R1 | RTX 3080 | 84 | 27.1040 | 20.1280 | 1.336x | 84 | 0 | 1.131x |
| confirm-R1 | RTX 4060 Ti | 84 | 20.1200 | 14.2700 | 1.381x | 84 | 0 | 1.200x |
| confirm-R1 | RTX 5090 | 84 | 20.0270 | 15.3440 | 1.332x | 84 | 0 | 1.147x |
| confirm-R2 | RTX 3060 | 84 | 29.6900 | 21.7160 | 1.371x | 84 | 0 | 1.182x |
| confirm-R2 | RTX 4070 Ti | 84 | 20.6380 | 14.6240 | 1.371x | 84 | 0 | 1.194x |

Of 672 target cases, 672 gained at least 5% and 0 measured slower. The worst paired ratio was 1.105x. The 192 control cases reached 1.000x overall with 70 slower, worst 0.994x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302329, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302329, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302329, samples=7
- confirm-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302330, samples=9
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302330, samples=9
- confirm-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302330, samples=9
- confirm-R2-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=302330, samples=9
- repeat-confirm-R2-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302330, samples=9, 84 target cases 1.343x worst 1.136x. Repeated GPU excluded from aggregate.
- confirm-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=302330, samples=9
- repeat-confirm-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302330, samples=9, 84 target cases 1.334x worst 1.145x. Repeated GPU excluded from aggregate.

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.
