# Merge dynamic QSA unions with two heads per block

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width is query rows per sequence, batch counts sequences, heads is the query head count and arg is the split capacity. kind 0 uses a compact gated union. kind 1 uses a larger ungated union. kind 2 stresses variable occupancy and invalid rows. The FP64 sample tolerance is 0.000003 plus 0.004 times the reference magnitude. Widths at most 16 or capacities above 16 run the original kernel in both arms. Generated union counts stress the merge in isolation and do not assume particular indexer statistics or workspace pressure.

Replay the existing and new merges on generated split records, with capacities set from the GPU SM count and the number of row groups. Include full, broad and mixed unions, with and without gates, partial final groups, invalid rows, zero-weight records and NaN-poisoned unused storage. Compare every output byte. Independently evaluate all 256 features in sampled rows at first, middle and last heads using double-precision normalized exponentials. The engine fixture adds three 24-head ragged calls spanning the register bounds. Timings exclude the unchanged producer.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v2f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 90 | 68.0560 | 46.8110 | 1.596x | 90 | 0 | 1.067x |
| screen | RTX 4060 Ti | 78 | 41.5660 | 15.1340 | 2.376x | 78 | 0 | 1.197x |
| screen | RTX 4070 Ti | 84 | 32.5760 | 14.3320 | 2.147x | 84 | 0 | 1.195x |
| screen | RTX 5090 | 90 | 33.4960 | 15.2670 | 2.191x | 90 | 0 | 1.455x |
| confirm | RTX 3080 | 162 | 60.8640 | 41.8240 | 1.536x | 162 | 0 | 1.072x |
| confirm | RTX 4060 Ti | 132 | 35.8680 | 13.9790 | 2.354x | 132 | 0 | 1.111x |
| confirm | RTX 4070 Ti | 162 | 30.5280 | 13.7600 | 2.131x | 162 | 0 | 1.190x |
| confirm | RTX 5090 | 132 | 33.0500 | 14.6500 | 2.225x | 132 | 0 | 1.419x |

Of 930 target cases, 930 gained at least 5% and 0 measured slower. The worst paired ratio was 1.067x. The 198 control cases reached 1.000x overall with 78 slower, worst 0.984x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302316, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302316, samples=7
- screen-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=302316, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302316, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302317, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302317, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=302317, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302317, samples=9
