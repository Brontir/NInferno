# Stop the DSA signed radix search when a whole bucket fits

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width is the maximum key count, batch the number of score columns and heads the chunk count selected by the real planner. Only the single-block route is timed. arg is the selection capacity. kind 0 and 5 use four generated signed weighted ReLU contributions, 1 uses their discretized scores, 2 constant values, 3 signed zeros and 4 near-uniform scores. The CPU reference uses a total comparison for finite keys including both signed zeros. Width outside 8193 to 16384 and arg below 2048 are controls.

Test every emitted index and count against a CPU top-k ordered by signed score, then signed zero, then position, followed by sorting the winners by position. Compare both GPU paths including padding. Include a shortened row, constant scores, coarse ties, signed zeros and narrowly spaced scores. Inputs are generated after the score stage. The additional engine cases include a row with tied scores, another with signed head weights and a smaller-rank fallback. Time only the single-block selector.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM75 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v35g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 135 | 38.5653 | 31.0613 | 1.243x | 135 | 0 | 1.130x |
| screen | RTX 4060 Ti | 135 | 38.5707 | 30.5440 | 1.290x | 135 | 0 | 1.179x |
| screen | RTX 5090 | 120 | 66.3253 | 46.6427 | 1.341x | 120 | 0 | 1.235x |
| confirm | RTX 3080 | 125 | 47.4453 | 39.7653 | 1.237x | 125 | 0 | 1.171x |
| confirm | RTX 4060 Ti | 135 | 53.7600 | 39.5947 | 1.301x | 135 | 0 | 1.221x |
| confirm | RTX 5090 | 120 | 67.9653 | 48.2240 | 1.348x | 120 | 0 | 1.266x |

Of 770 target cases, 770 gained at least 5% and 0 measured slower. The worst paired ratio was 1.130x. The 237 control cases reached 1.000x overall with 86 slower, worst 0.995x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302345, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302345, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302345, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302346, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302346, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302346, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.
