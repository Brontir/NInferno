# Score two QSA decode pages without a CTA query exchange

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width is the number of score rows in the current tile, batch counts sequences, heads holds the number of complete pools rather than the fixed four index heads, arg is the active flag and kind 0 denotes all live, 1 a tiled call with one live sequence, and 2 a tiled call with alternating valid lengths. Inputs with arg equal to zero keep the existing dispatch. The FP64 sample tolerance is 0.000005 plus 0.00001 times the reference magnitude. Repeated devices for a sweep appear under repeat- and are excluded from aggregate counts.

Check every score byte, untouched location and guard. A double-precision dot/ReLU reference samples the first, interior and final physical pools on every valid row after rounding queries to BF16. Also check the causal edge and inactive regions. Use reversed page and binding maps, live masks, nonzero score offsets, one-row tails and multiple batches. The engine fixture adds two 24-head decode calls with a partial page. Timings cover only score generation.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM86 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v24g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 3080 | 42 | 35.3707 | 34.4747 | 1.036x | 7 | 3 | 0.998x |
| screen-R1 | RTX 4060 Ti | 56 | 9.9637 | 7.4240 | 1.322x | 50 | 3 | 0.996x |
| screen-R2 | RTX 3070 | 56 | 19.8955 | 18.6683 | 1.155x | 36 | 0 | 1.011x |
| screen-R2 | RTX 3090 | 42 | 21.6064 | 20.0533 | 1.062x | 16 | 4 | 0.959x |
| confirm-R1 | RTX 3080 | 70 | 10.1547 | 10.1717 | 1.131x | 51 | 1 | 0.990x |
| confirm-R1 | RTX 4060 Ti | 84 | 8.3115 | 6.0587 | 1.291x | 76 | 4 | 0.977x |
| confirm-R2 | RTX 3070 | 70 | 17.3443 | 15.2712 | 1.134x | 41 | 0 | 1.013x |
| confirm-R2 | RTX 3090 | 70 | 10.8373 | 9.3269 | 1.090x | 42 | 0 | 1.006x |

Of 490 target cases, 319 gained at least 5% and 15 measured slower. The worst paired ratio was 0.959x. The 854 control cases reached 1.002x overall with 298 slower, worst 0.979x.

- screen-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302332, samples=7
- screen-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302332, samples=7
- screen-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=302332, samples=7
- screen-R2-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=302332, samples=7
- screen-R2-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=302332, samples=7 (fallback only)
- screen-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302332, samples=7 (fallback only)
- confirm-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302333, samples=9
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302333, samples=9
- confirm-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=302333, samples=9
- confirm-R2-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=302333, samples=9
- confirm-R2-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=302333, samples=9 (fallback only)
- confirm-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302333, samples=9 (fallback only)

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.
