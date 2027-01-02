# Issue two FP8 token-head packets per CTA on single-request appends

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width is the number of tokens and heads counts KV heads. arg 0 denotes the old page tile, otherwise the old warp count. kind 0, 1 and 2 mean direct, selected or masked metadata. Add 4 for shifted arrays. Short calls and shifted arrays exercise unchanged controls. The confirm sweep changes input seeds, lengths and page origins. All builds before SM89 use the scalar E4M3 helper. No Ada machine returned data on the final sweeps.

Time cache append alone, including each former page or warp dispatch. Independently rotate each key on the CPU, compute the rounded FP16 scales, encode with the CUDA host E4M3 converter and compare both full buffers including untouched pages and guard regions. Exercise direct, selected and masked metadata, partial pages, 2 and 4 KV heads, and a one-element shift in all four arrays. Add engine tests at 15, 16, 17 and 257 tokens with an offset view. Both SM75 and SM89 production objects compiled locally.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w82f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 2080 Ti | 78 | 4.4781 | 4.0962 | 1.114x | 72 | 0 | 1.031x |
| screen | RTX 3080 | 78 | 3.1185 | 2.8315 | 1.109x | 67 | 3 | 0.982x |
| screen | RTX 5080 | 78 | 1.6773 | 1.4439 | 1.248x | 78 | 0 | 1.091x |
| screen | RTX 5090 | 78 | 1.6810 | 1.4422 | 1.181x | 78 | 0 | 1.084x |
| confirm | RTX 2080 Ti | 84 | 5.7593 | 4.9510 | 1.125x | 78 | 0 | 1.022x |
| confirm | RTX 3080 | 84 | 4.0642 | 3.4599 | 1.110x | 68 | 8 | 0.960x |
| confirm | RTX 5080 | 84 | 1.9372 | 1.5513 | 1.255x | 84 | 0 | 1.075x |
| confirm | RTX 5090 | 84 | 1.7038 | 1.4272 | 1.183x | 83 | 0 | 1.023x |

Of 648 target cases, 608 gained at least 5% and 11 measured slower. The worst paired ratio was 0.960x. The 192 control cases reached 1.001x overall with 77 slower, worst 0.964x.

- screen-RTX_2080_Ti device=NVIDIA GeForce RTX 2080 Ti, cc=75, sms=68, seed=355017, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355017, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355017, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355017, samples=7
- confirm-RTX_2080_Ti device=NVIDIA GeForce RTX 2080 Ti, cc=75, sms=68, seed=355018, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355018, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355018, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355018, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Four KV heads across all lengths

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 42 | 6.4810 | 5.6264 | 1.102x | 37 | 0 | 1.022x |
| RTX 3080 | 42 | 4.4994 | 3.9406 | 1.081x | 31 | 6 | 0.960x |
| RTX 5080 | 42 | 2.0041 | 1.6701 | 1.264x | 42 | 0 | 1.097x |
| RTX 5090 | 42 | 1.7971 | 1.5651 | 1.180x | 42 | 0 | 1.094x |
| Combined | 168 | 3.9874 | 3.3687 | 1.155x | 152 | 6 | 0.960x |

The complete confirmation sweep spans 336 active shapes (3.4985 to 3.1387 us, 1.167x, 8 slower, minimum 0.960x).
