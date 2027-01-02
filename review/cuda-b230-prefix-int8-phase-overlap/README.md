# Schedule int8 draft value stores before the key phase barrier

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width records the maximum prefix length, batch counts sequences, heads records head width and arg records layer count. kind bit 0 means paged storage instead of a ring, bit 1 enables biases and bit 2 enables rotation. All configurations have eight KV heads. In the confirmation sweep one batch member can be completely masked. This path has no bias and uses exactly one layer. Ring scales follow each lane of codes. Paged scales are supplied as a separate plane.

Compare every stored byte and the guard, including unused rows. Independently recompute live keys in FP64 with the stored BF16 inputs, RMS, gain and the requested rotation, and check the values against the separate reference. Exercise multiple cache rows, reversed page tables, wrap, partial commits and zero accepted tokens in a batch member. Confirmation changes the seed, token counts, batch and starting position. Both FOLD and rotary variants are included. Compare entire code and scale buffers bit-for-bit between arms. Independently dequantize all active elements. For values allow 0.51 group scale plus 0.0001, and for keys allow one group scale plus 0.025 and 0.9% of magnitude for BF16 normalization and rotation. The independent check is on reconstructed values, while byte equivalence is measured against the original kernel. The engine test also covers FOLD in a cyclic layout.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r32f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 56 | 3.0610 | 2.6560 | 1.121x | 52 | 1 | 0.988x |
| screen | RTX 4060 Ti | 56 | 2.1823 | 1.9300 | 1.121x | 55 | 0 | 1.027x |
| screen | RTX 4090 | 56 | 2.2613 | 2.0643 | 1.124x | 56 | 0 | 1.062x |
| screen | RTX 5080 | 56 | 2.1007 | 1.9630 | 1.102x | 45 | 1 | 1.000x |
| screen | RTX 5090 | 56 | 2.0870 | 1.9130 | 1.102x | 46 | 0 | 1.010x |
| confirm | RTX 3080 | 56 | 2.8097 | 2.4817 | 1.119x | 50 | 0 | 1.003x |
| confirm | RTX 4060 Ti | 56 | 2.0480 | 1.8347 | 1.116x | 54 | 0 | 1.012x |
| confirm | RTX 4090 | 56 | 2.1057 | 1.8880 | 1.123x | 56 | 0 | 1.058x |
| confirm | RTX 5080 | 56 | 2.0557 | 1.8580 | 1.104x | 46 | 0 | 1.010x |
| confirm | RTX 5090 | 56 | 2.0207 | 1.8343 | 1.102x | 45 | 0 | 1.013x |

Of 560 target cases, 505 gained at least 5% and 2 measured slower. The worst paired ratio was 0.988x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=615742, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=615742, samples=7
- screen-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=615742, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=615742, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=615742, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=193142, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=193142, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=193142, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=193142, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=193142, samples=9
