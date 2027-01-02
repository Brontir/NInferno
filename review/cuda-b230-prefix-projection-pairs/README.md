# Issue paired key and value loads before dense draft prefix rotation

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width records the maximum prefix length, batch counts sequences, heads records head width and arg records layer count. kind bit 0 means paged storage instead of a ring, bit 1 enables biases and bit 2 enables rotation. All configurations have eight KV heads. In the confirmation sweep one batch member can be completely masked. The single and grouped forms use an inner stride of one head block per layer. Multiple layers of one layout are run together. Mixed-layout groups are outside this timing sweep.

Compare every stored byte and the guard, including unused rows. Independently recompute live keys in FP64 with the stored BF16 inputs, RMS, gain and the requested rotation, and check the values against the separate reference. Exercise multiple cache rows, reversed page tables, wrap, partial commits and zero accepted tokens in a batch member. Confirmation changes the seed, token counts, batch and starting position. Full-precision key checks allow 0.00003 + 0.5% of magnitude. The reference checks the values after BF16 bias rounding and FP16 conversion exactly on the generated input range. Both bias states are tested, including with grouped launches. Single and grouped calls use nonoverlapping key and value buffers.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r29f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 224 | 2.5327 | 2.3253 | 1.078x | 160 | 4 | 0.966x |
| screen | RTX 4060 Ti | 224 | 1.8543 | 1.7057 | 1.095x | 190 | 2 | 0.989x |
| screen | RTX 4090 | 224 | 2.0220 | 1.8347 | 1.098x | 197 | 0 | 1.022x |
| screen | RTX 5080 | 224 | 1.9130 | 1.7213 | 1.108x | 205 | 0 | 1.006x |
| screen | RTX 5090 | 224 | 1.9867 | 1.8140 | 1.104x | 204 | 2 | 0.998x |
| confirm | RTX 3080 | 224 | 2.2980 | 2.1323 | 1.074x | 157 | 6 | 0.957x |
| confirm | RTX 4060 Ti | 224 | 1.7883 | 1.6407 | 1.091x | 178 | 0 | 1.001x |
| confirm | RTX 4090 | 224 | 1.8740 | 1.7227 | 1.092x | 187 | 1 | 0.990x |
| confirm | RTX 5080 | 224 | 1.9113 | 1.7487 | 1.104x | 196 | 2 | 0.995x |
| confirm | RTX 5090 | 224 | 1.9797 | 1.8133 | 1.097x | 198 | 2 | 0.997x |

Of 2240 target cases, 1872 gained at least 5% and 19 measured slower. The worst paired ratio was 0.957x.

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
