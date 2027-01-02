# Carry compressed DSA cache rows into MMA registers

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width counts queries per sequence, batch counts sequences, heads counts query heads and arg is the selection capacity. kind 0 uses a cache image and irregularly spaced keys. 1 uses two paged sequences with shortened and empty sets, 2 uses contiguous selected positions with reversed pages and 3 offsets the paged cache bases by eight bytes. The last case and arg below 512 are controls. The CPU allowance is 0.001 plus 0.007 times the absolute FP64 reference. Both codecs use generated finite bytes and independent row scales. The host decoder rounds scaled K and V to BF16, then uses FP64 throughout. The bitwise comparison also covers the extra rounding of softmax probabilities in the GPU algorithm.

Compare every FP32 partial and every final BF16 byte, including the actual merge for multi-split rows (#2885 for intermediate splits). Cross-check every feature on the first, middle and last queries and heads with host FP64 softmax and a separate row-code decoder. Include empty sets, reversed page and binding maps, partial key tiles, both head layouts and both output stores. The integrated fixture adds the 511/512 boundary and ragged tails. Only the attention producer is timed. The merge runs during validation only.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM75 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v26f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 120 | 268.7630 | 142.1970 | 1.685x | 118 | 0 | 1.042x |
| screen | RTX 3080 | 120 | 100.7510 | 47.1680 | 1.682x | 113 | 0 | 1.009x |
| screen | RTX 4060 Ti | 120 | 110.6240 | 52.7970 | 1.714x | 115 | 0 | 1.006x |
| screen | RTX 5090 | 120 | 22.9730 | 14.1000 | 1.770x | 119 | 0 | 1.039x |
| confirm | RTX 3060 | 120 | 286.2320 | 159.7740 | 1.751x | 120 | 0 | 1.115x |
| confirm | RTX 3080 | 120 | 98.2400 | 58.4860 | 1.688x | 120 | 0 | 1.150x |
| confirm | RTX 4060 Ti | 120 | 117.5000 | 66.4320 | 1.639x | 120 | 0 | 1.144x |
| confirm | RTX 5090 | 120 | 21.4700 | 14.8090 | 1.709x | 120 | 0 | 1.163x |

Of 960 target cases, 945 gained at least 5% and 0 measured slower. The worst paired ratio was 1.006x. The 384 control cases reached 1.000x overall with 177 slower, worst 0.975x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=302335, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302335, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302335, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302335, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=302336, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302336, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302336, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302336, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.
