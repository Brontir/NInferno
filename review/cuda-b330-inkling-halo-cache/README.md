# Send filtered Inkling prompt tiles straight into the cache

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per sequence, batch counts sequences, heads counts query heads and arg indicates the time-strip baseline. In kind, bit 0 selects paged cache, bit 1 a large state ring, bit 2 dynamic taps and bit 3 paired queries on the comparison arm. width below 129 is a fallback control. The host checks the pre-norm BF16 filter against FP64 within 0.000002 plus 0.004 times its magnitude. It then uses those tested BF16 values as inputs to a separate norm check within 0.00001 plus 0.005 times the reference. All GPU bytes are compared exactly. Three or seven launches of the pair reuse mutable data within an interval. The projection and ring are restored before the next interval.

Time the complete pair of launches. The comparison arm includes both existing filter grids and also the denser paired-query launcher from the #2875 train where that dispatch applies. Check every cache, ring, query and relative byte. Verify that raw K/V stay unchanged. Independently check host ring updates and sample FP64 filtering, clipping and normalization on first, middle and last tokens. Cover reversed pages, images, empty stores and shortened prefixes. The integrated fixture calls both operators with both tap modes. The model pass and kernel translation units compiled for SM89. The harness restores the ring and projection inputs outside each timed interval.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v43f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 64 | 37.6320 | 19.7893 | 1.779x | 64 | 0 | 1.110x |
| screen | RTX 4060 Ti | 64 | 26.5147 | 18.6880 | 1.294x | 56 | 0 | 1.019x |
| screen | RTX 5080 | 64 | 17.4080 | 9.5627 | 1.855x | 64 | 0 | 1.094x |
| screen | RTX 5090 | 64 | 67.2453 | 25.9413 | 2.491x | 64 | 0 | 1.333x |
| confirm | RTX 3080 | 132 | 42.5813 | 23.6373 | 1.809x | 130 | 0 | 1.014x |
| confirm | RTX 4060 Ti | 132 | 28.8720 | 21.3893 | 1.321x | 102 | 0 | 1.020x |
| confirm | RTX 5080 | 132 | 21.2187 | 10.7600 | 1.861x | 132 | 0 | 1.098x |
| confirm | RTX 5090 | 132 | 78.3280 | 28.6667 | 2.472x | 132 | 0 | 1.323x |

Of 784 target cases, 744 gained at least 5% and 0 measured slower. The worst paired ratio was 1.014x. The 80 control cases reached 1.001x overall with 18 slower, worst 0.989x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302348, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302348, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=302348, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302348, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302349, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302349, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=302349, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302349, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.
