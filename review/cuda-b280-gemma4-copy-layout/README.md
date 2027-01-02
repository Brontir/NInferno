# Resolve the gemma 4 call-row destination at launch

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is source token count and capacity, batch is copied row count, heads is KV head count and arg is head dimension. In kind bit 0 is paged, bit 1 coded and bit 2 a large offset. One launch updates both planes. The first sweep retains two discarded alternatives to consume identical random draws. Only u15 is included in reported results.

Compare every destination byte and FP32 scale with a serial CPU copy, including all untouched images and trailing guards. Use nonzero image indices on the destination and an additional source image in confirmation. Cover 64/128/256/512 channels, BF16 and byte-coded rows, page crossings, wraparound, uneven tails and positions near 2^30. The page lists in the kernel harness use a sufficient ring of backward physical pages. There is no unchanged layout in this launcher.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u15 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 236 | 2.3570 | 1.8863 | 1.188x | 195 | 0 | 1.022x |
| screen | RTX 4060 Ti | 236 | 2.5457 | 2.1591 | 1.161x | 230 | 0 | 1.037x |
| screen | RTX 5080 | 236 | 1.8242 | 1.4413 | 1.232x | 236 | 0 | 1.055x |
| screen | RTX 5090 | 236 | 1.8166 | 1.4340 | 1.257x | 236 | 0 | 1.084x |
| confirm | RTX 3060 | 632 | 2.2980 | 1.9527 | 1.140x | 466 | 0 | 1.004x |
| confirm | RTX 3080 | 632 | 1.9766 | 1.6670 | 1.159x | 554 | 0 | 1.009x |
| confirm | RTX 4060 Ti | 632 | 1.7918 | 1.5241 | 1.143x | 610 | 0 | 1.002x |
| confirm | RTX 5080 | 632 | 1.4521 | 1.2045 | 1.178x | 614 | 0 | 1.026x |
| confirm | RTX 5090 | 632 | 1.6447 | 1.3628 | 1.196x | 630 | 0 | 1.036x |

Of 4104 target cases, 3771 gained at least 5% and 0 measured slower. The worst paired ratio was 1.002x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162884, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162884, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162884, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162884, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162888, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162888, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162888, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162888, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162888, samples=9
