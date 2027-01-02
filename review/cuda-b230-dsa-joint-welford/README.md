# Bound the welford tree in the paired dsa index launch

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width counts columns per sequence, batch counts sequences, heads is the query normalization width and arg records total rows. kind is a flat reversed binding (0) or shuffled page table (1), plus 2 for the original schedule beyond the SM bound. Each grid has two sets of CTAs. Timings include both query and key normalization in one launch.

Compare all query outputs and the entire key buffer bitwise, including masked locations and guards. Independently compute the reference mean, variance, gain and bias for every live component in FP64. Check BF16 results within 0.00002 + 0.5% of magnitude. The holdout changes the seed, width set and batch mix. Both equal and unequal stripe counts are covered. The standalone zero-bias wrapper shares the helper and was not benchmarked independently.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r20f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 264 | 6.3312 | 4.7909 | 1.245x | 264 | 0 | 1.093x |
| screen | RTX 4060 Ti | 308 | 5.2736 | 3.8304 | 1.304x | 308 | 0 | 1.172x |
| screen | RTX 5080 | 396 | 6.0133 | 4.2869 | 1.317x | 396 | 0 | 1.142x |
| screen | RTX 5090 | 396 | 6.2947 | 4.4723 | 1.337x | 396 | 0 | 1.165x |
| confirm | RTX 3060 | 324 | 6.2003 | 4.7155 | 1.243x | 324 | 0 | 1.099x |
| confirm | RTX 4070 Ti | 468 | 5.0512 | 3.7163 | 1.293x | 468 | 0 | 1.145x |
| confirm | RTX 5080 | 504 | 5.8493 | 4.1813 | 1.321x | 504 | 0 | 1.147x |

Of 2660 target cases, 2660 gained at least 5% and 0 measured slower. The worst paired ratio was 1.093x. The 436 control cases reached 1.000x overall with 175 slower, worst 0.995x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=531982, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=531982, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=531982, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=531982, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=723419, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=723419, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=723419, samples=9
