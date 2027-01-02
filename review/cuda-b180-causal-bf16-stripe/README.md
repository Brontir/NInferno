# Fold four bf16 causal attention splits in warp registers

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width is token count per request, heads is the query count and arg is split capacity. Kind bits 0, 1 and 2 denote gated, masked and aligned. Target cases have arg at most four. The BF16 geometry uses two KV heads at H8 and H16, four at H24.

All output bytes matched the existing chunk and direct-column policy. Both paths passed a separate double-precision weighted-average check with the intermediate BF16 rounding for the gate. The tolerance was 1.3% relative plus 1e-6 absolute. Empty heads, NaN partials at zero weights, ragged and fully masked rows, aligned splits, live splits and output guards were checked. The confirmation sets the ordinary split target from the production two-wave law, skips unreachable capacities and uses short histories within the capture. The controls include slots five, seven and eight.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The SM89 object compiled locally from the updated CUDA test translation unit, including the production header. The full engine test was not linked or run.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac26f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| confirm | RTX 3060 | 840 | 3.2000 | 1.9653 | 1.597x | 840 | 0 | 1.219x |
| confirm | RTX 3070 | 864 | 2.9440 | 1.9017 | 1.582x | 864 | 0 | 1.231x |
| confirm | RTX 4070 Ti | 864 | 2.0473 | 1.4606 | 1.472x | 864 | 0 | 1.149x |
| confirm | RTX 4090 | 864 | 1.9916 | 1.6183 | 1.259x | 861 | 0 | 1.033x |
| confirm | RTX 5080 | 864 | 1.9474 | 1.5137 | 1.340x | 864 | 0 | 1.088x |

Of 4296 target cases, 4293 gained at least 5% and 0 measured slower. The worst paired ratio was 1.033x. The 3084 control cases reached 1.001x overall with 868 slower, worst 0.955x.

- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=123522, samples=9
- confirm-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=123522, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=123522, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=123522, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=123522, samples=9
