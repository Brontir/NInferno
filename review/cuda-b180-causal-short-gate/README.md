# Prefetch the output gate for short causal attention merges

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width is token count per request, heads is the query count and arg is split capacity. Kind bits 0, 1 and 2 denote gated, masked and aligned. The target has bit 0 set. Ungated controls use the fallback variant.

All output bytes matched the original short stripe with gate, empty heads, NaN partials at zero weights, masks and output guards. A double-precision exponential-weighted sum checks the result with a 1.3% relative plus 1e-6 absolute tolerance, including the pre-gate BF16 rounding. Offset views are correctness-only. The final sweep covers three query head counts and the boundary with the existing gated-panel dispatch. Unchanged gated-panel dispatches are outside both sweeps.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The SM89 object compiled locally from the updated CUDA test translation unit, including the production header. The full engine test was not linked or run.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac27f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| confirm | RTX 3060 | 408 | 2.0290 | 1.8097 | 1.117x | 408 | 0 | 1.065x |
| confirm | RTX 3080 | 648 | 2.1390 | 1.9017 | 1.121x | 648 | 0 | 1.082x |
| confirm | RTX 4060 Ti | 480 | 1.6910 | 1.5086 | 1.116x | 476 | 0 | 1.045x |
| confirm | RTX 4090 | 816 | 1.7554 | 1.5721 | 1.115x | 816 | 0 | 1.065x |
| confirm | RTX 5080 | 672 | 1.6377 | 1.4624 | 1.122x | 672 | 0 | 1.065x |

Of 3024 target cases, 3020 gained at least 5% and 0 measured slower. The worst paired ratio was 1.045x. The 5760 control cases reached 1.000x overall with 1735 slower, worst 0.959x.

- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=176224, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=176224, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=176224, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=176224, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=176224, samples=9
