# Share two inkling 2 prompt pages across wider ctas

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per row, batch the number of rows, heads the total number of keys including history, arg the original warps per CTA. kind identifies contiguous storage (0), a sliding ring (1) or scattered pages (2), plus 4 where the schedule changes. The geometry is 24 query heads, 8 KV heads, D128 and relative width 16. Timings cover only the prompt kernel.

Compare every BF16 output bit including guards. Independently recompute the sink, relative bias, causal softmax and all 128 output components at three different query heads in FP64 within 0.0002 + 2% of magnitude. The check accommodates the existing tensor-core arithmetic. Confirmation varies seed, query lengths and history lengths. The weakest screen was an 86-token fresh prompt on 5080. Confirmation includes the adjacent 87-token case. Identical launches on both arms outside the guard serve as noise controls.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r10g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 117 | 33.0240 | 27.3920 | 1.168x | 112 | 0 | 1.023x |
| screen | RTX 4060 Ti | 81 | 22.1867 | 17.5787 | 1.183x | 77 | 0 | 1.000x |
| screen | RTX 5080 | 171 | 19.1680 | 17.4947 | 1.064x | 105 | 6 | 0.969x |
| screen | RTX 5090 | 297 | 20.0867 | 17.7093 | 1.093x | 248 | 0 | 1.003x |
| confirm | RTX 3080 | 108 | 26.9440 | 22.6500 | 1.180x | 108 | 0 | 1.067x |
| confirm | RTX 4060 Ti | 81 | 18.3467 | 16.0853 | 1.181x | 78 | 0 | 1.004x |
| confirm | RTX 5080 | 162 | 16.0733 | 14.2900 | 1.086x | 131 | 1 | 0.999x |
| confirm | RTX 5090 | 297 | 17.0200 | 14.7040 | 1.115x | 270 | 0 | 1.006x |

Of 1314 target cases, 1129 gained at least 5% and 7 measured slower. The worst paired ratio was 0.969x. The 2115 control cases reached 1.000x overall with 868 slower, worst 0.989x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=574113, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=574113, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=574113, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=574113, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=984771, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=984771, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=984771, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=984771, samples=9
