# Double-buffer unsaturated 64-row inkling 2 prompt ctas

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per row, batch the number of rows, heads the total number of keys including history, arg the master warps per CTA. kind identifies contiguous storage (0), a sliding ring (1) or scattered pages (2), plus 4 when the new path applies. The geometry is 24 query heads, 8 KV heads, D128 and relative width 16. The timed launch is the prompt kernel only. Repeated confirmation groups use the same seed. Each CSV retains the original device and trial grouping.

Compare every BF16 output bit including guards. Independently recompute attention with relative bias, the sink and softmax in FP64 for three query heads at different columns and check all 128 components of each within 0.0002 + 2% of magnitude. The check accommodates the existing tensor-core arithmetic. Confirmation varies prompt lengths, batch, cache history and seed. The control launches use the same baseline function in both arms to quantify harness noise. They do not measure regenerated fallback code.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r11f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 24 | 11.8533 | 10.4667 | 1.156x | 24 | 0 | 1.119x |
| screen | RTX 3080 | 114 | 16.2133 | 14.4373 | 1.123x | 113 | 0 | 1.050x |
| screen | RTX 4060 Ti | 42 | 9.5140 | 8.7653 | 1.116x | 40 | 0 | 1.036x |
| screen | RTX 5080 | 132 | 11.3733 | 9.8527 | 1.140x | 131 | 0 | 1.049x |
| confirm-R1 | RTX 4060 Ti | 54 | 14.0360 | 12.1813 | 1.125x | 52 | 0 | 1.044x |
| confirm-R1 | RTX 5090 | 366 | 19.3220 | 16.4127 | 1.140x | 362 | 0 | 1.027x |
| confirm-R2 | RTX 3060 | 24 | 18.7407 | 15.9273 | 1.164x | 24 | 0 | 1.103x |
| confirm-R2 | RTX 3070 | 72 | 19.0720 | 16.2127 | 1.134x | 72 | 0 | 1.072x |
| confirm-R2 | RTX 3080 | 144 | 21.4953 | 18.5093 | 1.135x | 144 | 0 | 1.066x |
| confirm-R2 | RTX 5080 | 192 | 17.2460 | 15.0227 | 1.149x | 192 | 0 | 1.074x |
| confirm-R2 | RTX 5090 | 366 | 19.2900 | 16.4180 | 1.140x | 362 | 0 | 1.022x |

Of 1530 target cases, 1516 gained at least 5% and 0 measured slower. The worst paired ratio was 1.022x. The 1632 control cases reached 1.000x overall with 762 slower, worst 0.991x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=614511, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=614511, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=614511, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=614511, samples=7
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=813627, samples=9
- confirm-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=813627, samples=9
- confirm-R2-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=813627, samples=9
- confirm-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=813627, samples=9
- confirm-R2-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=813627, samples=9
- confirm-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=813627, samples=9
- confirm-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=813627, samples=9
