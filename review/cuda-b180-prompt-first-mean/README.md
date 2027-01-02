# Start short complete prompt folds from the first half mean

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width counts unswept tokens, heads is the query count and arg is the block count. Kind bits zero and one select inverse rotation and a valid-column vector. Five blocks exercise the fallback. The CUDA compilation check uses the BF16 prompt launcher. The extracted harness also measures the rotated merge.

Matched all output bytes and guard regions of the original kernel on rotated and ordinary partials. A host implementation checks all columns of the first 32 head rows, every seventeenth row thereafter and all masked rows. On those rows maxima make exponent differences exact powers of two. It rounds every step through half and verifies the rotated or ordinary BF16 result numerically without tolerance. Other rows contain fractional scores. The new operator test compares the same masked prompt under two workspace sizes. The sweep stresses absent first blocks, holes and negative zero. The same NVCC 549 warning at the captured array in the pack lambda appears in both source versions. Each array is filled by unpack before pack is called.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac30f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| confirm | RTX 3080 | 360 | 2.5208 | 2.2996 | 1.108x | 329 | 11 | 0.919x |
| confirm | RTX 4060 Ti | 360 | 2.0480 | 1.8554 | 1.120x | 341 | 6 | 0.960x |
| confirm | RTX 5080 | 360 | 1.7580 | 1.5274 | 1.153x | 324 | 9 | 0.936x |
| confirm | RTX 5090 | 360 | 1.7694 | 1.5394 | 1.144x | 332 | 0 | 1.005x |

Of 1440 target cases, 1326 gained at least 5% and 26 measured slower. The worst paired ratio was 0.919x. The 480 control cases reached 1.000x overall with 192 slower, worst 0.975x.

- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=772253, samples=7
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=772253, samples=7
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=772253, samples=7
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=772253, samples=7
