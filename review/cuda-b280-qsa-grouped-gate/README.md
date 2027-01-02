# Reuse the bf16 grouped merge gate for masked qsa

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is columns, batch is sequences, heads records reserved split count and arg is the envelope maximum in keys. The low two bits of kind are 0 for an unmasked call, 1 for a truncated batch, 2 for no valid columns. Bit 2 marks a 64-column chunk from the shape rule, which is bypassed for at most four splits. The producer order is not timed. Splits contain generated maxima, positive sums, FP32 accumulators and selected empty cells. The CPU check uses base-two exponentials and tolerance 0.00001 plus 0.9% of magnitude for two BF16 boundaries. The GPU check is bitwise. Buffer sizes limit the sweep to 24 million partial elements.

Compare the master merge plus the packed sigmoid kernel to the identical grouped merge with a gate. Check every output byte and trailing guards, including inert columns, empty split rows and a NaN on an inert column. Sample entire heads against an independent double-precision weighted normalization and sigmoid. Cover stripe merges, both column chunks, direct owners, short and full statistics, contexts on either side of 32768, single and multi-sequence batches. These runs begin at synthetic split buffers. The integrated engine cases extend the model-op fixture through the width-256 boundary.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u34 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 226 | 16.6996 | 15.3571 | 1.223x | 226 | 0 | 1.063x |
| screen | RTX 4060 Ti | 226 | 9.2531 | 7.9469 | 1.232x | 226 | 0 | 1.054x |
| screen | RTX 5080 | 226 | 7.3193 | 6.2211 | 1.248x | 226 | 0 | 1.116x |
| confirm | RTX 3080 | 344 | 15.9760 | 14.1258 | 1.202x | 344 | 0 | 1.073x |
| confirm | RTX 4060 Ti | 344 | 9.8815 | 8.5025 | 1.205x | 344 | 0 | 1.068x |
| confirm | RTX 5080 | 344 | 6.7367 | 5.6400 | 1.246x | 344 | 0 | 1.092x |

Of 1710 target cases, 1710 gained at least 5% and 0 measured slower. The worst paired ratio was 1.054x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162900, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162900, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162900, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162901, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162901, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162901, samples=9
