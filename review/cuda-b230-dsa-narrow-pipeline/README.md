# Pipeline two resident dsa index pages on partitioned panels

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width counts columns in a sequence, batch counts sequences in the tile, heads is the number of index heads and arg is the key extent. kind is flat (0), a page table (1) or a wrapped address (2), plus 4 for the targeted route. The wrapped case stresses slot addressing even when the ring aliases earlier keys. Results use the same synthetic indexed rows on each arm. The grid includes all query groups. Each contiguous series of samples is a trial. Coincident shapes at clamped or rounded boundaries are retained as separate trials.

Compare every FP32 score byte and the output guard. Verify that locations past each visible prefix retain a sentinel. Independently compute the weighted ReLU of BF16 dot products in FP64 for each column at its first three, last two, every 137th and every 511th key, with absolute tolerance 0.000005. Confirmation varies the column count, batch, seed and page tail. These timings cover just scoring with top-k 2048. They exclude selection and subsequent sparse attention. Controls launch the matching specialization from the edited source. The earlier unbounded pipeline experiment is excluded from the speedup estimate.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r14f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3070 | 72 | 42.9504 | 33.2059 | 1.446x | 72 | 0 | 1.183x |
| screen | RTX 4060 Ti | 72 | 22.6288 | 13.9376 | 1.557x | 72 | 0 | 1.229x |
| screen | RTX 5090 | 45 | 21.2213 | 14.0853 | 1.417x | 42 | 3 | 0.988x |
| confirm | RTX 3060 | 63 | 41.3696 | 26.0096 | 1.685x | 63 | 0 | 1.361x |
| confirm | RTX 4070 Ti | 72 | 23.0741 | 13.4315 | 1.542x | 72 | 0 | 1.196x |
| confirm | RTX 5080 | 72 | 20.5029 | 12.0059 | 1.453x | 72 | 0 | 1.137x |

Of 396 target cases, 393 gained at least 5% and 3 measured slower. The worst paired ratio was 0.988x. The 252 control cases reached 1.000x overall with 88 slower, worst 0.986x.

- screen-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=431288, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=431288, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=431288, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=511799, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=511799, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=511799, samples=9
