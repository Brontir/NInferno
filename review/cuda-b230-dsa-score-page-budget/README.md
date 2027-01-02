# Scale the dsa key walk to the available sm wave

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width counts columns in a sequence, batch counts sequences in the tile, heads is the number of index heads and arg is the key extent. kind is flat (0), a page table (1) or a wrapped address (2), plus 4 for the targeted route. The wrapped case stresses slot addressing even when the ring aliases earlier keys. Results use the same synthetic indexed rows on each arm. The grid includes all query groups. Each contiguous series of samples is a trial. Coincident shapes at clamped or rounded boundaries are retained as separate trials.

Compare every FP32 score byte and the output guard. Verify that locations past each visible prefix retain a sentinel. Independently compute the weighted ReLU of BF16 dot products in FP64 for each column at its first three, last two, every 137th and every 511th key, with absolute tolerance 0.000005. Confirmation varies the column count, batch, seed and page tail. These timings cover just scoring with top-k 2048. They exclude selection and subsequent sparse attention. The comparison instantiates both schedules from the original kernel body. Controls are identical schedules in both arms, including the small narrow panels already using two pages.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r15f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3070 | 168 | 37.9221 | 19.9445 | 1.992x | 168 | 0 | 1.153x |
| screen | RTX 4060 Ti | 153 | 26.5557 | 11.3323 | 2.069x | 153 | 0 | 1.366x |
| screen | RTX 5090 | 168 | 26.9883 | 9.1189 | 2.214x | 168 | 0 | 1.262x |
| confirm | RTX 3060 | 135 | 39.1440 | 23.1253 | 1.873x | 135 | 0 | 1.200x |
| confirm | RTX 4070 Ti | 168 | 26.7080 | 10.4512 | 2.172x | 168 | 0 | 1.285x |
| confirm | RTX 5080 | 168 | 24.7880 | 8.5747 | 2.180x | 168 | 0 | 1.145x |

Of 960 target cases, 960 gained at least 5% and 0 measured slower. The worst paired ratio was 1.145x. The 262 control cases reached 1.000x overall with 102 slower, worst 0.985x.

- screen-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=431288, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=431288, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=431288, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=511799, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=511799, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=511799, samples=9
