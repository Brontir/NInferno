# Fold dflash histories in live groups of eight or two parallel memories

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width records the drafted token count, batch the number of rows, heads the query head count, arg the common split capacity. In kind, bit 6 marks masked inputs, bit 7 the candidate dispatcher and bit 8 a 64-key far tile with a 32-key window tile. Low six bits select the history (1–32 indicate live split-count trials, 0 is long, 33–38 are boundary cases defined in run_case). The harness supplies both plans directly and times just the final reduction. The controls include a different capacity and grids outside the occupancy guard.

Check every BF16 output bit and allocation guard. Independently compute per-branch sums and weighted numerators, then merge the two masses in FP64 for all output components. The screen uses a 4096-key window and alpha 2. Confirmation switches to a 1024-key window and alpha 1.5, includes empty histories, the first far key, mixed rows, masked queries and different live tails. Past the valid split count the buffers are poisoned with NaNs. The earlier unconditional 32-lane experiment regressed on short histories and was rejected before these measurements. The integrated tests exercise quantized and unquantized producers.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r1g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3070 | 120 | 3.2560 | 2.5375 | 1.251x | 111 | 2 | 0.988x |
| screen | RTX 3080 | 180 | 3.2092 | 2.4222 | 1.275x | 171 | 0 | 1.017x |
| screen | RTX 4060 Ti | 80 | 2.5975 | 1.9298 | 1.305x | 77 | 0 | 1.022x |
| screen | RTX 5080 | 180 | 2.5243 | 1.6975 | 1.412x | 180 | 0 | 1.104x |
| screen | RTX 5090 | 280 | 2.6138 | 1.7508 | 1.419x | 280 | 0 | 1.097x |
| confirm | RTX 3080 | 210 | 3.3757 | 2.5003 | 1.298x | 203 | 0 | 1.017x |
| confirm | RTX 4060 Ti | 105 | 2.6948 | 2.0086 | 1.308x | 100 | 0 | 1.012x |
| confirm | RTX 4090 | 371 | 2.8948 | 2.0874 | 1.306x | 348 | 5 | 0.953x |
| confirm | RTX 5080 | 231 | 3.4086 | 2.3028 | 1.408x | 231 | 0 | 1.113x |
| confirm | RTX 5090 | 399 | 2.9477 | 2.0043 | 1.379x | 399 | 0 | 1.064x |

Of 2156 target cases, 2100 gained at least 5% and 7 measured slower. The worst paired ratio was 0.953x. The 179 control cases reached 1.000x overall with 58 slower, worst 0.985x.

- screen-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=357312, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=357312, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=357312, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=357312, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=357312, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=481993, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=481993, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=481993, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=481993, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=481993, samples=9
