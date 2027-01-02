# Transpose two-term gemma 4 merge chains to feature stripes

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per batch row, batch the number of these rows, heads counts query heads and arg is the split capacity. In kind, the bits above the low nibble encode head width. Bit 0 marks a short history, bit 2 the candidate dispatch and bit 3 a sink. The screen and confirmation include capacities above 16 and larger grids as controls. D64, D128, D256 and D512 use 8, 4, 2 and 16 query heads per KV head. Bc is 32. The tested producer outputs are synthetic.

Compare every BF16 output bit and allocation guard. Independently recompute the sink, weighted numerator and denominator for all outputs in FP64. Poison inactive split slots with NaNs and include live splits with zero mass. Confirmation varies seed, column counts, capacities, history and window widths. The RTX 5090 also has sub-5% and slower cases at around one microsecond, with a similar noise range in the unchanged dispatch controls. The revised production launcher and the test object both compiled for SM89. The harness launches the combine directly. PDL-capable devices use the serialization attribute without a concurrent projection or producer.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The SM89 object compiled locally from the updated CUDA test translation unit, including the production header. The full engine test was not linked or run.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r27f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 180 | 2.0690 | 1.8933 | 1.119x | 177 | 0 | 1.002x |
| screen | RTX 4060 Ti | 80 | 1.5360 | 1.4247 | 1.112x | 79 | 0 | 1.012x |
| screen | RTX 5080 | 180 | 1.2653 | 1.1183 | 1.084x | 130 | 1 | 0.995x |
| screen | RTX 5090 | 300 | 1.0843 | 1.0187 | 1.067x | 142 | 40 | 0.976x |
| confirm | RTX 3080 | 120 | 1.9837 | 1.7850 | 1.101x | 106 | 1 | 1.000x |
| confirm | RTX 4060 Ti | 60 | 1.4593 | 1.3137 | 1.089x | 51 | 0 | 1.002x |
| confirm | RTX 5080 | 120 | 1.1330 | 1.0503 | 1.102x | 97 | 0 | 1.004x |
| confirm | RTX 5090 | 240 | 1.1020 | 1.0420 | 1.076x | 128 | 28 | 0.957x |

Of 1280 target cases, 910 gained at least 5% and 70 measured slower. The worst paired ratio was 0.957x. The 3936 control cases reached 1.000x overall with 1735 slower, worst 0.950x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=615144, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=615144, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=615144, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=615144, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=132421, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=132421, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=132421, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=132421, samples=9
