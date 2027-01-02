# Rotate aligned k8v4 append rows in register packets

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width counts tokens, batch counts sequences, heads counts KV heads. arg identifies the split two-warp CTA (2), eight-token page tile (0) or ordinary eight-warp CTA (8). kind bit 0 marks a masked batch and bit 1 a source shifted by one BF16 element. Each contiguous series of samples is a trial. Coincident widths from explicit boundary sweeps are retained separately. If a GPU repeats in separate groups with the same seed, those trials appear separately. The comparison uses the standalone append dispatcher geometry with synthetic batched metadata and reversed page tables. Bit 2 marks the new route. The offset test also offsets the FP8 key destination by one byte.

Check every output code byte, scale byte and guard on each arm independently against a host reference, including skipped rows, shuffled table rows, page crossings and sources offset by one BF16 element. The reference rotates in ascending axes, then uses toolkit E4M3 rounding and the nearest E2M1 magnitude with even ties. Inputs include signed zeros and tiny values. Confirmation changes the seed, initial page position, token counts and batch. Stress the occupancy boundary at one fewer, exactly and one more token than required. The integrated engine tests additionally exercise the direct table layout.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM86 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r21f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 3060 | 35 | 21.5040 | 19.4987 | 1.129x | 35 | 0 | 1.082x |
| screen-R1 | RTX 3080 | 26 | 19.5840 | 17.7843 | 1.126x | 26 | 0 | 1.084x |
| screen-R1 | RTX 4060 Ti | 33 | 15.2960 | 12.0533 | 1.239x | 32 | 0 | 1.001x |
| screen-R2 | RTX 3070 | 32 | 17.4400 | 16.9253 | 1.105x | 22 | 0 | 1.003x |
| screen-R2 | RTX 4070 Ti | 28 | 11.6147 | 9.3013 | 1.233x | 28 | 0 | 1.087x |
| screen-R2 | RTX 5070 Ti | 26 | 19.9970 | 15.6887 | 1.261x | 26 | 0 | 1.130x |
| screen-R2 | RTX 5080 | 25 | 8.6827 | 6.8013 | 1.251x | 25 | 0 | 1.142x |
| screen-R2 | RTX 5090 | 18 | 6.4523 | 5.3363 | 1.204x | 18 | 0 | 1.086x |
| confirm-R1 | RTX 3060 | 35 | 22.8907 | 20.7313 | 1.123x | 35 | 0 | 1.065x |
| confirm-R1 | RTX 3080 | 26 | 14.8207 | 13.4147 | 1.120x | 26 | 0 | 1.062x |
| confirm-R1 | RTX 4060 Ti | 32 | 14.4740 | 11.3880 | 1.244x | 31 | 0 | 1.033x |
| confirm-R2 | RTX 3070 | 29 | 18.5093 | 17.8460 | 1.093x | 20 | 1 | 0.997x |
| confirm-R2 | RTX 4070 Ti | 28 | 10.0480 | 8.2133 | 1.232x | 28 | 0 | 1.133x |
| confirm-R2 | RTX 5070 Ti | 26 | 16.7540 | 13.2203 | 1.258x | 26 | 0 | 1.135x |
| confirm-R2 | RTX 5080 | 24 | 7.9137 | 6.2963 | 1.244x | 24 | 0 | 1.139x |
| confirm-R2 | RTX 5090 | 16 | 6.1160 | 5.0630 | 1.187x | 16 | 0 | 1.092x |

Of 439 target cases, 418 gained at least 5% and 1 measured slower. The worst paired ratio was 0.997x. The 1449 control cases reached 1.000x overall with 562 slower, worst 0.975x.

- screen-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=664851, samples=7
- screen-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=664851, samples=7
- screen-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=664851, samples=7
- screen-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=664851, samples=7
- screen-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=664851, samples=7
- screen-R2-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=664851, samples=7
- screen-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=664851, samples=7
- screen-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=664851, samples=7
- confirm-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=198761, samples=9
- confirm-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=198761, samples=9
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=198761, samples=9
- confirm-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=198761, samples=9
- confirm-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=198761, samples=9
- confirm-R2-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=198761, samples=9
- confirm-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=198761, samples=9
- confirm-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=198761, samples=9
