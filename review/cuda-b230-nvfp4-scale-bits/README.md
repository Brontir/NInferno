# Encode nvfp4 packet scales in fp32 before sm89

Base 81784a18b6d77000548888f20103f237a53e0a9a. Cuda compilation tools, release 12.8, V12.8.93.

width counts tokens, batch counts sequences, heads counts KV heads. arg identifies the split two-warp CTA (2), eight-token page tile (0) or ordinary eight-warp CTA (8). kind bit 0 marks a masked batch and bit 1 a source shifted by one BF16 element. Each contiguous series of samples is a trial. Coincident widths from explicit boundary sweeps are retained separately. If a GPU repeats in separate groups with the same seed, those trials appear separately. The comparison uses the standalone append dispatcher geometry with synthetic batched metadata and reversed page tables. Files prefixed control- correspond to SM89 and later, where the changed path is compiled out. Use that prefix when replaying on those architectures to classify them as controls. The measured kernel stores both K and V in NVFP4.

Check every output code byte, scale byte and guard on each arm independently against a host reference, including skipped rows, shuffled table rows, page crossings and sources offset by one BF16 element. The reference rotates in ascending axes, then uses toolkit E4M3 rounding and the nearest E2M1 magnitude with even ties. Inputs include signed zeros and tiny values. Confirmation changes the seed, initial page position, token counts and batch. The integrated test adds representable impulses at scale midpoints across the subnormal boundary. The changed packet code was timed on SM86. SM89 and SM120a are unchanged-code controls. No older devices were measured.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM86 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only r22 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash repeat.sh 89 > repeat.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 84 | 4.6683 | 4.2830 | 1.089x | 84 | 0 | 1.053x |
| screen | RTX 3080 | 84 | 3.3947 | 3.0780 | 1.092x | 84 | 0 | 1.059x |
| repeat-R1 | RTX 3060 | 108 | 5.2770 | 4.7787 | 1.092x | 108 | 0 | 1.050x |
| repeat-R1 | RTX 3080 | 105 | 4.8213 | 4.4587 | 1.089x | 104 | 0 | 1.035x |
| repeat-R2 | RTX 3070 | 108 | 4.6340 | 4.2467 | 1.093x | 106 | 0 | 1.014x |
| confirm-R1 | RTX 3060 | 96 | 4.7963 | 4.3700 | 1.092x | 96 | 0 | 1.052x |
| confirm-R1 | RTX 3080 | 93 | 3.5960 | 3.2787 | 1.087x | 92 | 0 | 1.036x |
| confirm-R2 | RTX 3070 | 96 | 3.8487 | 3.4957 | 1.090x | 92 | 0 | 1.039x |

Of 774 target cases, 766 gained at least 5% and 0 measured slower. The worst paired ratio was 1.014x. The 1164 control cases reached 1.000x overall with 469 slower, worst 0.974x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=662381, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=662381, samples=7
- control-screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=662381, samples=7 (fallback only)
- control-screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=662381, samples=7 (fallback only)
- repeat-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=664851, samples=7
- repeat-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=664851, samples=7
- control-repeat-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=664851, samples=7 (fallback only)
- repeat-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=664851, samples=7
- control-repeat-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=664851, samples=7 (fallback only)
- control-repeat-R2-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=664851, samples=7 (fallback only)
- control-repeat-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=664851, samples=7 (fallback only)
- control-repeat-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=664851, samples=7 (fallback only)
- confirm-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=198761, samples=9
- confirm-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=198761, samples=9
- control-confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=198761, samples=9 (fallback only)
- confirm-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=198761, samples=9
- control-confirm-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=198761, samples=9 (fallback only)
- control-confirm-R2-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=198761, samples=9 (fallback only)
- control-confirm-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=198761, samples=9 (fallback only)
- control-confirm-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=198761, samples=9 (fallback only)
