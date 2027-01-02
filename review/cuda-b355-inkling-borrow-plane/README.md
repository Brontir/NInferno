# Tile Inkling block starts into the free residual plane

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

Baseline source is the prior #2917 frame (including its original dispatch) layered onto the base. The code applies with or without #2917. width is tokens per request, heads the channel count and arg zero on fallback, 1 for an active frame comparison and 2 for an active channel walk. kind 0 uses a direct four-row ring, 1 uses a full history and a stored prefix, 3 uses a routed wrapping ring. One invocation per interval. FP64 tolerance is 0.000001 plus 0.004 times the reference magnitude. Only the filter is timed. Model-side tensor selection and restoring inputs are excluded.

Time the static filter using identical restored input and history before every interval. Check every output byte, all state and padding, and the untouched source. Compare seven channels of every token with an independent FP64 convolution. Include reversed slot bindings, non-aligned ring strides, whole and wrapped rings, partial stores, edge lengths and fallback controls. The engine fixture uses the 2304-channel size with a 517-token prompt immediately followed by one step consuming the updated state. The updated forward translation unit also compiled for SM89. The 1024- and 4096-channel sweeps exercise operator geometry and do not imply model availability at these widths.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w3f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 58 | 27.6480 | 14.5920 | 1.828x | 55 | 0 | 1.000x |
| screen | RTX 4060 Ti | 58 | 16.8480 | 10.2320 | 1.644x | 57 | 0 | 1.040x |
| screen | RTX 4070 Ti | 58 | 15.6160 | 8.2320 | 1.852x | 57 | 0 | 1.012x |
| screen | RTX 5080 | 58 | 18.3520 | 9.6080 | 1.992x | 58 | 0 | 1.200x |
| screen | RTX 5090 | 58 | 14.3520 | 6.6240 | 2.249x | 58 | 0 | 1.338x |
| confirm | RTX 3080 | 73 | 28.6720 | 15.3600 | 1.867x | 71 | 0 | 1.012x |
| confirm | RTX 4060 Ti | 73 | 17.4080 | 10.2880 | 1.641x | 72 | 0 | 1.039x |
| confirm | RTX 4070 Ti | 73 | 15.8720 | 8.7040 | 1.813x | 73 | 0 | 1.069x |
| confirm | RTX 5080 | 73 | 18.4320 | 9.7280 | 2.007x | 73 | 0 | 1.250x |
| confirm | RTX 5090 | 73 | 14.8480 | 6.6240 | 2.243x | 73 | 0 | 1.254x |

Of 655 target cases, 647 gained at least 5% and 0 measured slower. The worst paired ratio was 1.000x. The 305 control cases reached 0.999x overall with 83 slower, worst 0.932x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355006, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355006, samples=7
- screen-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=355006, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355006, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355006, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355007, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355007, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=355007, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355007, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355007, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Inkling 2 at 2304 channels

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 25 | 26.1120 | 16.3840 | 1.600x | 25 | 0 | 1.242x |
| RTX 4060 Ti | 25 | 17.4080 | 11.2640 | 1.516x | 25 | 0 | 1.301x |
| RTX 4070 Ti | 25 | 15.8880 | 9.2160 | 1.653x | 25 | 0 | 1.216x |
| RTX 5080 | 25 | 18.4320 | 10.2400 | 1.760x | 25 | 0 | 1.500x |
| RTX 5090 | 25 | 14.3520 | 6.6240 | 2.097x | 25 | 0 | 1.538x |
| Combined | 125 | 17.4080 | 10.2400 | 1.714x | 125 | 0 | 1.216x |

The complete confirmation sweep spans 365 active shapes (17.6320 to 8.7040 us, 1.904x, 0 slower, minimum 1.012x).
