# Let Inkling dynamic KV samples read neighbors before in-place stores

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per request, heads is the channel count (128 channels per attention head), arg marks the new route and kind 1 a retained ring with position slots and stored lengths. kind 0 uses a four-row direct ring. The FP64 sample tolerance is 0.000001 plus 0.004 times the reference magnitude. Before each timed interval a device copy resets both plane inputs and history outside the events. Each interval replays thirteen calls reusing that mutable state.

Time only the paired dynamic convolution. Verify every output and state byte, including ring padding. A host simulation independently checks the state and computes FP64 convolutions at seven channels of each sample and both planes. Include non-aligned state strides, reversed bindings, zero and partial stores, and unchanged wrapping-strip controls. The engine fixture compares paired execution with independent K and V calls across both size boundaries.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w14f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 52 | 3.0326 | 2.0283 | 1.672x | 52 | 0 | 1.147x |
| screen | RTX 3080 | 96 | 3.6825 | 2.0831 | 1.883x | 94 | 0 | 1.000x |
| screen | RTX 4060 Ti | 68 | 2.6978 | 1.6345 | 1.750x | 66 | 0 | 1.019x |
| screen | RTX 5080 | 97 | 2.7175 | 1.4572 | 2.094x | 97 | 0 | 1.089x |
| screen | RTX 5090 | 115 | 3.2935 | 1.5028 | 2.184x | 115 | 0 | 1.392x |
| confirm | RTX 3060 | 95 | 3.2615 | 2.1268 | 1.678x | 94 | 0 | 1.032x |
| confirm | RTX 3080 | 158 | 4.0960 | 2.0677 | 1.997x | 158 | 0 | 1.102x |
| confirm | RTX 4060 Ti | 106 | 2.9145 | 1.6935 | 1.879x | 106 | 0 | 1.120x |
| confirm | RTX 5080 | 170 | 3.4658 | 1.4966 | 2.200x | 170 | 0 | 1.239x |
| confirm | RTX 5090 | 197 | 3.7218 | 1.5262 | 2.324x | 197 | 0 | 1.297x |

Of 1154 target cases, 1149 gained at least 5% and 0 measured slower. The worst paired ratio was 1.000x. The 1366 control cases reached 1.001x overall with 332 slower, worst 0.959x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355010, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355010, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355010, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355010, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355010, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355011, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355011, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355011, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355011, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355011, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Retained windows of at least 16 samples

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 19 | 5.4351 | 2.4418 | 2.222x | 19 | 0 | 1.830x |
| RTX 3080 | 48 | 6.2228 | 2.3631 | 2.653x | 48 | 0 | 1.869x |
| RTX 4060 Ti | 26 | 4.6671 | 1.9102 | 2.581x | 26 | 0 | 1.943x |
| RTX 5080 | 52 | 5.2578 | 1.8117 | 2.854x | 52 | 0 | 2.016x |
| RTX 5090 | 65 | 5.9262 | 1.8585 | 2.979x | 65 | 0 | 2.148x |
| Combined | 210 | 5.5926 | 1.9692 | 2.746x | 210 | 0 | 1.830x |

The complete confirmation sweep spans 726 active shapes (3.5052 to 1.7723 us, 2.062x, 0 slower, minimum 1.032x).
