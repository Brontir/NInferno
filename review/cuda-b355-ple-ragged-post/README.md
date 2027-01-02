# Advance Qwen4 joint PLE histories in three independent dilation chains

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width is the widest prompt. batch counts clients, heads is the hidden width and arg is the total packed column count. Bit 0 of kind marks tightly packed key and value rows, bit 1 a skewed frame, bit 2 a counterfactual reference issuing the pending long sweep from nine tokens onward. The latter is not selected by the actual dispatch until 128 tokens and is excluded from production ratios. Forcing it wins five of the 24 RTX 3060 controls against this change, so the results do not establish supremacy over every possible serial threshold. All rows use in-place residuals, as in the actual caller. Timing replays repeated calls on the same buffers after checking each path from identical initial data. No weight-walk companion occupies SMs during timing.

The baseline dispatch uses the existing cooperative grid with full device capacity, including the pending single-row specialization, fixed chunk and gate-reuse branches. Compare every residual bit and all nine retained planes to that baseline. Independently compute RMS, dot products, signed gate, dilated convolution, residual and history in FP64 on the CPU. Require absolute error below 0.0007 in addition to the bitwise checks. Include short, long and skewed segments, nonzero histories, shuffled placements, packed and padded key/value views. An integrated regression compares one multi-client invocation to four serial calls. The text dispatch passed MSVC syntax checks.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w42f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 40 | 127.3664 | 56.9152 | 2.078x | 40 | 0 | 1.683x |
| screen | RTX 4060 Ti | 40 | 85.0272 | 24.5520 | 2.829x | 40 | 0 | 1.327x |
| screen | RTX 5080 | 40 | 65.8624 | 11.3744 | 4.766x | 40 | 0 | 2.847x |
| screen | RTX 5090 | 40 | 61.1072 | 9.3360 | 5.670x | 40 | 0 | 2.865x |
| confirm | RTX 3060 | 128 | 122.7568 | 59.7504 | 2.068x | 128 | 0 | 1.636x |
| confirm | RTX 4060 Ti | 128 | 80.7904 | 26.6064 | 2.861x | 128 | 0 | 1.313x |
| confirm | RTX 5080 | 128 | 64.6320 | 11.8304 | 4.665x | 128 | 0 | 2.952x |
| confirm | RTX 5090 | 128 | 60.0296 | 9.5392 | 5.460x | 128 | 0 | 2.880x |

Of 672 target cases, 672 gained at least 5% and 0 measured slower. The worst paired ratio was 1.313x. The 144 control cases reached 1.634x overall with 7 slower, worst 0.965x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355040, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355040, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355040, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355040, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355041, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355041, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355041, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355041, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Short clients through 32 columns

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 80 | 68.6992 | 32.8880 | 2.178x | 80 | 0 | 1.636x |
| RTX 4060 Ti | 80 | 46.0160 | 13.9648 | 3.138x | 80 | 0 | 2.098x |
| RTX 5080 | 80 | 40.7328 | 7.0176 | 5.326x | 80 | 0 | 2.952x |
| RTX 5090 | 80 | 39.3264 | 6.4320 | 5.837x | 80 | 0 | 2.880x |
| Combined | 320 | 46.9408 | 10.6976 | 3.818x | 320 | 0 | 1.636x |

The complete confirmation sweep spans 512 active shapes (74.9056 to 20.2000 us, 3.503x, 0 slower, minimum 1.313x).

## Counterfactual serial long sweep

Confirmation only. For each shape, force the two-kernel long sweep per prompt where it can read the entire tail (at least nine tokens). Retain the cooperative path for a shorter prompt. This is a separate sensitivity check.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 24 | 108.2800 | 92.3312 | 1.095x | 15 | 5 | 0.965x |
| RTX 4060 Ti | 24 | 66.4320 | 40.6464 | 1.443x | 24 | 0 | 1.076x |
| RTX 5080 | 24 | 40.1536 | 17.4896 | 1.874x | 24 | 0 | 1.212x |
| RTX 5090 | 24 | 35.0864 | 11.8432 | 2.215x | 24 | 0 | 1.204x |
| Combined | 96 | 50.9864 | 33.8472 | 1.600x | 87 | 5 | 0.965x |
