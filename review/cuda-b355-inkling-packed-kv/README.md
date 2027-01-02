# Filter ragged Inkling prefill keys and values in one register grid

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width is the maximum client length. batch counts clients, heads is the KV geometry and arg is the ring length. Bit 0 of kind marks dynamic taps, bit 1 enables the candidate and bit 2 signals skewed lengths. The contiguous subset uses the native 6656-channel history stride and remaining cases add padding. A device copy restores inputs before each timed interval and is excluded from that interval. Both filters then run the same number of in-place repetitions inside the captured graph. Earlier sweeps tested two-client support, other tile widths and full-frame shared staging. See explore for their regressions.

Compare against the current strip or channel path and include the proposed #2954 neighbor dispatch whenever that is the stronger available baseline. Cross-check all filtered values bitwise. Model every written history sample on the host including reversed slots, padding and untouched ring cells. Check selected channels at every token by double-precision FIR sums for both tap modes. Exercise groups of two and three, skewed and long frames as controls. The engine fixture also rejects an incomplete group. Both production CUDA translation units compiled for SM89.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w35f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 96 | 18.3808 | 4.7104 | 3.775x | 96 | 0 | 2.127x |
| screen | RTX 4060 Ti | 96 | 15.3600 | 5.1864 | 3.022x | 96 | 0 | 1.960x |
| screen | RTX 4070 Ti | 96 | 15.4760 | 4.2992 | 3.469x | 96 | 0 | 1.118x |
| screen | RTX 5080 | 96 | 13.3120 | 3.2768 | 3.890x | 96 | 0 | 1.833x |
| screen | RTX 5090 | 96 | 13.8296 | 3.4816 | 4.167x | 96 | 0 | 1.672x |
| confirm | RTX 3080 | 210 | 20.0192 | 5.3504 | 3.697x | 210 | 0 | 2.031x |
| confirm | RTX 4060 Ti | 210 | 17.6640 | 5.6320 | 3.062x | 210 | 0 | 1.818x |
| confirm | RTX 4070 Ti | 210 | 16.9984 | 4.6080 | 3.500x | 210 | 0 | 1.190x |
| confirm | RTX 5080 | 210 | 14.3360 | 3.6864 | 3.818x | 210 | 0 | 1.833x |
| confirm | RTX 5090 | 210 | 14.8560 | 3.5840 | 4.224x | 210 | 0 | 1.688x |

Of 1530 target cases, 1530 gained at least 5% and 0 measured slower. The worst paired ratio was 1.118x. The 730 control cases reached 1.001x overall with 154 slower, worst 0.922x.

- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355033, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355033, samples=7
- screen-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=355033, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355033, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355033, samples=7
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355034, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355034, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=355034, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355034, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=355034, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Static sliding visits

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 105 | 22.7840 | 4.3520 | 4.940x | 105 | 0 | 2.727x |
| RTX 4060 Ti | 105 | 17.7152 | 4.4960 | 3.691x | 105 | 0 | 2.263x |
| RTX 4070 Ti | 105 | 18.1760 | 4.0960 | 4.325x | 105 | 0 | 1.190x |
| RTX 5080 | 105 | 16.3840 | 3.0720 | 5.081x | 105 | 0 | 2.750x |
| RTX 5090 | 105 | 17.1680 | 2.6624 | 5.497x | 105 | 0 | 2.822x |
| Combined | 525 | 18.1760 | 3.8400 | 4.662x | 525 | 0 | 1.190x |

The complete confirmation sweep spans 1050 active shapes (16.8352 to 4.3008 us, 3.640x, 0 slower, minimum 1.190x).

## Dynamic full visits

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 105 | 17.6640 | 6.0416 | 2.767x | 105 | 0 | 2.031x |
| RTX 4060 Ti | 105 | 17.6128 | 6.3488 | 2.541x | 105 | 0 | 1.818x |
| RTX 4070 Ti | 105 | 15.6160 | 6.0416 | 2.833x | 105 | 0 | 1.298x |
| RTX 5080 | 105 | 12.2880 | 4.0960 | 2.869x | 105 | 0 | 1.833x |
| RTX 5090 | 105 | 12.8160 | 3.6800 | 3.246x | 105 | 0 | 1.688x |
| Combined | 525 | 15.3600 | 5.0784 | 2.842x | 525 | 0 | 1.298x |

The complete confirmation sweep spans 1050 active shapes (16.8352 to 4.3008 us, 3.640x, 0 slower, minimum 1.190x).

On a control both graph arms call the same per-prompt paired filter. The worst 0.922x control is timing variation on unchanged code. At widths over 128 these controls represent the unfused filter route only. A single-piece direct BF16 cache append that already bypasses this filter remains outside the new dispatch and outside all claimed wins.
