# spread Qwen4 slot copies over idle SMs

## Problem and scope

The PLE slot path moves a ten-plane FP32 state including the auxiliary row, optionally keeps it for verification, then restores it on rollback. At 81920 words the fixed 16-CTA grid needs five iterations per lane. One sequence leaves even a small GPU underfilled. See text.cpp in the Qwen execution path, including the keep and return calls.

## Implementation

Give each lane one float4 while 16 stripes per sequence would give fewer than two CTAs per SM. Keep the existing strided kernels for all launches and the fixed grid for busy, short and unusually large slots. Bound the launch arithmetic before narrowing to the grid type. No CPU readback of device slot ids. No change to source ownership, token transfer, alias rules or stream ordering.

## Verification

Eleven randomized pairs per case after a separate grid screen. Every byte of every slot, kept copy, guard and token is compared to an independent host result, including self moves. The test matrix spans 1 to 24 sequences, a 16384-word control, full and partial stripe ends, move alone, move with retained history and return. Controls use the same fixed grid twice. The repository test adds rollback to different destinations, a self copy, and a partial last stripe.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 3.250 | 2.691 | 1.208× | 86/100 | 7 | 0.923× |
| RTX 3080 | 3.726 | 3.066 | 1.215× | 98/120 | 8 | 0.926× |
| RTX 3090 | 3.454 | 2.758 | 1.253× | 107/120 | 5 | 0.918× |
| RTX 4090 | 2.607 | 2.187 | 1.192× | 107/140 | 7 | 0.857× |
| RTX 5080 | 2.485 | 1.971 | 1.261× | 99/120 | 3 | 0.889× |
| RTX 5090 | 2.698 | 2.076 | 1.300× | 135/160 | 7 | 0.889× |
| All | 2.967 | 2.393 | 1.240× | 632/760 | 37 | 0.857× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 10.397 | 10.397 | 1.000× | 0/125 | 29 | 0.979× |
| RTX 3080 | 7.474 | 7.468 | 1.001× | 0/105 | 18 | 0.989× |
| RTX 3090 | 6.788 | 6.787 | 1.000× | 0/105 | 14 | 0.992× |
| RTX 4090 | 2.936 | 2.933 | 1.001× | 0/85 | 5 | 0.979× |
| RTX 5080 | 3.296 | 3.297 | 1.000× | 0/105 | 1 | 0.989× |
| RTX 5090 | 2.281 | 2.281 | 1.001× | 0/65 | 9 | 0.975× |
| All | 5.224 | 5.222 | 1.000× | 0/590 | 76 | 0.975× |

CUDA 12.8.93, isolated kernels from 4f786813b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

Move alone 1.249x, move plus keep 1.217x, return 1.271x. A single same-slot move without keep exits immediately. Extra empty blocks cost up to 14.3% in speed in that regime. Those no-ops count against the primary result. Host dispatch and a full decode step are outside these numbers.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 12345 11 > run-12345.csv
```

Case is B, FP32 words per slot, operation (0 move / 1 move and keep / 2 return), self flag (every other item). Stock uses 16 stripes. Same is an unchanged launch. Full uses ceil(words/1024) stripes. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
