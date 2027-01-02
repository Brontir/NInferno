# use the Qwen4 chain commit while the state window fits in L2

## Problem and scope

The current dispatch stops using its specialized nine-plane commit above 32768 channel-sequences, even for an implicit chain. Larger chain verification then pays the general parent walk. A 5-sequence batch with 8192 channels needs 3.125 MiB at ten planes each way, well within many last-level caches.

## Implementation

Reuse the existing nine-warp kernel on aligned chains if two padded windows fit L2. Compare in elements to avoid overflow. No new kernel, no claim of actual cache residency. The previous small path is unchanged. The parent-aware path still handles trees, insufficient alignment and larger or unknown capacity beyond the original cutoff.

## Verification

Seed 234191 and 11 paired repeats. Random FP32 bit patterns, a full host reference for all state and token words and unchanged padding. Test first, final, intermediate and rejected tips, null history and one or two tokens, 2 to 24 sequences and 8192 through 12288 channels. Repository tests cover five and eight sequences, trees and a continuation after commit. Controls replay the unchanged dispatch twice.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 3.180 | 2.608 | 1.219× | 144/144 | 0 | 1.086× |
| RTX 4060 Ti | 5.526 | 4.954 | 1.116× | 378/378 | 0 | 1.053× |
| RTX 4090 | 3.349 | 2.994 | 1.119× | 363/378 | 0 | 1.000× |
| RTX 5070 Ti | 8.015 | 6.423 | 1.248× | 378/378 | 0 | 1.101× |
| RTX 5090 | 3.118 | 2.434 | 1.281× | 378/378 | 0 | 1.055× |
| All | 4.488 | 3.768 | 1.191× | 1641/1656 | 0 | 1.000× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 6.127 | 6.124 | 1.000× | 0/342 | 63 | 0.988× |
| RTX 4060 Ti | 1.998 | 1.997 | 1.000× | 0/108 | 11 | 0.992× |
| RTX 4090 | 1.572 | 1.570 | 1.001× | 0/108 | 3 | 0.991× |
| RTX 5070 Ti | 2.943 | 2.943 | 1.000× | 0/108 | 19 | 0.972× |
| RTX 5090 | 1.339 | 1.338 | 1.000× | 0/108 | 21 | 0.978× |
| All | 3.164 | 3.163 | 1.000× | 0/774 | 117 | 0.972× |

CUDA 12.8.93, isolated kernels from 4f786813b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

A new schedule with early token loads was also evaluated. It helps on some Ampere and Ada cases and loses to the existing chain kernel on both Blackwell boards. The simpler dispatch won the engineering tradeoff. The extra arm remains in the raw logs. The L2 bound protects streaming cases where the unrestricted screen lost on the RTX 3060. These measurements cover the commit operation only.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 234191 11 > run-234191.csv
```

Case is B, channels, number of rows, history entries, tip mode (0 first, 1 last, 2 mixed). The existing arm applies the short chain kernel in the added range, t9 also hoists token reads. Same is unchanged dispatch. Stock always chooses the original production path. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
