# split the one-token Mamba2 state stripe on SM86

## Problem and scope

The one-step state scan launches just 128 blocks for H64 P64 B1. A large CTA can leave a partly populated wave of recurrent state accesses. Rotate the state address on every captured launch. The graph walks up to 128 distinct buffers before reuse (64 to over 128 MiB of active state). X, B, C and the coefficients stay hot. This tests state traffic, not a complete stack of layers.

## Implementation

Change only the launch geometry for the single-row N128 scan, BF16 or FP16 state, batch 1–4, SM86 and full 256-thread blocks. Four 64-thread CTAs replace each original block. The eight lanes per channel, slot indexing, shuffles, FMA order, trigger and wait all remain intact. The launch guard protects the grid Y limit. FP32, recorded dt, multi-token, replay, nonstandard block sizes and larger batches are unchanged.

## Verification

For every shape compare all output and state bytes, unused slot and guards after one launch from identical inputs. Also check every seventeenth channel against the host FP64 step, including the updated state and its projection. The new op test compares both state widths with FP32 in batches 1, 4 and 5. All controls force the alternate geometry outside dispatch.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 25.101 | 23.687 | 1.059× | 58/120 | 12 | 0.946× |
| RTX 3070 | 20.769 | 19.648 | 1.056× | 33/60 | 10 | 0.950× |
| RTX 3080 | 12.641 | 11.869 | 1.065× | 73/120 | 1 | 0.997× |
| All | 18.368 | 17.308 | 1.061× | 164/300 | 23 | 0.946× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 71.565 | 69.122 | 1.035× | 11/32 | 6 | 0.973× |
| RTX 3070 | 61.187 | 60.260 | 1.018× | 6/16 | 4 | 0.924× |
| RTX 3080 | 34.745 | 32.610 | 1.065× | 23/32 | 0 | 1.030× |
| RTX 4060 Ti | 31.382 | 31.167 | 1.007× | 0/152 | 53 | 0.979× |
| RTX 5080 | 10.696 | 10.540 | 1.015× | 26/228 | 93 | 0.977× |
| RTX 5090 | 7.498 | 7.333 | 1.023× | 29/152 | 47 | 0.956× |
| All | 15.730 | 15.446 | 1.018× | 95/612 | 203 | 0.924× |

CUDA 12.8.93, isolated kernels from 09c65fda6, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

Both data reuse patterns are reported. The rotating-state experiment was the constraint on the release scope. A packet permutation with cross-lane repair was rejected after losing over 3× on Ampere. Ada had strong warm-cache results, but little separation under churn. Other architectures remain controls.

Compiled the production unit for SM86 and SM120a and syntax-checked the changed C++ test. Isolated kernel evidence only. No full CTest or model throughput claim.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 1229 11 > run-1229.csv
bash run.sh 86 1607 7 > run-1607.csv
bash run.sh 86 72811 11 > run-72811.csv
```

Case fields are heads, head size, batch and state type (0 FP32, 1 BF16, 2 FP16). Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
