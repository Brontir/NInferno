# split the one-token Mamba2 state stripe on SM86

## Problem and scope

The one-step state scan launches just 128 blocks for H64 P64 B1. A large CTA can leave a partly populated wave of recurrent state accesses. Reuse the same state on each graph node. This favors cache residency. The FP32 cases in the controls measure a hypothetical change, not proposed for release.

## Implementation

Change only the launch geometry for the single-row N128 scan, BF16 or FP16 state, batch 1–4, SM86 and full 256-thread blocks. Four 64-thread CTAs replace each original block. The eight lanes per channel, slot indexing, shuffles, FMA order, trigger and wait all remain intact. The launch guard protects the grid Y limit. FP32, recorded dt, multi-token, replay, nonstandard block sizes and larger batches are unchanged.

## Verification

For every shape compare all output and state bytes, unused slot and guards after one launch from identical inputs. Also check every seventeenth channel against the host FP64 step, including the updated state and its projection. The new op test compares both state widths with FP32 in batches 1, 4 and 5. All controls force the alternate geometry outside dispatch.

### Rotating state

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 25.101 | 23.687 | 1.059× | 58/120 | 12 | 0.946× |
| RTX 3070 | 20.769 | 19.648 | 1.056× | 33/60 | 10 | 0.950× |
| RTX 3080 | 12.641 | 11.869 | 1.065× | 73/120 | 1 | 0.997× |
| All | 18.368 | 17.308 | 1.061× | 164/300 | 23 | 0.946× |

Use the separate rotate/ kit for this run. Each node advances to a distinct state slab before the graph wraps around. Up to 128 slabs are used (at least 64 MiB total). Dynamic state is on the critical path while x, dt and gains stay shared. Some cases are slower. The speedup for repeatedly reused state should not be extrapolated to all decoder calls.

### Reused state

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 22.554 | 20.369 | 1.108× | 91/176 | 13 | 0.971× |
| RTX 3070 | 16.041 | 13.770 | 1.165× | 123/176 | 7 | 0.954× |
| RTX 3080 | 11.923 | 10.245 | 1.164× | 150/176 | 2 | 0.984× |
| All | 16.278 | 14.217 | 1.145× | 364/528 | 22 | 0.954× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 47.351 | 47.417 | 0.999× | 9/139 | 92 | 0.888× |
| RTX 3070 | 34.002 | 33.749 | 1.007× | 20/139 | 70 | 0.885× |
| RTX 3080 | 21.234 | 21.113 | 1.006× | 27/139 | 59 | 0.830× |
| RTX 4060 Ti | 15.450 | 12.933 | 1.195× | 214/315 | 11 | 0.966× |
| RTX 4070 Ti | 10.735 | 9.439 | 1.137× | 211/315 | 63 | 0.940× |
| RTX 5080 | 7.720 | 7.341 | 1.052× | 163/315 | 26 | 0.916× |
| RTX 5090 | 6.333 | 5.996 | 1.056× | 165/315 | 31 | 0.965× |
| All | 12.883 | 11.914 | 1.081× | 809/1677 | 352 | 0.830× |

CUDA 12.8.93, isolated kernels from 09c65fda6, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

Both data reuse patterns are reported. The rotating-state experiment was the constraint on the release scope. A packet permutation with cross-lane repair was rejected after losing over 3× on Ampere. Ada had strong warm-cache results, but little separation under churn. Other architectures remain controls.

Compiled the production unit for SM86 and SM120a and syntax-checked the changed C++ test. Isolated kernel evidence only. No full CTest or model throughput claim.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 16301 9 > run-16301.csv
bash run.sh 86 79063 11 > run-79063.csv
```

Case fields are heads, head size, batch and state type (0 FP32, 1 BF16, 2 FP16). Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
