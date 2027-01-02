# publish equal-head GDN control packets from four warps

## Problem and scope

Mistral 5 Nano expands GDP into Gated DeltaNet with equal Q/K and value head counts. On a populated prefill grid the preparation stage assigns eight warps per tile even though only two compute the scores and one performs forward substitution.

## Implementation

Have four warps stage two stripes each. Write the prefix, suffix, padding and Q.K tile directly to their own packet fields. Only warp zero produces and consumes the shared lower triangle. A warp fence separates those steps. The other warps publish the Q/K workspace. Retain the block-wide fence after staging, existing MMA order, normalization, partial-chunk padding and workspace ABI. Limit the change to SM80+ with one value head per Q/K and more than two blocks per SM. All grouped paths and smaller grids retain the original dispatch.

## Verification

Compare the complete Q/K and control packet buffers byte for byte, including padding. Check guards, solve diagonal, triangular structure and finite solve values on the host. Include normalized and raw inputs, 8 to 64 heads, 15 to 4095 tokens. The controls deliberately run the alternative below the dispatch threshold to quantify the reason for the guard. Added a nonzero equal-head prefill case and two state-decay cases to the repository oracle tests.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 39.737 | 36.953 | 1.075× | 59/136 | 4 | 0.986× |
| RTX 3080 | 23.494 | 21.743 | 1.081× | 104/240 | 4 | 0.993× |
| RTX 4060 Ti | 20.030 | 18.462 | 1.085× | 165/264 | 11 | 0.989× |
| RTX 4070 Ti | 13.639 | 12.421 | 1.098× | 88/122 | 13 | 0.958× |
| RTX 5080 | 10.961 | 9.297 | 1.179× | 196/228 | 8 | 0.994× |
| RTX 5090 | 9.453 | 8.301 | 1.139× | 150/176 | 0 | 1.000× |
| All | 17.091 | 15.395 | 1.110× | 762/1166 | 40 | 0.958× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 3.163 | 3.203 | 0.988× | 0/18 | 13 | 0.954× |
| RTX 3080 | 3.275 | 3.326 | 0.985× | 2/68 | 55 | 0.948× |
| RTX 4060 Ti | 2.470 | 2.636 | 0.937× | 0/44 | 42 | 0.893× |
| RTX 4070 Ti | 2.394 | 2.563 | 0.934× | 0/32 | 31 | 0.887× |
| RTX 5080 | 2.423 | 2.492 | 0.972× | 15/80 | 52 | 0.891× |
| RTX 5090 | 2.651 | 2.725 | 0.973× | 14/132 | 89 | 0.892× |
| All | 2.680 | 2.768 | 0.968× | 31/374 | 282 | 0.887× |

CUDA 12.8.93, isolated kernels from 09c65fda6, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

A parallel row solve lost time in the first screen. Keeping the original serial arithmetic and eliminating a cross-warp handoff was more effective. Cases well above the minimum grid can saturate bandwidth, leaving little separation. Only the preparation kernel is timed, excluding recurrence.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 86191 9 > run-86191.csv
bash run.sh 86 97 11 > run-97.csv
```

Fields are Q/K heads, group, tokens and normalize. SM counts for the activation check are {'3060': 28, '3080': 68, '4060_Ti': 34, '5080': 84, '5090': 170, '4070_Ti': 60}. The control rows are counterfactual timings. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
