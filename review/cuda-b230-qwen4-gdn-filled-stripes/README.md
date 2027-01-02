# schedule long Qwen4 GDN fallback gates in whole head rows

## Problem and scope

In Qwen4 text execution a single projection or a segmented control projection without fusion calls qwen4_gdn_gating. The long flat path divides each output index by a dynamic number of heads to recover its input pair.

## Implementation

When at least 512 outputs per SM are available and the call exceeds 4096 values, map whole rows into a block of at most 256 threads. Use only 16–128 heads in complete eight-head groups. Keep the existing short route and irregular fallback. The softplus branch and both FP32 functions stay unchanged.

## Verification

Bytewise comparison of FP32 g and beta plus sentinels. The tests include extreme gate inputs, the existing short boundary, neighbors of the new cutoff, ragged token rows and unsupported head counts. Added a separate CPU FP64 reference test.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 5.049 | 4.722 | 1.069× | 105/172 | 10 | 0.985× |
| RTX 3070 | 4.289 | 3.987 | 1.076× | 120/165 | 4 | 0.984× |
| RTX 3080 | 3.697 | 3.469 | 1.065× | 106/153 | 3 | 0.964× |
| RTX 4060 Ti | 2.940 | 2.666 | 1.102× | 153/169 | 1 | 0.994× |
| RTX 4070 Ti | 2.387 | 2.209 | 1.081× | 131/157 | 0 | 1.013× |
| RTX 4090 | 2.251 | 2.163 | 1.042× | 31/134 | 0 | 1.000× |
| RTX 5070 Ti | 5.071 | 4.509 | 1.124× | 137/153 | 0 | 1.000× |
| RTX 5080 | 2.350 | 2.119 | 1.109× | 119/149 | 1 | 0.947× |
| RTX 5090 | 2.149 | 1.996 | 1.076× | 85/128 | 18 | 0.904× |
| All | 3.235 | 2.986 | 1.083× | 987/1380 | 37 | 0.904× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 1.731 | 1.729 | 1.000× | 0/97 | 5 | 0.986× |
| RTX 3070 | 1.726 | 1.726 | 1.000× | 0/105 | 8 | 0.987× |
| RTX 3080 | 1.907 | 1.906 | 1.000× | 0/116 | 12 | 0.987× |
| RTX 4060 Ti | 1.282 | 1.280 | 1.000× | 0/101 | 10 | 0.983× |
| RTX 4070 Ti | 1.205 | 1.204 | 1.000× | 0/112 | 3 | 0.982× |
| RTX 4090 | 1.332 | 1.333 | 1.000× | 0/131 | 5 | 0.970× |
| RTX 5070 Ti | 2.620 | 2.620 | 1.000× | 0/117 | 4 | 0.994× |
| RTX 5080 | 1.299 | 1.298 | 1.000× | 0/121 | 0 | 1.000× |
| RTX 5090 | 1.363 | 1.363 | 1.000× | 0/142 | 27 | 0.986× |
| All | 1.551 | 1.550 | 1.000× | 0/1042 | 74 | 0.970× |

CUDA 12.8.93, isolated kernels from 81784a18b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

The simpler alternative reuses the 128-thread path with a 256-thread budget. It scored 1.064× overall with a minimum 0.837×. The strip hoists the two per-head parameters and uses one common 64-bit index. Raw traces contain both experiments. The table covers only the proposed strip and the unchanged control. On RTX 4090 the isolated gain is below 5%.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 42481 13 > run-42481.csv
bash run.sh 86 45629 13 > run-45629.csv
```

Case fields are heads, tokens and SM count. Reuse is a rejected alternative. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
