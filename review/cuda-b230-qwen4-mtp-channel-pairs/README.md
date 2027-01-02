# pair Qwen4 MTP channels without changing the reduction tree

## Problem and scope

A four-stream draft step normalizes four hidden rows and repeats one embedding. The generic pack rereads the embedding and recomputes its RMS for each stream. Even the specialized five-block path uses 256 scalar threads and a second block barrier.

## Implementation

Use one embedding block and four hidden blocks. Each of 128 threads owns two BF16 channels and distinct FP32 sums. A 16-lane XOR tree plus the low/high addition reproduces the original warp order. Every warp combines the eight shared partials locally. Require aligned, disjoint output and even H=1024..4096. Keep the two-copy path on its original short grids and all remaining fallbacks.

## Verification

CUDA output and both guards checked bytewise against the actual dispatched kernel. Odd H and short splits are controls. The FP64-reference test adds packet tails, bucket boundaries and fallback widths.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 12.500 | 7.046 | 1.774× | 161/168 | 1 | 0.992× |
| RTX 3070 | 10.247 | 5.668 | 1.808× | 163/166 | 0 | 1.018× |
| RTX 3080 | 8.879 | 4.613 | 1.924× | 172/175 | 1 | 0.998× |
| RTX 4060 Ti | 7.118 | 3.612 | 1.970× | 172/177 | 3 | 0.971× |
| RTX 4070 Ti | 6.122 | 3.091 | 1.980× | 174/175 | 1 | 0.947× |
| RTX 4090 | 5.565 | 2.710 | 2.053× | 170/173 | 0 | 1.006× |
| RTX 5070 Ti | 13.369 | 5.590 | 2.392× | 175/175 | 0 | 1.345× |
| RTX 5080 | 6.303 | 2.635 | 2.391× | 175/175 | 0 | 1.333× |
| RTX 5090 | 6.339 | 2.581 | 2.456× | 171/171 | 0 | 1.232× |
| All | 8.064 | 3.893 | 2.071× | 1533/1555 | 6 | 0.947× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 3.143 | 3.139 | 1.003× | 0/10 | 1 | 0.996× |
| RTX 3070 | 2.661 | 2.651 | 1.003× | 0/12 | 1 | 0.993× |
| RTX 3080 | 2.647 | 2.640 | 1.001× | 0/14 | 2 | 0.994× |
| RTX 4060 Ti | 2.097 | 2.098 | 1.001× | 0/12 | 0 | 1.000× |
| RTX 4070 Ti | 1.973 | 1.974 | 0.999× | 0/14 | 2 | 0.993× |
| RTX 4090 | 2.014 | 2.009 | 1.002× | 0/16 | 0 | 1.000× |
| RTX 5070 Ti | 4.762 | 4.762 | 1.000× | 0/14 | 0 | 1.000× |
| RTX 5080 | 2.356 | 2.356 | 1.000× | 0/14 | 0 | 1.000× |
| RTX 5090 | 2.476 | 2.475 | 1.000× | 0/18 | 5 | 1.000× |
| All | 2.561 | 2.558 | 1.001× | 0/124 | 11 | 0.993× |

CUDA 12.8.93, isolated kernels from 81784a18b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

Baseline split. On the existing specialized H=2048/2560 rows up to 256 tokens, 142 changed cells give 1.243× geometric mean. The other 1413 changed cells use the generic four-block pack today and give 2.180×. The first screen lost on short grids that already split the embedding across two CTAs, so this version retains that exact path. Only the MTP pack is timed here. The harness also contains a separate GDN experiment, excluded in its entirety.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 11239 11 > run-11239.csv
bash run.sh 86 63219 11 > run-63219.csv
```

Case fields are hidden channels, tokens and SM count. Four streams. Independent confirmation seeds 11239 and 63219. Only lanes changes production. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
