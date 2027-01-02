# reuse the SiLU product through large Mamba2 gated norms

## Problem and scope

Nemotron-H passes the inner width divided by the state group count to mamba2_gated_norm. Above 1024 features the CTA path recomputes y times SiLU(z) after the reduction. Models with smaller groups bypass this change.

## Implementation

Keep six, eight or twelve FP32 products per thread and reuse them after the unchanged 256-thread reduction. Retain the intermediate BF16 rounding and weight multiplication. Only the range 1025 through 3072 changes. The compact warp path and unbounded fallback remain available.

## Verification

Compared output bytes and guard against the previous CTA kernel with 1, 2, 4 and 8 groups, 1 to 512 tokens, all three unroll bounds, odd widths and both contiguous and padded gate strides. Added FP64-reference test inputs including the first fallback above 3072.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 13.060 | 9.920 | 1.316× | 1152/1152 | 0 | 1.108× |
| RTX 3070 | 10.878 | 8.146 | 1.335× | 576/576 | 0 | 1.076× |
| RTX 3080 | 9.167 | 6.898 | 1.329× | 576/576 | 0 | 1.126× |
| RTX 4060 Ti | 8.130 | 5.837 | 1.393× | 554/576 | 11 | 0.974× |
| RTX 5080 | 6.408 | 4.495 | 1.426× | 1151/1152 | 0 | 1.040× |
| RTX 5090 | 5.433 | 3.931 | 1.382× | 1152/1152 | 0 | 1.117× |
| All | 8.200 | 6.000 | 1.367× | 5161/5184 | 11 | 0.974× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 26.361 | 26.341 | 1.000× | 0/96 | 21 | 0.997× |
| RTX 3070 | 21.472 | 21.474 | 1.000× | 0/48 | 9 | 0.997× |
| RTX 3080 | 17.509 | 17.519 | 1.000× | 0/48 | 11 | 0.993× |
| RTX 4060 Ti | 16.086 | 16.083 | 1.000× | 0/48 | 12 | 0.996× |
| RTX 5080 | 11.056 | 11.057 | 1.000× | 0/96 | 11 | 0.996× |
| RTX 5090 | 9.269 | 9.265 | 1.000× | 0/96 | 9 | 0.995× |
| All | 15.232 | 15.229 | 1.000× | 0/432 | 73 | 0.993× |

CUDA 12.8.93, isolated kernels from 81784a18b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

An earlier version retained up to sixteen products. The RTX 3070 slowed to 0.851× at width 3073 with one group and 257 tokens. This version keeps the old CTA above 3072 on every device. Controls above this cutoff use the original kernel in both arms. Per-run cells include repeat board classes. The distribution of large group widths in serving traffic is unknown.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 34721 11 > run-34721.csv
```

Case fields are width, groups, tokens and extra gate stride. Select large. For the rejected screen use screen/main.cu and seed 47254 with 9 pairs. Filter on large. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
