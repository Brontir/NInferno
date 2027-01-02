# publish masked draft metadata independently of the anchor gather

## Problem and scope

DFlash and DFlash2 prepare masked embedding rows and their token metadata in the same grid. The position and validity stores wait on a lookup even though they need no embedding values.

## Implementation

Reserve the first x block in each group. Only the first group emits the metadata for all columns. Dense BF16 lanes also reuse a mask vector across four adjacent columns, matching the quantized layout. The fallback stays available for unsupported alignment.

## Verification

An independent CPU decoder compared every BF16 output, token ID, position and valid count, with sentinel checks. Main sweep covers BF16, Q6, Q8 and E4M3, hidden sizes 2048, 3072 and 5120, widths 4, 5, 9, 12 and 16, batch 1, 4 and 8, both full and clipped. Width one and additional boundary shapes are controls.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 1.562 | 1.455 | 1.074× | 920/1440 | 243 | 0.870× |
| RTX 3080 | 1.565 | 1.405 | 1.114× | 612/720 | 11 | 0.956× |
| RTX 4060 Ti | 1.208 | 1.073 | 1.126× | 1335/1440 | 31 | 0.948× |
| RTX 4080S | 1.151 | 1.006 | 1.144× | 706/720 | 3 | 0.977× |
| RTX 4090 | 1.168 | 1.052 | 1.110× | 682/720 | 4 | 0.984× |
| RTX 5060 Ti | 1.162 | 1.039 | 1.118× | 645/720 | 30 | 0.948× |
| RTX 5070 Ti | 2.214 | 1.985 | 1.115× | 660/720 | 20 | 0.922× |
| RTX 5080 | 1.119 | 0.989 | 1.131× | 704/720 | 1 | 0.966× |
| RTX 5090 | 1.255 | 1.120 | 1.120× | 710/720 | 2 | 0.949× |
| All | 1.350 | 1.212 | 1.114× | 6974/7920 | 345 | 0.870× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 1.337 | 1.211 | 1.104× | 328/368 | 1 | 0.993× |
| RTX 3080 | 1.456 | 1.313 | 1.109× | 165/184 | 0 | 1.004× |
| RTX 4060 Ti | 1.068 | 0.950 | 1.124× | 368/368 | 0 | 1.062× |
| RTX 4080S | 1.089 | 0.956 | 1.138× | 184/184 | 0 | 1.085× |
| RTX 4090 | 1.101 | 0.986 | 1.116× | 184/184 | 0 | 1.063× |
| RTX 5060 Ti | 1.059 | 0.931 | 1.138× | 179/184 | 0 | 1.012× |
| RTX 5070 Ti | 2.111 | 1.872 | 1.128× | 184/184 | 0 | 1.075× |
| RTX 5080 | 1.078 | 0.950 | 1.135× | 184/184 | 0 | 1.080× |
| RTX 5090 | 1.241 | 1.102 | 1.126× | 184/184 | 0 | 1.052× |
| All | 1.240 | 1.105 | 1.122× | 1960/2024 | 1 | 0.993× |

CUDA 12.8.93, isolated kernels from 4f786813b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

Reuse alone did not clear the multi-GPU threshold in screening. Cycling 16 addresses varies locality without guaranteeing cold cache. The extra CTA can cost more than it saves on individual shapes. The controls and slow cases are retained.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 260037 9 > run-260037.csv
bash run.sh 86 782691 9 > run-782691.csv
```

Case fields are format (0 BF16, 1 Q6, 2 Q8, 3 FP8), hidden size, width, batch, full flag and address rotation. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
