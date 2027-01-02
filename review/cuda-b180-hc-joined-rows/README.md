# keep a joined HC down row together on long prompts

## Problem and scope

The unfused HC mix may place the four injection values after its low-rank projection. Above two waves of tokens, a flat kernel divides each 64-bit index by the row size. The short-row implementation can avoid that division.

## Implementation

Use the existing one-block-per-token kernel beyond two waves when the rank fills at least eight warps and the entire row fits in 512 threads. No change to separate injection weights, ranks without an injection tail, or the fused or INT8 forms.

## Verification

Every output and its guard matched the existing GPU path byte for byte. The check covers every BF16 SiLU value and all FP32 injection values at ranks 192 through 512. Includes the first two token counts beyond the existing cutoff and calls up to 4113 tokens. Timed inputs are generated, with no downstream consumer. The primary table contains calls that change dispatch. Controls repeat the original kernel in both arms outside the guard. Use them to gauge timing noise.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 3.645 | 3.527 | 1.033× | 46/90 | 28 | 0.868× |
| RTX 3060 | 4.745 | 4.075 | 1.164× | 78/90 | 3 | 0.948× |
| RTX 3070 | 4.184 | 3.575 | 1.173× | 86/90 | 3 | 0.948× |
| RTX 3080 | 2.913 | 2.526 | 1.154× | 87/90 | 2 | 0.942× |
| RTX 3090 | 2.865 | 2.463 | 1.163× | 87/90 | 0 | 1.027× |
| RTX 4060 Ti | 3.129 | 2.744 | 1.141× | 89/90 | 0 | 1.047× |
| RTX 4070 Ti | 2.263 | 1.951 | 1.159× | 90/90 | 0 | 1.060× |
| RTX 4080S | 2.142 | 1.902 | 1.126× | 83/90 | 0 | 1.010× |
| RTX 4090 | 1.978 | 1.776 | 1.114× | 84/90 | 0 | 1.007× |
| RTX 5060 Ti | 2.949 | 2.697 | 1.093× | 62/90 | 3 | 0.963× |
| RTX 5070 Ti | 4.349 | 3.911 | 1.112× | 81/90 | 1 | 0.981× |
| RTX 5080 | 1.941 | 1.773 | 1.095× | 63/90 | 0 | 1.000× |
| RTX 5090 | 1.768 | 1.499 | 1.179× | 78/90 | 0 | 1.000× |
| All | 2.844 | 2.516 | 1.130× | 1014/1170 | 40 | 0.868× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 3.470 | 3.470 | 1.000× | 0/27 | 19 | 0.994× |
| RTX 3060 | 4.147 | 4.142 | 1.001× | 0/27 | 0 | 1.000× |
| RTX 3070 | 3.468 | 3.468 | 1.002× | 0/27 | 0 | 1.000× |
| RTX 3080 | 2.642 | 2.636 | 1.002× | 0/27 | 1 | 0.992× |
| RTX 3090 | 2.678 | 2.670 | 1.004× | 0/27 | 0 | 1.000× |
| RTX 4060 Ti | 2.802 | 2.800 | 1.000× | 0/27 | 1 | 0.998× |
| RTX 4070 Ti | 2.119 | 2.116 | 1.001× | 0/27 | 0 | 1.000× |
| RTX 4080S | 2.026 | 2.024 | 1.001× | 0/27 | 0 | 1.000× |
| RTX 4090 | 1.948 | 1.941 | 1.003× | 0/27 | 0 | 1.000× |
| RTX 5060 Ti | 2.634 | 2.634 | 1.000× | 0/27 | 12 | 0.996× |
| RTX 5070 Ti | 3.940 | 3.940 | 1.000× | 0/27 | 5 | 1.000× |
| RTX 5080 | 1.766 | 1.765 | 1.000× | 0/27 | 1 | 0.988× |
| RTX 5090 | 1.622 | 1.623 | 0.999× | 0/27 | 8 | 0.983× |
| All | 2.598 | 2.596 | 1.001× | 0/351 | 47 | 0.983× |

CUDA 12.8.93, isolated kernels from 4f786813b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

This only helps files that store the extra four rows in the Down projection on the unfused route. A rank-320 file with separate injection weights bypasses this operation. The initial 192-wide screen lost up to 12%, so short ranks retain the old cutoff. The standalone graph has no overlapping dependent.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 118813 11 > run-118813.csv
bash run.sh 86 778133 11 > run-778133.csv
bash run.sh 86 917721 11 > run-917721.csv
bash run.sh 86 982183 11 > run-982183.csv
```

For Turing pass 75 as the architecture. Case fields are rank and tokens. Read the lo rows. The same arm repeats the current implementation. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
