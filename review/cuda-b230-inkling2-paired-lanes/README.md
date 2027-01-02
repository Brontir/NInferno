# keep two scalar lanes per Inkling 2 norm thread

## Problem and scope

Inkling 2 builds a pair of normalized inputs for the last controller in src/models/inkling2/pass.cu. The resident kernel keeps one FP32 accumulator per lane and reads adjacent BF16 values with separate lanes.

## Implementation

Pair adjacent BF16 values on the even aligned resident path, widths 1024 through 4096. Two independent sums preserve both original scalar lanes. XOR distances 8, 4, 2 and 1 followed by an add reproduce 16, 8, 4, 2 and 1. Add the eight warp totals in index order as before. Keep the 2304-wide short kernel for up to eight tokens. The separate triplet code is unchanged.

## Verification

Compared every output byte and both guard regions against the old CUDA kernel at 1024–4096 channels and 1–1024 tokens. The activation grid includes non-power-of-two widths and cases near SM-dependent thresholds. Control rows run the old kernel twice, including odd or offset cases. Added FP64-reference test inputs to test_inkling2.cpp. The table covers all active operator calls, including ones a fused caller can bypass.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 2.699 | 2.318 | 1.164× | 156/177 | 6 | 0.982× |
| RTX 3080 | 2.432 | 2.138 | 1.137× | 157/177 | 2 | 0.968× |
| RTX 4060 Ti | 2.004 | 1.711 | 1.172× | 166/177 | 3 | 0.928× |
| RTX 5080 | 1.664 | 1.500 | 1.110× | 151/177 | 0 | 1.000× |
| RTX 5090 | 1.612 | 1.475 | 1.093× | 142/177 | 4 | 0.999× |
| All | 2.039 | 1.797 | 1.135× | 772/885 | 15 | 0.928× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 2.145 | 2.141 | 1.001× | 0/26 | 2 | 0.997× |
| RTX 3080 | 1.980 | 1.979 | 1.001× | 0/26 | 2 | 0.996× |
| RTX 4060 Ti | 1.666 | 1.664 | 1.000× | 0/26 | 1 | 0.998× |
| RTX 5080 | 1.483 | 1.485 | 0.999× | 0/26 | 10 | 0.992× |
| RTX 5090 | 1.385 | 1.386 | 1.000× | 0/26 | 3 | 1.000× |
| All | 1.708 | 1.707 | 1.000× | 0/130 | 18 | 0.992× |

CUDA 12.8.93, isolated kernels from 81784a18b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

At H=2304 above eight tokens the active subset measured 1.192× across 80 cases, minimum 1.001×. The table includes boundary losses. This is a kernel result, with no estimate of hit frequency.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 67239 11 > run-67239.csv
```

Case fields are width, tokens, input offset in elements and SM count. Select pair in the output. The same arm is a fallback control. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
