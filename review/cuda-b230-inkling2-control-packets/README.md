# load Inkling 2 control channels in pairs on busy grids

## Problem and scope

Inkling 2 can fall back to a rounded controller update followed by a separate norm. For a single aligned 2304-wide input this happens below two tokens per SM. A successful fused update bypasses this change completely. Four BF16 input arrays and one output share the same index.

## Implementation

Use one BF16 pair per thread on aligned even calls. Keep the scalar tanhf expression and the FP32 evaluation order in each component. The 256-value block now uses 128 threads. Keep the scalar launch for less than eight blocks per SM, where halving parallelism hurt in the screen. The geometry is independent of SKU and model name.

## Verification

Compared every output byte and both guard regions against the old CUDA kernel at 1024–4096 channels and 1–1024 tokens. The activation grid includes non-power-of-two widths and cases near SM-dependent thresholds. Control rows run the old kernel twice, including odd or offset cases. Added FP64-reference test inputs to test_inkling2.cpp. The table covers all active operator calls, including ones a fused caller can bypass.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 5.087 | 4.643 | 1.096× | 65/96 | 13 | 0.993× |
| RTX 3080 | 4.518 | 4.173 | 1.082× | 61/87 | 0 | 1.000× |
| RTX 4060 Ti | 3.256 | 2.720 | 1.198× | 99/100 | 1 | 0.999× |
| RTX 5080 | 2.345 | 1.953 | 1.201× | 75/82 | 0 | 1.023× |
| RTX 5090 | 2.363 | 2.233 | 1.058× | 26/63 | 5 | 0.999× |
| All | 3.446 | 3.050 | 1.130× | 326/428 | 19 | 0.993× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 1.268 | 1.266 | 1.001× | 0/107 | 6 | 0.996× |
| RTX 3080 | 1.322 | 1.320 | 1.001× | 0/116 | 5 | 0.993× |
| RTX 4060 Ti | 1.066 | 1.066 | 1.000× | 0/103 | 10 | 0.994× |
| RTX 5080 | 0.909 | 0.909 | 1.000× | 0/121 | 24 | 0.991× |
| RTX 5090 | 0.956 | 0.956 | 1.000× | 0/140 | 26 | 0.971× |
| All | 1.082 | 1.082 | 1.000× | 0/587 | 71 | 0.971× |

CUDA 12.8.93, isolated kernels from 81784a18b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

At H=2304 below two tokens per SM the active subset measured 1.109× across 33 cases, minimum 0.999×. The table includes boundary losses. This is a kernel result, with no estimate of hit frequency.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 67239 11 > run-67239.csv
```

Case fields are width, tokens, input offset in elements and SM count. Select ctl in the output. The same arm is a fallback control. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
