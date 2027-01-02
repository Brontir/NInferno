# spread underfilled HC gate mixes over scalar lanes

## Problem and scope

The unfused hyper-connection mix is used for ranks such as 320 on Qwen3.8-Flash-Next and separate inject rows. Each thread computes two independent four-term sigmoid chains. A small token grid can leave half the SMs idle. Fused and INT8 HC forms bypass this code.

## Implementation

Use one channel per lane when the scalar 128-thread blocks fit in a single wave of one block per SM. A legal hidden width is a multiple of 512 so the division is exact. Keep pairs elsewhere. The same sigmoid, FP32 evaluation order, BF16 conversion and PDL trigger and wait are used. No tuning table changes.

## Verification

The primary comparison covers every active case admitted by check_mix (H divisible by 512), from 512 to 6144 channels. Timed a fresh grid around the wave boundary and compared every output and both guards as bytes against the previous kernel. The secondary table includes original-path calls and extra stress widths outside the model contract. Expanded the unfused FP64 reference cases in test_qwen4_hc.cpp.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 1.224 | 1.090 | 1.122× | 15/15 | 0 | 1.075× |
| RTX 3080 | 1.335 | 1.197 | 1.116× | 34/34 | 0 | 1.050× |
| RTX 4060 Ti | 1.040 | 0.948 | 1.096× | 18/18 | 0 | 1.051× |
| RTX 4070 Ti | 0.989 | 0.895 | 1.105× | 32/32 | 0 | 1.068× |
| RTX 5070 Ti | 2.024 | 1.692 | 1.196× | 34/34 | 0 | 1.125× |
| RTX 5080 | 1.031 | 0.852 | 1.210× | 43/43 | 0 | 1.050× |
| RTX 5090 | 1.164 | 0.979 | 1.189× | 66/66 | 0 | 1.050× |
| All | 1.222 | 1.053 | 1.161× | 242/242 | 0 | 1.050× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 5.959 | 5.927 | 1.005× | 10/248 | 43 | 0.991× |
| RTX 3080 | 3.976 | 3.933 | 1.011× | 22/252 | 16 | 0.991× |
| RTX 4060 Ti | 3.444 | 3.429 | 1.004× | 12/252 | 38 | 0.989× |
| RTX 4070 Ti | 2.381 | 2.360 | 1.009× | 22/252 | 15 | 0.991× |
| RTX 5070 Ti | 4.280 | 4.210 | 1.017× | 23/253 | 34 | 0.980× |
| RTX 5080 | 1.968 | 1.928 | 1.021× | 27/251 | 24 | 0.950× |
| RTX 5090 | 2.049 | 1.994 | 1.028× | 40/249 | 23 | 0.946× |
| All | 3.188 | 3.146 | 1.014× | 156/1757 | 193 | 0.946× |

CUDA 12.8.93, isolated kernels from 81784a18b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

A scalar launch on busy grids lost up to 22% in the screen. The patch retains pairs there. Measurements use plain kernel launches under graph replay, without the upstream projection or its overlap. The SM120a object passed the PDL pre-wait load audit using cu++filt with normalized anonymous namespace spelling.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 92839 11 > run-92839.csv
```

Case fields are width, tokens and SM count. Select gm. The scalar arm uses one channel per lane. The same arm measures the unmodified path twice. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
