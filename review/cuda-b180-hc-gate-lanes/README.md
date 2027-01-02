# spread short unfused HC gates over twice as many blocks

## Problem and scope

In the unfused four-stream mix, one thread currently processes two consecutive channels. A small prompt can leave most of the SMs idle. Qwen3.8-Flash-Next uses this mix for rank 320 and separate injection weights.

## Implementation

Assign a channel per lane only when the original 128-thread paired grid has at most one block per SM. Keep all four FFMA steps and the same sigmoid implementation, release and wait intrinsics. No changes to fused or INT8 projections.

## Verification

Every output and its guard matched the existing GPU path byte for byte. Swept every token count up to the device-specific cutoff plus two controls for each hidden width from 2048 to 4096 in steps of 512. Timed inputs are generated, with no downstream consumer. The primary table contains calls that change dispatch. Controls repeat the original kernel in both arms outside the guard. Use them to gauge timing noise.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 1.524 | 1.448 | 1.053× | 12/27 | 1 | 0.992× |
| RTX 3060 | 1.282 | 1.157 | 1.107× | 10/10 | 0 | 1.074× |
| RTX 3070 | 1.528 | 1.375 | 1.109× | 17/17 | 0 | 1.076× |
| RTX 3080 | 1.463 | 1.335 | 1.097× | 27/27 | 0 | 1.051× |
| RTX 3090 | 1.675 | 1.537 | 1.090× | 30/34 | 0 | 1.036× |
| RTX 4060 Ti | 1.123 | 1.033 | 1.088× | 13/13 | 0 | 1.051× |
| RTX 4070 Ti | 1.134 | 1.032 | 1.098× | 25/25 | 0 | 1.056× |
| RTX 4080S | 1.160 | 1.062 | 1.091× | 33/34 | 0 | 1.044× |
| RTX 4090 | 1.254 | 1.159 | 1.082× | 51/55 | 0 | 1.040× |
| RTX 5060 Ti | 1.030 | 0.979 | 1.053× | 6/14 | 0 | 1.000× |
| RTX 5070 Ti | 2.107 | 2.021 | 1.042× | 15/29 | 0 | 1.000× |
| RTX 5080 | 1.242 | 1.183 | 1.050× | 16/36 | 0 | 1.000× |
| RTX 5090 | 1.141 | 1.114 | 1.024× | 14/74 | 3 | 0.998× |
| All | 1.323 | 1.240 | 1.068× | 269/395 | 4 | 0.992× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 1.921 | 1.923 | 0.999× | 0/10 | 6 | 0.998× |
| RTX 3060 | 1.625 | 1.619 | 1.004× | 0/10 | 0 | 1.000× |
| RTX 3070 | 1.772 | 1.762 | 1.005× | 0/10 | 0 | 1.000× |
| RTX 3080 | 1.781 | 1.777 | 1.004× | 0/10 | 0 | 1.000× |
| RTX 3090 | 2.035 | 2.022 | 1.007× | 0/10 | 0 | 1.000× |
| RTX 4060 Ti | 1.374 | 1.371 | 1.002× | 0/10 | 0 | 1.000× |
| RTX 4070 Ti | 1.323 | 1.321 | 1.002× | 0/10 | 0 | 1.000× |
| RTX 4080S | 1.305 | 1.303 | 1.001× | 0/10 | 0 | 1.000× |
| RTX 4090 | 1.408 | 1.400 | 1.006× | 0/10 | 0 | 1.000× |
| RTX 5060 Ti | 1.151 | 1.152 | 1.000× | 0/10 | 3 | 0.997× |
| RTX 5070 Ti | 2.347 | 2.349 | 0.999× | 0/10 | 2 | 0.991× |
| RTX 5080 | 1.371 | 1.377 | 0.998× | 0/10 | 1 | 0.983× |
| RTX 5090 | 1.295 | 1.293 | 0.999× | 0/10 | 3 | 0.986× |
| All | 1.559 | 1.556 | 1.002× | 0/130 | 15 | 0.983× |

CUDA 12.8.93, isolated kernels from 4f786813b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

The unrestricted scalar kernel was slower on wide Blackwell prompts. Charging a full warp pair to each 64-thread block was less consistent. Some Blackwell results are below +5%, listed by GPU. No overlapped predecessor or dependent is in the timing.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 118813 11 > run-118813.csv
bash run.sh 86 778133 11 > run-778133.csv
bash run.sh 86 917721 11 > run-917721.csv
bash run.sh 86 982183 11 > run-982183.csv
```

For Turing pass 75 as the architecture. Case fields are hidden width and tokens. Read the gate rows. The same arm repeats the current implementation. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
