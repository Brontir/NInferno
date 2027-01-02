# carry two MTP channels per lane and broadcast four gates

## Problem and scope

Qwen4 MTP stores its last residual in BF16. Each thread evaluates the same four stream gates as every other lane before writing a single channel.

## Implementation

Let four lanes compute the four gates once per warp. Broadcast them before the tail check, and move adjacent channels as pairs. Retain the scalar launch for unaligned tensors, odd widths, H below 2048 and fewer than four full 128-thread blocks of pairs per SM. Check that the input, gates and output fit together in L2.

## Verification

Every BF16 word and the trailing guard matched the existing GPU path. Tested widths 2048, 2050, 2560, 3072, 3584, 4096 and an odd-width control. Included cases just below and above the device-specific crossover and L2 limit. Controls repeat the original path twice. This targets larger MTP calls. Single-token decode stays unchanged.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 4.221 | 3.516 | 1.200× | 52/54 | 0 | 1.006× |
| RTX 3060 | 2.602 | 2.516 | 1.034× | 46/94 | 33 | 0.917× |
| RTX 3080 | 2.858 | 2.713 | 1.053× | 50/100 | 36 | 0.926× |
| RTX 3090 | 3.341 | 3.130 | 1.067× | 29/53 | 19 | 0.947× |
| RTX 4060 Ti | 6.595 | 5.911 | 1.115× | 76/99 | 16 | 0.936× |
| RTX 4090 | 6.429 | 6.047 | 1.063× | 118/180 | 27 | 0.954× |
| RTX 5060 Ti | 7.173 | 5.098 | 1.407× | 99/99 | 0 | 1.057× |
| RTX 5070 Ti | 12.527 | 9.313 | 1.345× | 97/97 | 0 | 1.057× |
| RTX 5080 | 6.625 | 5.109 | 1.297× | 94/98 | 0 | 1.036× |
| RTX 5090 | 5.002 | 4.279 | 1.169× | 68/82 | 5 | 0.996× |
| All | 5.421 | 4.661 | 1.163× | 729/956 | 136 | 0.917× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 10.666 | 10.663 | 1.000× | 0/93 | 47 | 0.997× |
| RTX 3060 | 15.280 | 15.274 | 1.000× | 0/194 | 31 | 0.995× |
| RTX 3080 | 8.658 | 8.656 | 1.000× | 0/186 | 39 | 0.992× |
| RTX 3090 | 7.747 | 7.744 | 1.000× | 0/95 | 15 | 0.995× |
| RTX 4060 Ti | 11.682 | 11.683 | 0.999× | 0/47 | 17 | 0.995× |
| RTX 4090 | 3.512 | 3.509 | 1.001× | 0/116 | 13 | 0.995× |
| RTX 5060 Ti | 9.791 | 9.791 | 1.000× | 0/48 | 17 | 0.992× |
| RTX 5070 Ti | 8.480 | 8.481 | 1.000× | 0/52 | 16 | 0.995× |
| RTX 5080 | 3.914 | 3.909 | 1.001× | 0/51 | 2 | 0.998× |
| RTX 5090 | 2.397 | 2.396 | 1.000× | 0/58 | 27 | 0.979× |
| All | 7.937 | 7.934 | 1.000× | 0/940 | 224 | 0.979× |

CUDA 12.8.93, isolated kernels from 4f786813b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

The first pair path lost about 8% on short calls. With only an occupancy check, 213 of 788 cases lost time, especially on Ampere beyond L2. The confirmation adds the working-set guard and uses fresh seeds. Some Ampere means are still close to parity. This measures a warm cache and excludes the upstream FFN.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 122909 11 > run-122909.csv
bash run.sh 86 127819 11 > run-127819.csv
bash run.sh 86 347713 11 > run-347713.csv
```

For Turing pass 75 as the architecture. Case fields are hidden width, tokens and mode (2 for carry). Read the carry rows. The same arm repeats the current implementation. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
