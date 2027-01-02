# retain plain HC rows across the prompt RMS reduction

## Problem and scope

For a plain input, Qwen HC normalization needs no block sigmoid or residual store. On large grids the existing dynamic kernel reads the residual again after reducing the sum of squares. This also applies to the standalone MTP group norm.

## Implementation

Reuse the fixed one- or two-round specialization for plain inputs through H=4096. Preserve the exact lane sequence, warp reduction and ordered cross-warp sum. The dynamic launch remains for wider rows and the non-plain prompt modes.

## Verification

Every output and its guard matched the existing GPU path byte for byte. Covers the inverse RMS output both present and absent. The test checks the residual destination stays untouched. Widths 2048 through 4096 and calls up to 513 tokens. Timed inputs are generated, with no downstream consumer. The primary table contains calls that change dispatch. Controls repeat the original kernel in both arms outside the guard. Use them to gauge timing noise.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 14.895 | 13.907 | 1.071× | 54/100 | 23 | 0.978× |
| RTX 3060 | 16.466 | 15.564 | 1.058× | 47/120 | 9 | 0.963× |
| RTX 3070 | 14.880 | 14.016 | 1.062× | 44/110 | 6 | 0.992× |
| RTX 3080 | 11.379 | 10.666 | 1.067× | 46/100 | 4 | 0.980× |
| RTX 3090 | 10.341 | 9.566 | 1.081× | 59/100 | 4 | 0.992× |
| RTX 4060 Ti | 8.505 | 7.668 | 1.109× | 88/110 | 5 | 0.971× |
| RTX 4070 Ti | 5.518 | 4.753 | 1.161× | 102/110 | 2 | 0.982× |
| RTX 4080S | 5.121 | 4.420 | 1.158× | 98/100 | 0 | 1.037× |
| RTX 4090 | 4.298 | 3.891 | 1.105× | 92/100 | 0 | 1.029× |
| RTX 5060 Ti | 7.368 | 6.805 | 1.083× | 79/110 | 0 | 1.000× |
| RTX 5070 Ti | 10.726 | 9.787 | 1.096× | 68/100 | 3 | 0.995× |
| RTX 5080 | 5.589 | 5.004 | 1.117× | 93/100 | 2 | 0.961× |
| RTX 5090 | 3.765 | 3.458 | 1.089× | 71/100 | 4 | 0.899× |
| All | 8.276 | 7.553 | 1.096× | 941/1360 | 62 | 0.899× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 2.475 | 2.476 | 1.000× | 0/30 | 19 | 0.996× |
| RTX 3060 | 1.671 | 1.674 | 1.000× | 0/10 | 2 | 0.992× |
| RTX 3070 | 1.849 | 1.848 | 1.001× | 0/20 | 2 | 0.993× |
| RTX 3080 | 1.907 | 1.903 | 1.003× | 0/30 | 1 | 0.993× |
| RTX 3090 | 2.114 | 2.106 | 1.003× | 0/30 | 1 | 0.994× |
| RTX 4060 Ti | 1.471 | 1.471 | 1.000× | 0/20 | 2 | 0.991× |
| RTX 4070 Ti | 1.399 | 1.398 | 1.000× | 0/20 | 3 | 0.991× |
| RTX 4080S | 1.490 | 1.490 | 0.999× | 0/30 | 5 | 0.991× |
| RTX 4090 | 1.518 | 1.514 | 1.002× | 0/30 | 2 | 0.991× |
| RTX 5060 Ti | 1.514 | 1.516 | 0.999× | 0/20 | 6 | 0.985× |
| RTX 5070 Ti | 3.092 | 3.093 | 1.001× | 0/30 | 2 | 1.000× |
| RTX 5080 | 1.832 | 1.831 | 1.000× | 0/30 | 2 | 0.988× |
| RTX 5090 | 1.543 | 1.543 | 1.000× | 0/30 | 9 | 0.986× |
| All | 1.826 | 1.825 | 1.001× | 0/330 | 56 | 0.985× |

CUDA 12.8.93, isolated kernels from 4f786813b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

An unguarded experiment extending retention to Init and Widen fell as low as 0.60×. Repeating the final sum in every thread also failed to improve the main path. These alternatives were dropped. The harness uses the original dependent launch intrinsics without an overlapping producer.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 118813 11 > run-118813.csv
bash run.sh 86 778133 11 > run-778133.csv
bash run.sh 86 917721 11 > run-917721.csv
bash run.sh 86 982183 11 > run-982183.csv
```

For Turing pass 75 as the architecture. Case fields are hidden width, tokens and inverse RMS store flag. Read the entry rows. The same arm repeats the current implementation. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
