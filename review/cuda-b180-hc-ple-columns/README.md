# share each materialized Qwen PLE column across streams

## Problem and scope

Qwen4 materializes the preceding residual before the PLE update in src/models/qwen3_5/execution/text.cpp. Each output thread currently divides a linear index into token, stream and channel, reloading the same block entry for all four streams.

## Implementation

Generalize the existing BF16 carry loop to FP32 output. One thread owns all four streams at the same column, including the in-place case. Keep the linear kernel below H=2048 or two full blocks of 256 columns per SM. The BF16 conversion and original launch remain for the carry.

## Verification

Every output word and the trailing guard are compared with the current GPU path. Tested widths 2048, 2050, 2560, 3072, 3584, 4096 and odd-width controls, including prompts just below and above the device-dependent crossover. Includes separate and aliased destinations. Graph replay iterates the in-place update. The exact check restores the input for every independent arm. Timed inputs are generated, with no downstream consumer. The primary table contains calls that change dispatch. Controls repeat the original kernel in both arms outside the guard. Use them to gauge timing noise.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 13.072 | 9.751 | 1.341× | 109/188 | 4 | 0.993× |
| RTX 3060 | 16.693 | 13.108 | 1.273× | 104/196 | 8 | 0.916× |
| RTX 3070 | 14.400 | 11.105 | 1.297× | 104/192 | 58 | 0.926× |
| RTX 3080 | 11.001 | 8.489 | 1.296× | 122/188 | 11 | 0.911× |
| RTX 4060 Ti | 10.681 | 6.636 | 1.610× | 344/388 | 14 | 0.912× |
| RTX 4070 Ti | 7.147 | 4.584 | 1.559× | 173/188 | 3 | 0.966× |
| RTX 5060 Ti | 10.052 | 6.260 | 1.606× | 178/192 | 6 | 0.981× |
| RTX 5070 Ti | 13.660 | 9.179 | 1.488× | 185/188 | 0 | 1.015× |
| RTX 5080 | 5.889 | 4.002 | 1.471× | 188/188 | 0 | 1.089× |
| RTX 5090 | 4.562 | 3.640 | 1.253× | 145/174 | 5 | 1.000× |
| All | 10.119 | 7.069 | 1.431× | 1652/2082 | 109 | 0.911× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 1.873 | 1.873 | 1.000× | 0/38 | 17 | 0.994× |
| RTX 3060 | 1.514 | 1.511 | 1.002× | 0/26 | 2 | 0.995× |
| RTX 3070 | 1.774 | 1.768 | 1.004× | 0/32 | 0 | 1.000× |
| RTX 3080 | 1.891 | 1.886 | 1.003× | 0/38 | 0 | 1.000× |
| RTX 4060 Ti | 1.313 | 1.313 | 1.000× | 0/60 | 8 | 0.994× |
| RTX 4070 Ti | 1.252 | 1.251 | 1.001× | 0/36 | 4 | 0.995× |
| RTX 5060 Ti | 1.199 | 1.199 | 1.001× | 0/30 | 11 | 0.986× |
| RTX 5070 Ti | 2.467 | 2.467 | 1.000× | 0/38 | 5 | 0.996× |
| RTX 5080 | 1.216 | 1.216 | 1.000× | 0/42 | 1 | 0.989× |
| RTX 5090 | 1.328 | 1.330 | 1.000× | 0/56 | 8 | 0.974× |
| All | 1.519 | 1.518 | 1.001× | 0/396 | 56 | 0.974× |

CUDA 12.8.93, isolated kernels from 4f786813b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

The screen explored streams together and separately at several CTA sizes. In an early in-place check the host readback overwrote the next input. Resetting from a separate immutable host copy fixed the comparison. Discarded that run. Small grids lost as much as 30% without the occupancy guard. At large widths the new path can also become bandwidth limited, notably on Ampere. The operator runs once at the PLE boundary. The benchmark uses the FP32 specialization in isolation.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 512901 9 > run-512901.csv
bash run.sh 86 713483 9 > run-713483.csv
bash run.sh 86 831399 9 > run-831399.csv
bash run.sh 86 901273 9 > run-901273.csv
```

For Turing pass 75 as the architecture. Case fields are hidden width, tokens and alias flag. Read the res rows. The same arm repeats the current implementation. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
