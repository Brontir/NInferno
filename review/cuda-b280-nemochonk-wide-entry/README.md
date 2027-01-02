# replicate NemoChonk input rows without per-channel division

## Problem and scope

At entry to the Mistral 5 Nano pass each BF16 embedding is replicated to the FP32 residual streams. Indexing the flat grid takes a 64-bit divide and remainder by the hidden width before the first destination address is known.

## Implementation

Use grid.y for the token, broadcast the converted input to up to four streams with predicated stores and keep the wide token count and stream count fallback. No new alignment contract. Replicas never cross a row, including the final partial CTA.

## Verification

Compare every FP32 element of both implementations against the input at the corresponding token and channel, with trailing guards. Cover h = 769 to 8192, batches of 1–513 input tokens and every stream count from one to four. Extend the engine wide-step test with an exact stream layout check on odd and aligned widths.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 3.141 | 2.723 | 1.153× | 302/396 | 2 | 0.958× |
| RTX 3070 | 2.610 | 2.252 | 1.159× | 325/396 | 0 | 1.002× |
| RTX 3080 | 2.357 | 2.047 | 1.152× | 334/396 | 0 | 1.003× |
| RTX 4060 Ti | 2.073 | 1.807 | 1.147× | 359/396 | 4 | 0.978× |
| RTX 4070 Ti | 1.695 | 1.483 | 1.143× | 363/396 | 1 | 0.978× |
| RTX 5080 | 1.664 | 1.450 | 1.147× | 699/792 | 8 | 0.966× |
| RTX 5090 | 1.628 | 1.425 | 1.142× | 356/396 | 4 | 0.990× |
| All | 2.045 | 1.780 | 1.149× | 2738/3168 | 19 | 0.958× |

CUDA 12.8.93, isolated kernels from 09c65fda6, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

The paired load screen slowed some small grids on Blackwell. Single-element lanes keep the original conversion. This entry kernel runs once per input call. Its isolated gain carries less weight than a per-layer improvement.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 1193 9 > run-1193.csv
bash run.sh 86 6732 11 > run-6732.csv
```

Case = hidden width, tokens, streams. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
