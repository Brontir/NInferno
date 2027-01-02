# keep one split GDN token and its history in registers

## Problem and scope

The split BF16 convolution before Qwen GDN prefill in src/models/qwen3_5/execution/text.cpp can receive one column. The small-T kernel pays for a shared staging barrier even when there is no second warp. The separate contiguous decode kernel is unchanged.

## Implementation

Specialize the existing two-token register loop by trip count. At one token and C ≥ 2048 use 128 threads. Read each channel’s history before rolling it forward, keep the same FP32 operation order and preserve the early dependent launch.

## Verification

Both separate and aliased state were compared bit by bit against master on every output and independently against the three expected history rows. A CPU check also samples the FP32 four-tap result with SiLU (absolute tolerance 0.0041 × |reference| + 1e-6). The timing excludes the consumer and any PDL overlap. Tested 4096 to 16384 channels, including partial tiles. Added repository cases around the 2048 boundary.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 1.666 | 1.198 | 1.391× | 18/18 | 0 | 1.285× |
| RTX 3090 | 1.786 | 1.287 | 1.387× | 18/18 | 0 | 1.305× |
| RTX 4060 Ti | 1.399 | 1.033 | 1.354× | 18/18 | 0 | 1.265× |
| RTX 4070 Ti | 1.303 | 0.945 | 1.378× | 18/18 | 0 | 1.283× |
| RTX 4090 | 1.534 | 1.047 | 1.466× | 18/18 | 0 | 1.350× |
| RTX 5060 Ti | 1.373 | 1.030 | 1.331× | 18/18 | 0 | 1.237× |
| RTX 5080 | 1.365 | 1.038 | 1.315× | 18/18 | 0 | 1.250× |
| RTX 5090 | 1.323 | 1.038 | 1.275× | 18/18 | 0 | 1.216× |
| All | 1.460 | 1.073 | 1.361× | 144/144 | 0 | 1.216× |

CUDA 12.8.93, isolated kernels from 4f786813b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

Extending this loop through eight tokens lost time in screening, down to about 0.74×. Only T=1 changes. An earlier harness saw inconsistent state or output twice on a 4070 Ti. Its pageable uploads on the default stream could race a nonblocking test stream. After ordering and synchronizing the uploads, both original seeds passed the replay on 4070 Ti. Only synchronized runs are counted.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 290705 11 > run-290705.csv
bash run.sh 86 290771 11 > run-290771.csv
```

The case fields are channels, tokens and alias flag. Use the history rows. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
