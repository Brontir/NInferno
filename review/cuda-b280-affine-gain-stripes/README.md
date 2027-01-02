# retain shifted LayerNorm stripes for vision inputs up to width 2048

## Problem and scope

The affine BF16 LayerNorm used at vision input in Gemma 4 and Qwen runs a counted Welford merge followed by a second input read. The fast 1152-wide warp and the unshifted Nemotron kernel have their own launch paths.

## Implementation

Enable the existing Shift epilogue for multiples of 128 at most eight 256-lane stripes wide. Use a four-stripe budget up to 1024. The first merge handles a half stripe, after which each pair has equal population. Keep the aligned 1152 route first. No shape padding, vector alignment or changes to rounding are required.

## Verification

All output bits matched the dynamic path. An independent double-precision CPU oracle checks every result, including nearly constant rows, with trailing guards. The sweep covers all multiples of 128 through 2048 except the dedicated 1152 warp, on 1 to 4096 rows. The repository test adds misaligned inputs around stripe boundaries.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 7.201 | 5.604 | 1.285× | 266/270 | 0 | 1.020× |
| RTX 3080 | 5.490 | 4.418 | 1.243× | 268/270 | 0 | 1.034× |
| RTX 4060 Ti | 5.024 | 3.943 | 1.274× | 266/270 | 0 | 1.034× |
| RTX 5080 | 4.044 | 3.285 | 1.231× | 268/270 | 0 | 1.016× |
| RTX 5090 | 3.833 | 3.159 | 1.213× | 263/270 | 0 | 1.000× |
| All | 4.985 | 3.991 | 1.249× | 1331/1350 | 0 | 1.000× |

CUDA 12.8.93, isolated kernels from 09c65fda6, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

The exploration also tried 16 and 32 live stripes. At width 4608 and 259 rows this fell to 0.71× on a 3080. Keep more than eight stripes on the dynamic path. This table uses a fresh confirmation matrix after imposing the cap.

The CUDA translation unit compiled locally for SM75, SM89 and SM120a. A standalone linked build of tests/ops/test_layer_norm.cpp with both vision changes applied passed on RTX 3080, 4060 Ti and 5080. See the engine-test script in the kit for the link command. Timings isolate this patch against stock. Full CTest and serving throughput remain unmeasured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 7387 9 > run-7387.csv
bash run.sh 86 93051 11 > run-93051.csv
```

Case = width, rows, nearly constant. The executable also runs an independent residual experiment. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
