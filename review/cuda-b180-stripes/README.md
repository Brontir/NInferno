# split long small-T GDN blocks into four-output stripes

## Problem and scope

The split BF16 convolution before Qwen GDN prefill in src/models/qwen3_5/execution/text.cpp assigns one warp per time step. Above 24 tokens, two such blocks cannot fit together on a 48-warp SM.

## Implementation

Reuse the paired four-output stripe with 64 threads and the same early dependent launch. The wrapper already checks pair alignment and the split boundaries. Tile zero alone reads and writes history. Use this path only for 25 through 32 tokens, C ≥ 4096 and more than two channel tiles per SM. Longer prefill, contiguous calls and shallower grids stay on their original paths.

## Verification

Both separate and aliased state were compared bit by bit against master on every output and independently against the three expected history rows. A CPU check also samples the FP32 four-tap result with SiLU (absolute tolerance 0.0041 × |reference| + 1e-6). The timing excludes the consumer and any PDL overlap. Tested every width from 25 through 32 within the dispatch guard. Repository tests cover the 24/25 boundary.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 11.002 | 3.889 | 2.829× | 144/144 | 0 | 2.076× |
| RTX 3090 | 5.695 | 3.075 | 1.852× | 112/112 | 0 | 1.363× |
| RTX 4060 Ti | 7.207 | 2.890 | 2.494× | 144/144 | 0 | 1.628× |
| RTX 4070 Ti | 4.594 | 2.290 | 2.006× | 144/144 | 0 | 1.347× |
| RTX 4090 | 3.359 | 2.251 | 1.492× | 80/80 | 0 | 1.334× |
| RTX 5060 Ti | 7.600 | 2.701 | 2.813× | 144/144 | 0 | 1.694× |
| RTX 5080 | 4.553 | 2.517 | 1.809× | 112/112 | 0 | 1.345× |
| RTX 5090 | 3.658 | 2.518 | 1.453× | 32/32 | 0 | 1.318× |
| All | 6.068 | 2.786 | 2.178× | 912/912 | 0 | 1.318× |

CUDA 12.8.93, isolated kernels from 4f786813b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

An unrestricted screen lost at 9–12 tokens and the initial 25–32 test reached only 0.66× on a 4098-channel RTX 5090 case. The channel-wave guard keeps such cases on master. The table covers only the new dispatch. An earlier harness saw inconsistent state or output twice on a 4070 Ti. Its pageable uploads on the default stream could race a nonblocking test stream. After ordering and synchronizing the uploads, both original seeds passed the replay on 4070 Ti. Only synchronized runs are counted.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 290705 11 > run-290705.csv
bash run.sh 86 290771 11 > run-290771.csv
```

The case fields are channels, tokens and alias flag. Use the stripe rows. The number of cases varies with the actual SM count. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.
