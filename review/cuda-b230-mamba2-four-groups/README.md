# pair half warps across short NemoChonk GDP norm groups

## Problem and scope

NemoChonk consumes a strided GDP scan in src/models/nemotron_h/pass_nemochonk.cu. Its value head has at most 128 channels. A lane reads eight values, leaving half the lanes empty. The contiguous fallback uses the same norm.

## Implementation

Place four groups on a two-warp block. A 16-lane XOR tree removes just the leading add of zero to a sum of squares. Keep the existing strided address calculation, both BF16 roundings and all PDL ordering. Only switch on four-way divisibility, widths at most 128 and at least sixteen groups per SM over the grid. Other shapes preserve their geometry.

## Verification

Group widths 8 to 136, odd and even counts, 1 to 512 tokens, aligned padding, a three-step pitch, and cases just below and above the occupancy gate. Both physical layouts compare bytewise to the previous implementation, including the output guard. Controls exercise the unchanged layout. The C++ regression covers padded last-step views against the contiguous result and FP64 reference.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 7.457 | 4.964 | 1.502× | 328/342 | 3 | 0.973× |
| RTX 3080 | 6.456 | 4.459 | 1.447× | 304/322 | 6 | 0.944× |
| RTX 4060 Ti | 5.078 | 3.368 | 1.508× | 339/352 | 1 | 0.996× |
| RTX 5080 | 5.219 | 3.303 | 1.580× | 290/322 | 0 | 1.000× |
| RTX 5090 | 5.349 | 2.798 | 1.910× | 282/282 | 0 | 1.111× |
| All | 5.861 | 3.728 | 1.572× | 1543/1620 | 10 | 0.944× |

Controls, reported separately

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 2.834 | 2.848 | 0.995× | 0/250 | 137 | 0.973× |
| RTX 3080 | 2.729 | 2.740 | 0.996× | 0/270 | 130 | 0.971× |
| RTX 4060 Ti | 2.226 | 2.234 | 0.996× | 0/230 | 102 | 0.965× |
| RTX 5080 | 2.367 | 2.367 | 1.000× | 0/280 | 5 | 0.957× |
| RTX 5090 | 2.158 | 2.154 | 1.000× | 0/320 | 16 | 0.977× |
| All | 2.438 | 2.442 | 0.998× | 0/1350 | 390 | 0.957× |

CUDA 12.8.93, isolated kernels from 81784a18b, synthetic inputs. After warmup, each pair visits both arms in random order and again in reverse. Average the two CUDA event times per arm, then take the median ratio across pairs. The two time columns are separate geometric means of per-case medians in microseconds. The speedup column averages the paired ratios geometrically, weighting every GPU, shape and seed observation equally. Individual cases can fall below the aggregate. Timings are for warm graph replay.

The strided subset alone reaches 1.573× in 810 active cases, minimum 0.946×. The harness launches on an ordinary stream. It does not time the dependent scan or any overlap with projection.

The production CUDA translation unit compiled locally for SM89 and SM120a. The changed C++ tests passed a syntax check. Full linked CTest and serving throughput have not been measured.

## Reproduce

Run in this directory on Linux with nvcc and a single GPU. Replace 86 by 89 for Ada or 120a for Blackwell. Use the seed and pair count in each raw file.

```bash
bash run.sh 86 47254 9 > run-47254.csv
```

Case fields in order. Width, groups, tokens, SM count. Select grouped and plain. The same arm is a fallback control. Raw files include only the operation under review. The harness can exercise additional operations. No model weights or network access are required. The cells file contains one summary per candidate per case, including controls and slow cases.

The SM120a object passed the PDL pre-wait load audit on 46 kernels. The Windows runner used cu++filt with the anonymous namespace spelling normalized for the existing patterns. No allowlist entry changed.
