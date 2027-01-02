# Reuse Qwen4 verification records across delayed convolution taps

## Problem and scope

A flat chain in Qwen4 verification already has to publish the complete normalized record. Reconstructing earlier gated features for each delayed tap leaves work on the critical path and keeps the grid resident across a global barrier.

## Implementation

Use one block per stream and position to form the gate and normalization. Two warps per 256 features reproduce all eight warp sums in the original order and retain the values for the record store. A second launch reads the record for taps 3, 6 and 9 and the old slot for earlier history. Reuse existing scratch. No state update, extra allocation or cooperative launch in this path. Require a record, a flat chain, at least four columns, 16 through 256 total positions and hidden width 2048 or 2560. The existing dispatch still owns the other cases.

## Verification

Check the residual, normalized record and entire history allocation bit for bit against the stock cooperative kernel. Also check the residual and record against a separate FP64 host recurrence with absolute tolerance 0.0007. The actual operator test entry in the kit passed twice on all four GPUs with the previous PLE drafts applied on top of the reviewer branch at c100984a1. It exercises both widths, trees, short chains, range boundaries and in-place use. The probe reads device occupancy and stubs the weight-walk reservation for normal and constrained runs.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 84.178 | 64.062 | 1.314× | 372/372 | 0 | 1.095× |
| RTX 3080 | 38.031 | 29.882 | 1.272× | 372/372 | 0 | 1.058× |
| RTX 5080 | 23.677 | 14.599 | 1.622× | 372/372 | 0 | 1.295× |
| RTX 5090 | 17.196 | 10.742 | 1.601× | 372/372 | 0 | 1.210× |
| All | 33.789 | 23.408 | 1.443× | 1488/1488 | 0 | 1.058× |

Keys encode hidden width, columns, batch and mode. Mode 4 is verification with separate output and direct slots. Mode 7 adds in-place output and reversed slots. Timing compares both new kernels together against the original size-selected cooperative implementation. The domain was fixed before the 11-pair repeat.

CUDA 12.8.93. Isolated operators from `016320005cffdffbe23c87a0277f0f85c59404f3` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events bracket graph replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 983711 and 11 pairs. The lowest primary ratio is on RTX 3080 at `2048-21-1-4`.

The larger screen on RTX 3060, 4060 Ti and 5090 gave 33.133 to 23.553 µs, 1.407×, 972/972 at 1.05× or better, 0 slower, minimum 1.090× inside the selected range. On 4060 Ti above 256 positions the same candidate gave 267.864 to 261.224 µs, 1.025×, 6/24 at 1.05× or better, 17 slower, minimum 0.874×. These inputs keep the old path. The exploratory code includes a short-chain variant that is not shipped.

Outside the primary interval, 9.892 to 8.602 µs, 1.150×, 130/192 at 1.05× or better, 54 slower, minimum 0.826×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `plv3` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. For the separate production checks overlay the PLE post drafts, replace main in tests/ops/test_qwen4_ple.cpp with state-test/entry.txt, copy the probe and script from state-test/ and add the CMake-generated registry include directory for nvcc.

~~~bash
sm=86
( cd plv && bash run.sh "$sm" 782490 7 > replay.csv )
( cd plv2 && bash run.sh "$sm" 318192 9 > replay.csv )
( cd plv3 && bash run.sh "$sm" 983711 11 > replay.csv )
~~~
