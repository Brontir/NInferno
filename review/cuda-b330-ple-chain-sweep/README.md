# Sweep Qwen4 PLE prompt taps along three independent chains

## Problem and scope

The long plain Qwen4 PLE post kernel materializes 32 or 40 partials per column, waits at grid barriers, then loads four weights and up to four input rows per channel for every output.

## Implementation

Compute two factors per stream and column directly. A warp replays the eight warp reductions of a 256-channel chunk in original order. Each stream reads the same value plane to keep its sum local. A second grid follows the three disjoint tap chains with six outputs per lane. Only the first tile reads the old history of its residue class. After those reads the same lane publishes its three final planes from the last nine values and saved factors. No other tile reads the history or another output residual. No extra storage. Restrict to plain calls at hidden width 2048 or 2560 with at least 128 rows per sequence, within the CUDA grid limits. Verification is unchanged.

## Verification

Compare every output bit, all nine history planes, untouched slots and trailing bytes against the original. Separately compute dot products, RMS, signed gate, dilated convolution, residual and history in double precision on the host. Require absolute error below 0.0007 on every written value. Validate each arm from the same initial state. Graph timing then advances the same buffers as a continuing call. Inputs for checking and replay are generated.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 166.607 | 90.421 | 1.843× | 56/56 | 0 | 1.725× |
| RTX 4060 Ti | 221.231 | 113.526 | 1.949× | 56/56 | 0 | 1.240× |
| RTX 5080 | 121.741 | 41.757 | 2.915× | 56/56 | 0 | 2.086× |
| RTX 5090 | 72.963 | 24.754 | 2.947× | 56/56 | 0 | 2.058× |
| All | 134.514 | 57.074 | 2.357× | 224/224 | 0 | 1.240× |

Cases encode hidden width, rows per sequence, batch and mode. Mode 0 is disjoint with contiguous slots. Mode 3 uses remapped slots, padded key/value stride in confirmation and in-place residuals. Include incomplete tiles, exact multiples, batches up to eight, and up to 2048 rows per sequence. Timings include both launches and the final state update.

CUDA 12.8.93. Isolated operators from `016320005cffdffbe23c87a0277f0f85c59404f3` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events bracket graph replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 438917 and 9 pairs. The lowest primary ratio is on RTX 4060 Ti at `2048-2048-1-0`.

Screening retained the 128-thread tile with six outputs per channel. The ordered stream reduction and fused final writes gave 261.488 to 107.633 µs, 2.430×, 64/64 at 1.05× or better, 0 slower, minimum 1.276×. A three-launch version with stock partials gave 261.488 to 121.987 µs, 2.142×, 64/64 at 1.05× or better, 0 slower, minimum 1.276×. The forecast was at least 1.25×. Seven screen variants and all confirmation rows are in the kit.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `pr1` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd plt && bash run.sh "$sm" 5213 5 > replay.csv )
( cd pr1 && bash run.sh "$sm" 438917 9 > replay.csv )
~~~
