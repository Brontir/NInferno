# Restore Qwen4 slots and working history from one snapshot

## Problem and scope

During partial acceptance, the trunk has to restore the saved PLE slot and republish its token history and QSA tails. Serial copy and state load make two graph nodes with a read-after-write dependency on a large slot.

## Implementation

For up to four live sequences copy the slot and load its working state in parallel. Each CTA reads the same immutable round snapshot. Disjoint output ranges remove the need for grid synchronization. A negative row suppresses history and tail publication but still restores the whole destination slot. MTP loading remains separate. Larger rounds retain both original launches.

## Verification

Compare every byte of the slot plane, both token entries, tail keys, both position layouts, untouched rows and padding against CPU copies. The confirmation covers both widths, reversed slots and skipped rows, with 0–32 trunk layers plus an MTP layer subject to the capacity check. The production slot and roundtrip tests also passed separately on RTX 3060, 3080, 4060 Ti and 5090 using a minimal test stream adapter.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 4.752 | 3.632 | 1.309× | 136/136 | 0 | 1.104× |
| RTX 3080 | 3.230 | 2.105 | 1.534× | 136/136 | 0 | 1.330× |
| RTX 4060 Ti | 3.202 | 2.303 | 1.390× | 136/136 | 0 | 1.246× |
| RTX 5080 | 2.513 | 1.568 | 1.603× | 136/136 | 0 | 1.420× |
| RTX 5090 | 2.704 | 1.644 | 1.645× | 136/136 | 0 | 1.470× |
| All | 3.197 | 2.145 | 1.491× | 680/680 | 0 | 1.104× |

Keys encode hidden width, sequences, trunk layers and whether every third row is inactive. This measures the restore plus working-state load only, not a whole speculative step.

CUDA 12.8.93. Isolated operators from `016320005cffdffbe23c87a0277f0f85c59404f3` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events bracket graph replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 41759 and 11 pairs. The lowest primary ratio is on RTX 3060 at `2560-4-0-1`.

The one-to-four-row screen on RTX 3070, 3090, 5070 Ti and 5090 gave 5.090 to 3.215 µs, 1.583×, 312/312 at 1.05× or better, 0 slower, minimum 1.291× for extra CTAs versus 5.090 to 3.582 µs, 1.421×, 312/312 at 1.05× or better, 0 slower, minimum 1.215× for sharing the copy CTAs. A first, discarded harness exceeded the auxiliary row capacity at H=2048 with 32 trunk layers plus MTP. It failed the baseline oracle. Both reported runs enforce the production capacity bound before allocation.

For 5–8 sequences the outside-interval measurement is a forced control. On RTX 4060 Ti a five-row case fell to 0.866x, which is why the patch leaves the larger path alone. The local text.cpp check used MSVC with the compatibility preinclude for GNU atomics. The first standalone state test failed to link the device registry and recording helpers. The final adapter uses the default CUDA stream, the physical SM count and no concurrent weight walk. It does not test device discovery or recording.

Outside the primary interval, 5.646 to 4.427 µs, 1.276×, 617/680 at 1.05× or better, 17 slower, minimum 0.866×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `rb3` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. For the separate production test, start with this PR checkout, use the generated registry include directory from CMake, overlay the three files from state-test/ (the test substitutes TestStream for DeviceContext), and run the same nvcc command with that extra include path.

~~~bash
sm=86
( cd rb2 && bash run.sh "$sm" 28897 7 > replay.csv )
( cd rb3 && bash run.sh "$sm" 41759 11 > replay.csv )
~~~
