# Expand Gemma 4 sliding-window page tables from a single period

## Problem and scope

In the Gemma 4 sliding-window pool, every ownership change rebuilds a table of configured context capacity on the host and uploads it. Only one period of physical pages, the current loan and a possible alias contain independent information. This work occurs on resize, loan, relinquish and related transitions, not every attention step.

## Implementation

Pass those pages by value. Expand the period, overlay the borrowed interval and restore its optional last alias in one kernel on the existing table stream. Use the existing host method below 512 table blocks or when the packed data exceeds 256 page numbers. Keep the existing empty-owner return. No change to ring ownership, page contents, address calculation by the consumer or workspace.

## Verification

Reconstruct all words independently with a wrapping counter. Compare the entire table including both neighbouring slots, non-power-of-two periods, disjoint loans, partial periods and the optional alias. Keys give table capacity in blocks, number of owned pages, loan count and alias flag.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 18.165 | 2.371 | 7.661× | 102/102 | 0 | 2.192× |
| RTX 3080 | 13.643 | 2.375 | 5.736× | 102/102 | 0 | 1.563× |
| RTX 4060 Ti | 23.424 | 2.683 | 8.654× | 102/102 | 0 | 2.501× |
| RTX 5080 | 6.896 | 1.842 | 3.749× | 102/102 | 0 | 1.424× |
| All | 14.145 | 2.297 | 6.145× | 408/408 | 0 | 1.424× |

All bounded plans from 512 to 8192 blocks at 64 tokens per block. Time one whole slot-table rewrite.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Host steady clock with a drained stream before and after each group of identical calls, divided by the number of calls. This includes pageable staging, CPU setup and completion. CUDA events alone would omit some host work. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 511979 and 11 pairs. The lowest primary ratio is on RTX 5080 at `512-247-9-0`.

The first sweep showed losses on 128-block tables. The fallback covers both short capacities in confirmation, plus plans too large for the value argument. On the predicted range of 2048 blocks or more and bounded plans, 22.380 to 2.307 µs, 9.673×, 272/272 at 1.05× or better, 0 slower, minimum 3.281×. Host integer division and staging contribute to the old cost. Neither the allocator nor attention is timed.

The branch test `tests/models/qwen3_5/test_state_image.cpp` passed as a standalone Linux CUDA executable linked with the production CUDA unit on RTX 2080 Ti, RTX 3080, RTX 4060 Ti, RTX 5090. The same test also passed on RTX 3060 and RTX 5080.

Outside the primary interval, 6.996 to 7.034 µs, 0.995×, 1/248 at 1.05× or better, 198 slower, minimum 0.958×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `cy2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd cy1 && bash run.sh "$sm" 3163 7 > replay.csv )
( cd cy2 && bash run.sh "$sm" 511979 11 > replay.csv )
~~~
