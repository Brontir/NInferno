# Compact Gemma 4 inputs in place at the final KV owner

## Problem and scope

In Gemma 4 the last layer that owns its own keys and values is the point where a joint prompt can shrink to just its output columns. The implementation issues one device copy per moved column for attention context, residual, normalized state, position and optionally the per-layer embedding. Two to eight requests can have adjacent singleton ends, so a plain parallel gather into the front can clobber another reader.

## Implementation

Assign every word in a plane a unique thread and make it handle that word for all moves in order. With strictly increasing source indices, a destination cannot destroy the source of a later move. This also handles long overlapping chains without scratch or inter-block synchronization. Update tensor views exactly as before. Keep single-output slicing and fall back for an unsupported layout, index list or count. An identity plan needs no kernel.

## Verification

Build the expected result from a pristine snapshot and check every word, including unused columns, guard gaps, positions and optional PLE. Keys give BF16 hidden width, attention width, optional PLE width, request count and pattern. Pattern 1 moves only the last column. Pattern 2 forces a complete chain of overlaps. Patterns 3 and 4 cover ragged and equal-length prompts. Identity is correctness-only and omitted from both time columns.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 47.594 | 3.006 | 15.823× | 140/140 | 0 | 4.864× |
| RTX 3080 | 54.607 | 3.044 | 17.966× | 140/140 | 0 | 5.312× |
| RTX 4060 Ti | 40.510 | 2.539 | 15.953× | 140/140 | 0 | 4.773× |
| RTX 5080 | 23.651 | 1.753 | 13.509× | 140/140 | 0 | 4.868× |
| RTX 5090 | 45.238 | 2.952 | 15.349× | 140/140 | 0 | 4.521× |
| All | 40.770 | 2.606 | 15.655× | 700/700 | 0 | 4.521× |

Every nonidentity plan in the confirmation grid, both with and without per-layer embeddings.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Eager stream events bracket repeated submissions. The measured GPU interval includes idle bubbles due to CPU dispatch. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 433233 and 11 pairs. The lowest primary ratio is on RTX 5090 at `5376-8192-0-3-1`.

For 4–8 rows in patterns 2–4 the result is 75.349 to 2.735 µs, 27.562×, 375/375 at 1.05× or better, 0 slower, minimum 15.312×. With only one moved column the result is 13.284 to 2.420 µs, 5.495×, 175/175 at 1.05× or better, 0 slower, minimum 4.521×. The code uses disjoint work allocations, not scratch for a snapshot. The timing covers submission and execution of all copies or the compacting kernel. Both use warm allocations, with the same indices on repeated passes. It excludes tensor-view plumbing and later layers. The measured scope is the narrowing step, not the complete prefill or a real checkpoint.

The branch test `tests/models/gemma4/test_output_columns.cpp` passed as a standalone Linux CUDA executable linked with the production CUDA unit on RTX 3060, RTX 4060 Ti, RTX 5080, RTX 5090.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `ng2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd ng1 && bash run.sh "$sm" 765123 7 > replay.csv )
( cd ng2 && bash run.sh "$sm" 433233 11 > replay.csv )
~~~
