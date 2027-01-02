# Gather both MTP tail vectors and all three M-RoPE axes together

## Problem and scope

In a multimodal final chunk of the earlier Qwen 3.x MTP block, the proposal needs the last residual, the last normalized column and three separate M-RoPE coordinates. The current eager path issues two vector copies and three scalar copies. Measure the sum of those transfers against one gather. The real path interleaves them with projections, which are outside this timing.

## Implementation

Assign a thread per BF16 feature and have the first three threads also fetch the axis words. Keep the final coordinates alive across the bulk scratch scope and mirror that allocation order in the workspace planner. This can increase the bulk high water by the alignment cost of the three words. Keep one-axis inputs on two copies plus a view. No change to Qwen4 or non-final chunks.

## Verification

Compare all BF16 payload bits, the three independently randomized coordinates and untouched padding. Case keys give hidden width and prompt length. The linked test also uses an odd hidden width.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 11.274 | 1.695 | 6.648× | 100/100 | 0 | 6.067× |
| RTX 3080 | 8.678 | 1.899 | 4.564× | 100/100 | 0 | 4.104× |
| RTX 4060 Ti | 15.447 | 2.467 | 6.237× | 100/100 | 0 | 5.650× |
| RTX 5080 | 17.989 | 3.019 | 5.961× | 100/100 | 0 | 5.840× |
| RTX 5090 | 17.228 | 2.911 | 5.919× | 100/100 | 0 | 5.736× |
| All | 13.618 | 2.337 | 5.820× | 500/500 | 0 | 4.104× |

Five eager transfers versus one grid at all tested widths and lengths.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Stream events bracket consecutive eager submissions. Eager time includes device idle bubbles due to host dispatch. This measures a warm stream on reused buffers, not cold DRAM bandwidth. Graph controls use one capture per arm and time replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 113359 and 11 pairs. The lowest primary ratio is on RTX 3080 at `1024-4096`.

Production uses eager submission. Graph replay is a control for dispatch overhead only. Both arms use warm buffers holding only the two source columns and the actual three-axis position span. These times omit projections, embedding and attention. An initial harness variable shadowed the test helper, failed compilation and was renamed before timing.

The branch test `tests/models/qwen3_5/test_mtp_final.cpp` passed as a standalone Linux CUDA executable linked with the production CUDA unit on RTX 2080 Ti, RTX 4060 Ti, RTX 5080, RTX 5090.

Outside the primary interval, 4.158 to 1.199 µs, 3.468×, 500/500 at 1.05× or better, 0 slower, minimum 2.707×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `ft3` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd ft2 && bash run.sh "$sm" 337509 7 > replay.csv )
( cd ft3 && bash run.sh "$sm" 113359 11 > replay.csv )
~~~
