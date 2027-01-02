# Advance short NemoChonk prompts directly in the selected GDP slot

## Problem and scope

The row-major short prefill fallback makes two full copies of the FP32 state around a GDN recurrence. At 24 heads each copy moves 1.5 MiB. The consumer gathers only the final Householder step of each token.

## Implementation

Specialize the existing verification loop to commit the full padded state as well. Load the selected slot on device. Launch one row at a time in ordinary stream order so a repeated slot observes the preceding update. Write only token-end readouts. Require the validated FP32 pool, row-major layout, at least two tokens and at most six expanded steps per row on the recurrent route. Decode, read-only verification, prompt pieces, forced chunked execution and longer calls retain their routes. Scratch capacity planning is unchanged.

## Verification

Compare the entire FP32 pool including unselected slots and every BF16 token-end readout bitwise with stock. Earlier positions have zero queries. Check that stock writes zero and the new kernel leaves a 0xc1c1 canary. The initial checker compared these intentionally different scratch cells and stopped. No times from it are used. The production op fixture also checks the FP64 recurrence, repeated slots, read-only verification, alias rejection and fallback cases. It passed 51 calls per run in 8 runs across 6 cards with the probe in the kit.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 67.407 | 32.912 | 2.048× | 189/189 | 0 | 1.515× |
| RTX 3080 | 35.175 | 19.260 | 1.827× | 189/189 | 0 | 1.426× |
| RTX 3090 | 34.524 | 19.259 | 1.793× | 189/189 | 0 | 1.476× |
| RTX 4060 Ti | 34.566 | 18.525 | 1.866× | 189/189 | 0 | 1.558× |
| RTX 4070 Ti | 27.258 | 15.096 | 1.805× | 189/189 | 0 | 1.488× |
| RTX 5080 | 22.569 | 13.708 | 1.647× | 189/189 | 0 | 1.321× |
| RTX 5090 | 18.824 | 11.754 | 1.601× | 189/189 | 0 | 1.303× |
| All | 31.783 | 17.727 | 1.793× | 1323/1323 | 0 | 1.303× |

Keys encode heads, tokens per row, steps, batch and repeated-slot mode. A zero mode selects distinct reversed slots. Use 64 live value rows out of 128, including full padded state updates. At 24 heads, three steps, two tokens and distinct slots the result was 36.630 to 19.258 µs, 1.902×, 35/35 at 1.05× or better, 0 slower, minimum 1.581×. The timing includes both original vectorized transfers and the staged or lanes kernel selected for the actual SM count. It excludes expansion, gather and host allocation.

CUDA 12.8.93. Isolated operators from `016320005cffdffbe23c87a0277f0f85c59404f3` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events bracket graph replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 73915 and 11 pairs. The lowest primary ratio is on RTX 5090 at `4-3-2-3-0`.

The wider ps3 run gave 30.566 to 16.739 µs, 1.826×, 189/189 at 1.05× or better, 0 slower, minimum 1.303× through six steps and 34.168 to 27.115 µs, 1.260×, 528/567 at 1.05× or better, 10 slower, minimum 0.952× beyond six. RTX 4060 Ti above six steps gave 36.920 to 31.066 µs, 1.189×, 69/81 at 1.05× or better, 5 slower, minimum 0.952×. The predeclared short limit keeps that entire regime on stock. The separate ps4 repeat uses the formatted production kernel with a different seed and additional heads, batches and alias patterns.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `ps4` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. For the separate op check, replace main in tests/ops/test_gated_delta_net.cpp on this branch with op-check/entry.txt. Copy the probe and script from op-check/, add the CMake-generated registry directory to the nvcc include paths and run the script from the source root. The standalone link drops unrelated op tests using section garbage collection.

~~~bash
sm=86
( cd ps3 && bash run.sh "$sm" 302377 5 > replay.csv )
( cd ps4 && bash run.sh "$sm" 73915 11 > replay.csv )
~~~
