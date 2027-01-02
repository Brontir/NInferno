# Build Qwen4 PLE inputs from resident prompt IDs

## Problem and scope

During Qwen4 prefill the chunk IDs have already reached the device. A second host loop reconstructs each PLE context word and uploads that table. There is also a state-slot kernel and a separate committed-count upload. Measure the combined cost of constructing and publishing those three inputs.

## Implementation

Pass two predecessor IDs by value. Derive a two- or three-word context for every token on device, and write the slot and length in the same grid. The host can still retain the last two IDs directly. Only use this when the spans match and neither host engram staging nor piece cuts need the CPU context. No new persistent allocation, parameter tuning or changes to the forward arithmetic.

## Verification

Compare every context word, committed count, slot and guard against an independent host calculation. Include one-token chunks, missing history and resumed prefixes. The case key gives length, offset within the prompt and n-gram width.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 10.298 | 2.347 | 4.384× | 104/104 | 0 | 2.314× |
| RTX 3060 | 14.922 | 2.633 | 5.667× | 104/104 | 0 | 2.686× |
| RTX 3080 | 13.961 | 2.489 | 5.569× | 104/104 | 0 | 2.442× |
| RTX 4060 Ti | 17.027 | 2.889 | 5.839× | 104/104 | 0 | 2.684× |
| RTX 4070 Ti | 13.816 | 2.445 | 5.633× | 104/104 | 0 | 2.664× |
| RTX 5080 | 14.667 | 2.959 | 4.968× | 104/104 | 0 | 2.623× |
| RTX 5090 | 9.874 | 2.585 | 3.826× | 208/208 | 0 | 1.435× |
| All | 12.802 | 2.609 | 4.897× | 832/832 | 0 | 1.435× |

All eligible lengths, including the shortest chunks.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Host steady clock with a drained stream before and after each group of identical calls, divided by the number of calls. This includes pageable staging, CPU setup and completion. CUDA events alone would omit some host work. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 922650 and 11 pairs. The lowest primary ratio is on RTX 5090 at `3-21375-3`.

For the predicted range of 512 or more tokens, 20.866 to 2.637 µs, 7.899×, 448/448 at 1.05× or better, 0 slower, minimum 1.878×. The control gives the old path a precomputed context. Both measurements omit the common ID upload, surrounding model calls and history save. Host eligibility checks and retaining two tail words are outside the timed interval. All confirming runs are included, including repeated GPU types. Host speed and PCIe affect the result.

The branch test `tests/models/qwen3_5/test_ple_inputs.cpp` passed as a standalone Linux CUDA executable linked with the production CUDA unit on RTX 2080 Ti, RTX 3060, RTX 4060 Ti, RTX 4070 Ti, RTX 5090.

Outside the primary interval, 8.228 to 2.589 µs, 3.168×, 832/832 at 1.05× or better, 0 slower, minimum 1.407×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `qc2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd qc1 && bash run.sh "$sm" 46257 7 > replay.csv )
( cd qc2 && bash run.sh "$sm" 922650 11 > replay.csv )
~~~
