# Publish masked joint-prefill configurations in a single launch

## Problem and scope

In joint prefill with constrained outputs, each finishing masked request incurs one separate pageable upload to its own sampling slot after the mask has been submitted. Time configuration publication only. The unconstrained path has no such cost.

## Implementation

Collect the selected destinations and opaque SamplingConfig bytes into one by-value argument and write one lane per block on the original stream. Publish only marked lanes. A single record keeps its copy path. No new scratch buffer, CPU wait or change to the mask release protocol.

## Verification

Check all destination bytes including pointer fields, seed and padding, gaps and two guard slots against serial placement. Keys are count and order (0 ascending, 1 reversed, 2 shuffled).

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 8.469 | 2.423 | 3.495× | 42/42 | 0 | 1.466× |
| RTX 3080 | 9.280 | 2.418 | 3.844× | 21/21 | 0 | 1.598× |
| RTX 4060 Ti | 9.219 | 2.681 | 3.441× | 42/42 | 0 | 1.363× |
| RTX 5080 | 5.792 | 1.574 | 3.680× | 21/21 | 0 | 1.567× |
| RTX 5090 | 5.442 | 1.938 | 2.808× | 39/42 | 3 | 0.952× |
| All | 7.471 | 2.226 | 3.357× | 165/168 | 3 | 0.952× |

All groups of two through eight masked outputs.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Host steady clock with a drained stream before and after each group of identical calls, divided by the number of calls. This includes pageable staging, CPU setup and completion. CUDA events alone would omit some host work. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 312169 and 11 pairs. The lowest primary ratio is on RTX 5090 at `2-0`.

For the predicted range of four through eight active masks, 9.553 to 2.229 µs, 4.294×, 120/120 at 1.05× or better, 0 slower, minimum 1.739×. One-record controls exercise the copy fallback including packing. The confirmation includes all repeated board runs. Excludes mask construction, mask transfer, the common request lookup and the sampling kernel. The winning margin for short groups depends on host staging overhead.

The branch test `tests/models/qwen3_5/test_mask_configs.cpp` passed as a standalone Linux CUDA executable linked with the production CUDA unit on RTX 3060, RTX 3080, RTX 4060 Ti, RTX 5080, RTX 5090.

Outside the primary interval, 1.676 to 1.704 µs, 0.982×, 0/24 at 1.05× or better, 22 slower, minimum 0.962×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `ma2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd ma1 && bash run.sh "$sm" 34551 7 > replay.csv )
( cd ma2 && bash run.sh "$sm" 312169 11 > replay.csv )
~~~
