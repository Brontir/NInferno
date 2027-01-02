# Assemble Nemotron joint MTP inputs from resident IDs

## Problem and scope

In joint Nemotron H prefill with MTP, the head consumes tokens one place ahead of the target inside each row. The old code builds and uploads the shifted array, sets a scalar selector separately and patches each drawn token with a device copy. Time the preparation of those inputs, including the host shift and the indices of finishing rows.

## Implementation

Use the IDs already in PrefillTextCall. Give the grid one end descriptor per row in prompt order. Interior positions read their successor. A finishing row ends with its sampled ID, a partial row with the next host ID. Thread zero initializes the row selector before the head consumes it. The binding builder only records the pointer. Neither the attention binding nor the later hidden-column gather changes.

## Verification

Build an independent sequence while generating random row splits. Validate all outputs, selector and guards including singletons and the final token of the final row. Keys give total tokens, batch size and completion mode. The production test mixes continuing and finishing rows.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 8.966 | 2.783 | 3.223× | 160/160 | 0 | 1.257× |
| RTX 3060 | 13.580 | 2.760 | 4.927× | 160/160 | 0 | 1.909× |
| RTX 3080 | 11.535 | 2.419 | 4.757× | 160/160 | 0 | 1.607× |
| RTX 4060 Ti | 13.892 | 2.789 | 4.964× | 320/320 | 0 | 1.905× |
| RTX 4070 Ti | 10.756 | 2.242 | 4.783× | 160/160 | 0 | 1.893× |
| RTX 5080 | 12.830 | 3.254 | 3.946× | 160/160 | 0 | 1.812× |
| RTX 5090 | 23.123 | 11.433 | 2.022× | 280/320 | 37 | 0.729× |
| All | 13.950 | 3.724 | 3.741× | 1400/1440 | 37 | 0.729× |

All four completion patterns with two to eight rows and 8–16384 tokens in total.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Host steady clock with a drained stream before and after each group of identical calls, divided by the number of calls. This includes pageable staging, CPU setup and completion. CUDA events alone would omit some host work. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 617237 and 11 pairs. The lowest primary ratio is on RTX 5090 at `19-8-3`.

Confirmations include repeat hosts of the same board type. All regressions are in mode 3, with no samples to patch. Speedups depend on CPU staging and device-copy latency. The original prediction for four or more finishing rows with mode 0 gives 29.035 to 3.886 µs, 7.465×, 216/216 at 1.05× or better, 0 slower, minimum 2.899×. The time excludes producing the IDs, building the unchanged attention views, running the head and gathering its outputs.

- Mode 0 (all finish), 23.785 to 3.815 µs, 6.234×, 360/360 at 1.05× or better, 0 slower, minimum 2.031×.
- Mode 1 (alternating), 16.730 to 3.777 µs, 4.421×, 360/360 at 1.05× or better, 0 slower, minimum 1.386×.
- Mode 2 (last only), 11.969 to 3.747 µs, 3.190×, 360/360 at 1.05× or better, 0 slower, minimum 1.127×.
- Mode 3 (none finish), 7.950 to 3.562 µs, 2.229×, 320/360 at 1.05× or better, 37 slower, minimum 0.729×.

The branch test `tests/models/qwen3_5/test_mtp_prompt.cpp` passed as a standalone Linux CUDA executable linked with the production CUDA unit on RTX 3060, RTX 3080, RTX 4060 Ti, RTX 4070 Ti, RTX 5090.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `mx2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd mx1 && bash run.sh "$sm" 43111 7 > replay.csv )
( cd mx2 && bash run.sh "$sm" 617237 11 > replay.csv )
~~~
