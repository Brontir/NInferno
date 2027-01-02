# Fill ragged joint prefill inputs from one packed ID upload

## Problem and scope

Joint prefill uses three or four separate pageable H2D uploads of IDs, cache positions, optional rotated positions, table rows or ring slots. Measure the combined input publication just before the model pass.

## Implementation

Store each row start, end, cache base, optional rotary delta and table selectors. Up to 768 IDs and eight requests, pass the row descriptors and token IDs directly to one kernel. Write each ID and derive its position from its owning span. Keep allocation order, references to unchanged position buffers, mask handling and ring copies in place. Longer calls expand on the host. There is no change to the standalone prompt path.

## Verification

For both arms check every output and unused gap against independently expanded host vectors. Include extreme uneven splits, nonzero bases, negative rotary shifts and the 768/769 boundary. The branch test additionally exercises the production host fallback.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 7.403 | 3.339 | 2.220× | 96/96 | 0 | 1.627× |
| RTX 3080 | 3.740 | 2.625 | 1.425× | 95/96 | 0 | 1.048× |
| RTX 5080 | 4.262 | 1.742 | 2.451× | 96/96 | 0 | 1.958× |
| RTX 5090 | 4.266 | 1.587 | 2.690× | 96/96 | 0 | 2.173× |
| All | 4.737 | 2.219 | 2.137× | 383/384 | 0 | 1.048× |

The key gives token count, batch and input set. Modes 1 and 2 cover Qwen without and with shifted positions. Mode 3 covers the shared path with state slots. Mode 0 is a singleton probe of a different path, outside this patch.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Host steady clock with a drained stream before and after each group of identical calls, divided by the number of calls. This includes pageable staging, CPU setup and completion. CUDA events alone would omit some host work. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 561324 and 11 pairs. The lowest primary ratio is on RTX 3080 at `256-8-1`.

The prediction of 3× was optimistic. The result is a secondary improvement. The baseline uses ready CPU vectors, giving no credit for eliminating the host position loops. Start after collecting per-row metadata. Cases beyond 768 compare the same upload helpers. Mode 0 is a separate exploratory kernel comparison. Those controls are pooled below.

The branch test `tests/models/qwen3_5/test_joint_inputs.cpp` passed as a standalone Linux CUDA executable linked with the production CUDA unit on RTX 3060, RTX 3080, RTX 4060 Ti, RTX 5080.

Outside the primary interval, 4.087 to 3.542 µs, 1.154×, 29/84 at 1.05× or better, 41 slower, minimum 0.983×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `ji2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd ji1 && bash run.sh "$sm" 28857 7 > replay.csv )
( cd ji2 && bash run.sh "$sm" 561324 11 > replay.csv )
~~~
