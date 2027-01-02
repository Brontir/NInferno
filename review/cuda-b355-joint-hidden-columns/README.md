# Move selected joint prompt columns in one launch

## Problem and scope

After a joint prefill Qwen and the shared dense, Gemma and Nemotron path each pick one final hidden column per completed prompt. Gemma first scatters output columns and Nemotron also gathers the first draft states. Each site currently submits an individual D2D copy per column. This measures a single gather or scatter at those boundaries. It does not time the head, sampler or whole prompt.

## Implementation

Pass the selected source and destination pairs to one grid on the same stream. The hidden and MTP buffers are distinct. The sites retain their existing slice validation and order, including holes where a request continues. The launch uses aligned 16-byte vectors. Singletons, misalignment and widths above 64 KiB keep the individual copies. The Program currently supports at most eight requests.

## Verification

For both arms compare source, destination, every skipped column and the guards to independent host copies. The timed arm includes descriptor construction from the selected addresses. Common Tensor views and request selection are outside the timing.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 4060 Ti | 7.657 | 1.504 | 5.093× | 120/120 | 0 | 2.532× |
| RTX 5080 | 13.871 | 3.017 | 4.612× | 120/120 | 0 | 2.312× |
| RTX 5090 | 13.699 | 3.007 | 4.561× | 120/120 | 0 | 2.306× |
| All | 11.331 | 2.389 | 4.750× | 360/360 | 0 | 2.306× |

The key is hidden width, selected columns, direction (0 gather, 1 scatter), spacing. The primary confirmation contains every measured eager active size inside the current concurrency cap (2, 3, 4, 5 and 8). Spacing 1 is contiguous and 32 picks an arbitrary position in each group of 32. The larger probe widths belong to stress tests.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Stream events bracket consecutive eager submissions. Eager time includes device idle bubbles due to host dispatch. This measures a warm stream on reused buffers, not cold DRAM bandwidth. Graph controls use one capture per arm and time replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 100825 and 11 pairs. The lowest primary ratio is on RTX 5090 at `8192-2-0-1`.

The complete `tests/models/qwen3_5/test_prompt_columns.cpp` source in this branch also passed as a standalone Linux CUDA executable on RTX 2080 Ti, RTX 3080, RTX 4060 Ti, RTX 5080, RTX 5090. This exercises the compiled launcher in both directions and the byte fallback. The original 4–16 prediction overestimated the production concurrency cap. Restricting that band to 4–8 gives 15.505 to 2.388 µs, 6.502×, 216/216 at 1.05× or better, 0 slower, minimum 4.571×. The table includes 2 and 3 as well. Graph replay on all active sizes gives 3.955 to 2.029 µs, 1.949×, 314/360 at 1.05× or better, 16 slower, minimum 0.973×. These calls run during eager prefill. The pooled control below includes graph replay, the fallback and sizes beyond eight.

Outside the primary interval, 10.684 to 2.386 µs, 4.478×, 890/1092 at 1.05× or better, 116 slower, minimum 0.973×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `jt2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd jt1 && bash run.sh "$sm" 442210 7 > replay.csv )
( cd jt2 && bash run.sh "$sm" 100825 11 > replay.csv )
~~~
