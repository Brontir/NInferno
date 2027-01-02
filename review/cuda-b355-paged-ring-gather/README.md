# Batch fragmented sliding-ring transfers and resets across all planes

## Problem and scope

A fragmented paged ring uses a 3D runtime copy or memset per run and plane. A prefill split can move a ring to another slot. A fill initializes or invalidates owned pages. For a fine-grained FP8 ring, each K and V payload also brings a separate submission per FP32 scale strip. This measures one operation over the full ring, with copy and fill equally weighted. They share one dispatch and are counted together.

## Implementation

Retain row_copies and its coalescing. Batch four or more runs, up to 96 pages, with at most 1 MiB per run across all planes. Require complete pages on a uniform contiguous layer layout. Map threads over the K and V vectors and optional 256-byte scale strips, with one grid slice per head and layer on each mapped page. Each slot owns disjoint pages. Partial runs, wider or adjacent copies, nonpaged rings and host transfers retain the original behavior.

## Verification

Compare all bytes with independent CPU copies or fills. Also interleave the pages of three slots in the production fixture, then copy and fill the middle slot. Check the owning slot and both neighbours. The first test run caught an omitted expected tag on the neighbour in that new fixture. The second uses the same tag for the reference as for initialization.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 68.619 | 19.683 | 3.488× | 82/82 | 0 | 1.552× |
| RTX 3080 | 74.389 | 8.907 | 8.336× | 82/82 | 0 | 2.042× |
| RTX 4060 Ti | 76.947 | 6.942 | 11.021× | 82/82 | 0 | 1.612× |
| RTX 5080 | 79.491 | 4.003 | 19.675× | 82/82 | 0 | 6.073× |
| RTX 5090 | 73.949 | 3.416 | 21.705× | 82/82 | 0 | 6.532× |
| All | 74.590 | 6.986 | 10.648× | 410/410 | 0 | 1.552× |

Case keys encode layers, heads, dimension, pages, FP8 flag and pages per run. Confirmation reverses disjoint page runs. For both operations the baseline uses the original 3D descriptors on the same GPU. Timings start after the plan and list of runs are available.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events cover eager submissions, including stream gaps due to submission overhead. The buffers are reused after warm-up. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 82864 and 11 pairs. The lowest primary ratio is on RTX 3060 at `16-2-128-7-0-1`.

The complete `tests/models/qwen3_5/test_state_image.cpp` source in this branch also passed as a standalone Linux CUDA executable on RTX 3060, RTX 3080, RTX 4070 Ti, RTX 5080, RTX 5090. Linked the production core and device detection with the project board data. The original 3× prediction was for FP8, which measured 91.877 to 6.114 µs, 14.991×, 250/250 at 1.05× or better, 0 slower, minimum 2.267×. The table includes BF16. Copy alone gave 87.449 to 8.146 µs, 10.723×, 205/205 at 1.05× or better, 0 slower, minimum 1.552×. Fill alone gave 63.622 to 5.991 µs, 10.573×, 205/205 at 1.05× or better, 0 slower, minimum 1.563×. The confirmation runs the unchanged fallback for the remaining controls. The raw first screen includes the wide cells below parity that motivated the payload bound.

Outside the primary interval, 52.142 to 52.128 µs, 0.999×, 6/250 at 1.05× or better, 130 slower, minimum 0.915×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `rr2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd rr1 && bash run.sh "$sm" 855521 7 > replay.csv )
( cd rr2 && bash run.sh "$sm" 82864 11 > replay.csv )
~~~
