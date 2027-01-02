# Move a short DFlash cyclic KV frontier in one grid

## Problem and scope

When a DFlash state image has only a short live prefix, CyclicKVCache::copy_slot_from copies its codes and optional scales with up to four pitched transfers per layer. Measure the D2D local ring operation, excluding all other state, device allocation and the rest of the model.

## Implementation

Reuse live_boxes and the checked source and destination geometry. Pass the layer pointers as a small kernel argument. A CTA reads a stripe for one head on one K or V plane, with an independent FP16 strip for int8 scales. The path accepts aligned 2–16 layer, multi-head, partial rings through 64 tokens and head dimensions up to 256. Full slots, zero rows, other shapes and host transfers retain the original behavior.

## Verification

For each arm, compare the entire byte allocation with independent host copies including adjacent slots, source, padding and sentinel gaps. The confirmation harness runs the kernel and its dispatch checks with compact tensor metadata. The baseline uses the original CUDA runtime copy sequence. The integration test checks the direct local copy, complete state copy, host roundtrip and untouched padding for both formats, now also at 3, 63 and 65. In the first screening run two longer graph cells were below parity. The full screen CSV is retained.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 26.614 | 2.727 | 9.757× | 122/122 | 0 | 3.064× |
| RTX 3060 | 34.288 | 2.465 | 13.901× | 122/122 | 0 | 2.961× |
| RTX 4060 Ti | 42.779 | 2.789 | 15.215× | 122/122 | 0 | 4.800× |
| RTX 5090 | 19.511 | 1.369 | 14.266× | 122/122 | 0 | 4.516× |
| All | 29.542 | 2.251 | 13.099× | 488/488 | 0 | 2.961× |

Case keys give layers, heads, dimension, live rows, int8 and padded capacity. Confirmation includes the five-layer, eight-head, D128, 2048-row layout as well as short-pitch layouts. The active frontier is 1–64. A length of 65 stays on the original code.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Stream events bracket consecutive eager submissions. Eager time includes device idle bubbles due to host dispatch. This measures a warm stream on reused buffers, not cold DRAM bandwidth. Graph controls use one capture per arm and time replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 53222 and 11 pairs. The lowest primary ratio is on RTX 3060 at `8-8-128-64-0-256`.

The prediction was 3× or more for small eager cases. Graph replay on the same active shapes gave 13.487 to 2.328 µs, 5.795×, 488/488 at 1.05× or better, 0 slower, minimum 1.563×. The unchanged fallback on both paths measured 19.919 to 19.939 µs, 0.999×, 0/144 at 1.05× or better, 58 slower, minimum 0.930×. The full control sweep below pools those two categories.

The complete `tests/models/qwen3_5/test_state_image.cpp` source in this branch also passed as a standalone Linux CUDA executable on RTX 5080, RTX 5090. Linked the production core and device detection with the project board data. The first two standalone link attempts omitted device support and then the board facts dependency. Added the missing production units for this run.

Outside the primary interval, 14.740 to 3.798 µs, 3.882×, 488/632 at 1.05× or better, 58 slower, minimum 0.930×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `cy2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd cy1 && bash run.sh "$sm" 876 5 > replay.csv )
( cd cy2 && bash run.sh "$sm" 53222 11 > replay.csv )
~~~
