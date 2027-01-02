# Copy the planes of a single paged KV fork together

## Problem and scope

For a partial tail at prefix capture or materialization, DeviceKVPagePool::copy_page submits a D2D copy for every plane. The head-major version submits a pitched copy each time. This can put hundreds of small submissions on the request path. The unit below is one page across all planes. It applies only when allocating and copying a tail.

## Implementation

Validate every plane before any launch. For 16 or more aligned planes of at most 64 KiB each, send 96 descriptors at a time by value. Split work across heads and 16-byte vectors. PageMajor copies a whole plane page as one row, HeadMajor takes the stride between heads and the narrower stride between pages. No change to allocation, physical index checks, self copies, host transfers or fallback.

## Verification

For each arm, compare the entire byte allocation with independent host copies including adjacent slots, source, padding and sentinel gaps. The confirmation harness runs the kernel and its dispatch checks with compact tensor metadata. The baseline uses the original CUDA runtime copy sequence. The integration test adds a 100-plane asymmetric page in both orders. It exercises crossing the descriptor boundary and validates the host records.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 157.014 | 6.243 | 25.168× | 120/120 | 0 | 8.231× |
| RTX 3060 | 205.327 | 8.466 | 24.239× | 120/120 | 0 | 5.610× |
| RTX 4060 Ti | 244.439 | 5.176 | 46.957× | 120/120 | 0 | 16.082× |
| RTX 5090 | 114.497 | 2.338 | 49.003× | 120/120 | 0 | 16.304× |
| All | 173.316 | 5.029 | 34.421× | 480/480 | 0 | 5.610× |

Cases encode layers, KV heads, head width, order (0 page, 1 head) and byte format (0 two 16-bit planes, 1 two byte planes and two FP16 scales, 2 byte K, nibble V and two scales). Confirmation uses five pages, copying 1 to 4, with up to 208 separate planes.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Stream events bracket consecutive eager submissions. Eager time includes device idle bubbles due to host dispatch. This measures a warm stream on reused buffers, not cold DRAM bandwidth. Graph controls use one capture per arm and time replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 983711 and 11 pairs. The lowest primary ratio is on RTX 3060 at `16-2-256-0-0`.

The prediction was 3× or more for small eager cases. Graph replay on the same active shapes gave 75.617 to 4.598 µs, 16.444×, 480/480 at 1.05× or better, 0 slower, minimum 3.737×. The unchanged fallback on both paths measured 78.334 to 78.175 µs, 1.002×, 1/96 at 1.05× or better, 35 slower, minimum 0.957×. The full control sweep below pools those two categories.

The complete `tests/test_kv_cache.cpp` source in this branch also passed as a standalone Linux CUDA executable on RTX 5080, RTX 5090. Linked the production core and device detection with the project board data. The first two standalone link attempts omitted device support and then the board facts dependency. Added the missing production units for this run.

Outside the primary interval, 76.063 to 7.373 µs, 10.315×, 481/576 at 1.05× or better, 35 slower, minimum 0.957×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `pg2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd pg1 && bash run.sh "$sm" 771 5 > replay.csv )
( cd pg2 && bash run.sh "$sm" 983711 11 > replay.csv )
~~~
