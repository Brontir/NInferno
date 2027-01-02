# Retain joint prefill frontiers alongside the per-request finite check

## Problem and scope

Joint prefill retains the exact frontier of each sequence, and possibly one or two future checkpoint columns. The head outputs for finishing requests also need the existing numerical fault scan. Today each retained column gets an independent D2D transfer before the scan. Unlike the pre-head gather in #2958, these are persistent, noncontiguous destinations after the model returns, including requests that did not finish.

## Implementation

Build a bounded list of source and destination pairs after settling each state fork. One grid copies the BF16 bits and scans the independent packed head rows for NaN and infinity. Use the existing sticky per-row mapped flags, with the same relaxed store. No scan when nothing finishes. Keep the ordinary NumericStatus check if debug injection is configured or its input is not the expected contiguous BF16 layout. Feature copies and host egress do not change.

## Verification

Check all payloads and gaps on a random destination permutation. Before timing finite inputs, inject infinities and NaNs at both ends of alternating head rows and verify mapped statuses after synchronization, including unexamined rows. The key is hidden width, sequence count, layout (0 no future stops, 1 one per row, 2 two per row for up to four rows), and finishing count. The synthetic grid varies retained and checked counts independently to stress the primitive. Some combinations need more capture slots than a given engine plan has.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 18.827 | 2.018 | 9.335× | 630/630 | 0 | 2.105× |
| RTX 3080 | 14.595 | 2.212 | 6.595× | 630/630 | 0 | 1.457× |
| RTX 4060 Ti | 28.423 | 2.687 | 10.445× | 630/630 | 0 | 2.360× |
| RTX 5080 | 30.745 | 3.100 | 9.932× | 630/630 | 0 | 2.271× |
| RTX 5090 | 28.845 | 2.957 | 9.766× | 630/630 | 0 | 2.277× |
| All | 23.340 | 2.560 | 9.099× | 3150/3150 | 0 | 1.457× |

All rows, layouts and completion counts on the confirmation grid.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Eager stream events bracket a batch of repeated calls, including any device idle bubbles due to submission. The buffers are warm. Timings use finite head values. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 887949 and 11 pairs. The lowest primary ratio is on RTX 3080 at `1024-2-0-0`.

On at least four sequences, 28.645 to 2.563 µs, 11.153×, 2250/2250 at 1.05× or better, 0 slower, minimum 2.921×. Without future checkpoints, 14.199 to 2.543 µs, 5.571×, 1050/1050 at 1.05× or better, 0 slower, minimum 1.457×. The baseline uses the existing tiled finite checker and mapped host memory. Time includes constructing the pointer list, the transfers and the numerical scan. It excludes common view validation, clearing the host flags, settling forks, copying features and transferring the sampler result. Repeated host types in the screen are retained. The standalone test first submitted three finishing rows with only two saved tails and correctly tripped the extent guard. The corrected test supplies the third tail and verifies it as well.

The branch test `tests/models/qwen3_5/test_retain_prefill.cpp` passed as a standalone Linux CUDA executable linked with the production CUDA unit on RTX 3060, RTX 3080, RTX 4060 Ti, RTX 4070 Ti. Additional passes on RTX 5060 Ti, RTX 5080, RTX 5090.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `rt2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd rt1 && bash run.sh "$sm" 88215 7 > replay.csv )
( cd rt2 && bash run.sh "$sm" 887949 11 > replay.csv )
~~~
