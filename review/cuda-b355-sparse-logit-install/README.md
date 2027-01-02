# Publish sparse request logit offsets in the destination lane

## Problem and scope

When a request supplies logit_bias, install_sampling expands it into V host floats and transfers the full table to the lane. This is a one-time request action before prefill. Measure the installation of one table with 1–256 overrides and V ≥ 65536. The decode sampler and its dense layout stay unchanged.

## Implementation

Zero the device lane on the existing stream. Pass the offsets by value. For each token only the final occurrence stores the supplied float. Scan later positions from the end so the active threads in a warp read the same entry in each iteration. Validate IDs before touching that lane. No extra storage. Larger lists and smaller vocabularies retain the old setup.

## Verification

Check the bits of every float in the lane and two neighbour lanes against sequential host assignment, including duplicate tokens crossing warp boundaries, negative zero and both extremes. Case keys give public tokens, entry count and distribution (uniform, repeated five, one token).

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 105.044 | 6.509 | 16.134× | 144/144 | 0 | 2.267× |
| RTX 3080 | 87.478 | 5.779 | 15.050× | 144/144 | 0 | 2.443× |
| RTX 4060 Ti | 60.643 | 5.274 | 11.470× | 144/144 | 0 | 2.360× |
| RTX 5080 | 34.342 | 6.201 | 5.539× | 144/144 | 0 | 1.309× |
| RTX 5090 | 37.608 | 3.598 | 10.451× | 144/144 | 0 | 1.817× |
| All | 59.079 | 5.360 | 11.002× | 720/720 | 0 | 1.309× |

The primary table measures the whole operation, including host fill and transfer in the baseline.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Host steady clock with a drained stream before and after each group of identical calls, divided by the number of calls. This includes pageable staging, CPU setup and completion. CUDA events alone would omit some host work. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 161244 and 11 pairs. The lowest primary ratio is on RTX 5080 at `65536-255-0`.

The first two runs used a forward scan starting at each thread’s own next element. It serialized constant reads and lost to the existing code on large lists (including a 0.41× result). The reversed scan retains the same domain. Runs 1–3 are included as exploratory data.

Against just the upload of a ready-made dense host table, the complete patch gives 54.733 to 5.629 µs, 9.723×, 720/720 at 1.05× or better, 0 slower, minimum 1.218×. The unchanged fallback with full setup gives 25.221 to 25.270 µs, 0.999×, 2/225 at 1.05× or better, 114 slower, minimum 0.925×. The final control aggregate mixes both scopes and also includes the prepared-table comparison on fallback shapes. Transfer savings depend on PCIe, host staging and CPU speed. No model or end-to-end inference measurement.

The branch test `tests/models/qwen3_5/test_sparse_bias.cpp` passed as a standalone Linux CUDA executable linked with the production CUDA unit on RTX 3060, RTX 3080, RTX 5080, RTX 5090.

Outside the primary interval, 40.367 to 10.106 µs, 3.993×, 724/1170 at 1.05× or better, 330 slower, minimum 0.593×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `bi4` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd bi1 && bash run.sh "$sm" 774871 7 > replay.csv )
( cd bi2 && bash run.sh "$sm" 553217 11 > replay.csv )
( cd bi3 && bash run.sh "$sm" 66240 7 > replay.csv )
( cd bi4 && bash run.sh "$sm" 161244 11 > replay.csv )
~~~
