# Advance Qwen4 PLE history in the single-token tap owner

## Problem and scope

Plain one-token decoding pays for a second grid barrier and repeats the gate calculation to update nine history planes. Each of the four streams already assigns exactly one lane to each sequence and channel. No other lane reads these state values.

## Implementation

After partial publication the tap owner reads the nine old values. It evaluates the current gate once, consumes planes 6, 3 and 0, updates the residual and advances the same nine positions. Keep the CTA barrier before shared memory reuse. Specialize only plain calls at 2048 and 2560 hidden width. Verification, parent trees and longer calls retain their original paths.

## Verification

Compare every output bit, all nine history planes, untouched slots and trailing bytes against the original. Separately compute dot products, RMS, signed gate, dilated convolution, residual and history in double precision on the host. Require absolute error below 0.0007 on every written value. Validate each arm from the same initial state. Graph timing then advances the same buffers as a continuing call. Inputs for checking and replay are generated.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 16.297 | 10.837 | 1.504× | 128/128 | 0 | 1.289× |
| RTX 3080 | 9.667 | 6.577 | 1.470× | 128/128 | 0 | 1.353× |
| RTX 4060 Ti | 9.343 | 6.950 | 1.344× | 128/128 | 0 | 1.092× |
| RTX 5080 | 7.307 | 4.746 | 1.540× | 128/128 | 0 | 1.200× |
| RTX 5090 | 7.045 | 4.250 | 1.658× | 128/128 | 0 | 1.555× |
| All | 9.460 | 6.308 | 1.500× | 640/640 | 0 | 1.092× |

Cases give hidden width, one row, sequences 1–8 and mode. Mode bits select in-place residuals, remapped slots and padded key/value stride. Check both Qwen4 and Flash-Next shapes. Timings cover the complete post operator on one resident history including the shift.

CUDA 12.8.93. Isolated operators from `016320005cffdffbe23c87a0277f0f85c59404f3` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events bracket graph replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 99817 and 11 pairs. The lowest primary ratio is on RTX 4060 Ti at `2048-1-5-3`. The FP64 oracle runs before graph timing. Repeated in-place replay changes the residual as well as history.

A first screen of the unrestricted shift gave 10.439 to 7.011 µs, 1.489×, 80/80 at 1.05× or better, 0 slower, minimum 1.143×. Keeping history live across both phases gave 9.508 to 5.838 µs, 1.629×, 70/70 at 1.05× or better, 0 slower, minimum 1.416× on the subset fitting one resident grid. That version cannot process the remaining waves without a fallback. The proposed single loop covers both, including the eight-sequence case on the 3060. The forecast was at least 1.15×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `de1` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd ple && bash run.sh "$sm" 1923 7 > replay.csv )
( cd de1 && bash run.sh "$sm" 99817 11 > replay.csv )
~~~
