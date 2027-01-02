# Initialize the repetition and resumed-answer histogram from short token blocks

## Problem and scope

Before prefill a request using repetition penalties or a resumed answer with penalties may upload an entire mostly empty vocabulary histogram. Measure one lane installation at V ≥ 65536 and one to 4096 IDs. The default request without penalties has no such cost or change.

## Implementation

Clear only the destination lane and pass at most 768 IDs per launch by value. Atomic OR marks prompt presence. Atomic add counts generated occurrences. These commute because the count cannot reach bit 30 in this bounded path. Invalid IDs are skipped just as in the original loop. Preserve the CPU path outside the bound, the consumer layout, sampling configuration and empty-input behavior.

## Verification

Compare all three lanes byte-for-byte against the serial count builder. Cover invalid negative and out-of-range IDs, repeated tokens across blocks and a token shared by the prompt and answer. Case keys give vocabulary, total IDs and distribution (prompt only, repeated across split, answer only, invalid IDs mixed into both).

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 2080 Ti | 105.004 | 7.676 | 13.685× | 240/240 | 0 | 2.482× |
| RTX 3080 | 94.813 | 7.664 | 12.351× | 240/240 | 0 | 2.281× |
| RTX 4060 Ti | 60.951 | 7.050 | 8.626× | 240/240 | 0 | 1.784× |
| RTX 5080 | 34.907 | 7.577 | 4.606× | 239/240 | 0 | 1.048× |
| RTX 5090 | 38.123 | 4.596 | 8.297× | 240/240 | 0 | 1.753× |
| All | 60.455 | 6.791 | 8.896× | 1199/1200 | 0 | 1.048× |

The primary table measures the whole operation, including host fill and transfer in the baseline.

CUDA 12.8.93. Isolated operators from `5860d1f0203847c7fbde28cd0f57d7e5bf802da5` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. Host steady clock with a drained stream before and after each group of identical calls, divided by the number of calls. This includes pageable staging, CPU setup and completion. CUDA events alone would omit some host work. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 819155 and 11 pairs. The lowest primary ratio is on RTX 5080 at `65536-4095-3`.

A 512-ID initial screen and repeat met the target but the last block was launch-bound at small vocabularies. The next screen and independent confirmation use 768 IDs per launch, still under the older parameter limit. The earlier attempts are included.

Against just the upload of a ready-made dense host table, the complete patch gives 54.429 to 7.064 µs, 7.707×, 1192/1200 at 1.05× or better, 8 slower, minimum 0.850×. The unchanged fallback with full setup gives 25.114 to 25.109 µs, 1.000×, 10/340 at 1.05× or better, 195 slower, minimum 0.900×. The final control aggregate mixes both scopes and also includes the prepared-table comparison on fallback shapes. Transfer savings depend on PCIe, host staging and CPU speed. No model or end-to-end inference measurement.

The branch test `tests/models/qwen3_5/test_penalty_counts.cpp` passed as a standalone Linux CUDA executable linked with the production CUDA unit on RTX 3060, RTX 3080, RTX 5080, RTX 5090.

Outside the primary interval, 40.309 to 11.255 µs, 3.581×, 1203/1880 at 1.05× or better, 533 slower, minimum 0.553×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `pe4` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd pe1 && bash run.sh "$sm" 774872 7 > replay.csv )
( cd pe2 && bash run.sh "$sm" 113662 11 > replay.csv )
( cd pe3 && bash run.sh "$sm" 31887 7 > replay.csv )
( cd pe4 && bash run.sh "$sm" 819155 11 > replay.csv )
~~~
