# Gather four Flash-Next trigram heads with five warps

## Problem and scope

Flash-Next uses 160 features per trigram head. One warp per head makes a second dependent pass for the last 32 channels. The table may be on the GPU, in mapped host memory or staged from disk.

## Implementation

Map 40 consecutive threads to each head. A CTA reads four heads with five warps. Keep the same hash, weight decoder and BF16 conversion. Require explicit device placement, sixteen heads, 160 features, three tokens of history, BF16 output and up to 32 columns. Other shapes and automatic, mapped or disk placement stay on the original code. No pointer query is needed inside a graph.

## Verification

Compare all BF16 bits against host window reconstruction, direct integer remainder and an independent scalar decoder for IQ4_NL, Q5_1, Q8 and BF16. The production gather_case also passed at 1, 3, 7, 32, 33 and 65 columns in all four formats on RTX 3060, 3080, 4060 Ti and 5090, each with device and mapped tables. A standalone main substitutes the device probe and weight-walk stub. The engine sources including both consumers of prepare.h passed MSVC syntax checks with the compatibility preinclude.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 2.158 | 1.704 | 1.267× | 120/120 | 0 | 1.164× |
| RTX 3090 | 2.162 | 1.745 | 1.240× | 120/120 | 0 | 1.136× |
| RTX 4070 Ti | 1.652 | 1.339 | 1.233× | 120/120 | 0 | 1.120× |
| RTX 5070 Ti | 3.112 | 2.443 | 1.274× | 120/120 | 0 | 1.146× |
| RTX 5090 | 1.839 | 1.447 | 1.270× | 120/120 | 0 | 1.152× |
| All | 2.133 | 1.697 | 1.256× | 600/600 | 0 | 1.120× |

Key fields are column count, context form (0 materialized, 1 chain, 2 tree), and table format (0 IQ4_NL, 1 Q5_1, 2 Q8, 3 BF16). The repeat uses a generated table with 131072 rows. The timing concerns repeated reads of the selected rows. A cold production-size model table has a different working set.

CUDA 12.8.93. Isolated operators from `016320005cffdffbe23c87a0277f0f85c59404f3` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events bracket graph replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 61821 and 9 pairs. The lowest primary ratio is on RTX 4070 Ti at `24-0-2`.

The original smaller-table screen on RTX 3080 and 4060 Ti gave 1.911 to 1.553 µs, 1.231×, 144/144 at 1.05× or better, 0 slower, minimum 1.122× for the packed heads. The fifth-warp tail variant gave 1.911 to 1.550 µs, 1.233×, 144/144 at 1.05× or better, 0 slower, minimum 1.118× and one CTA per head gave 1.911 to 1.649 µs, 1.159×, 130/144 at 1.05× or better, 6 slower, minimum 0.968×. I chose contiguous packets to avoid the extra tail mapping.

The same change on mapped host tables gave 17.059 to 16.603 µs, 1.027×, 303/540 at 1.05× or better, 144 slower, minimum 0.249×. On RTX 5090 even the short mapped range measured 4.077 to 4.878 µs, 0.834×, 22/72 at 1.05× or better, 44 slower, minimum 0.355×. The patch excludes these cases. No large-table PCIe gain is claimed. The device-only control above 32 columns is also excluded.

Outside the primary interval, 5.537 to 4.506 µs, 1.229×, 444/480 at 1.05× or better, 3 slower, minimum 0.945×.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `tg2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. For the operator check, use this PR checkout. Replace main in tests/ops/test_qwen4_ple.cpp with state-test/entry.txt, copy the probe and script from state-test/ and include the directory with the CMake-generated registry rows on the nvcc command line.

~~~bash
sm=86
( cd tg1 && bash run.sh "$sm" 51899 7 > replay.csv )
( cd tgpc && bash run.sh "$sm" 53818 7 > replay.csv )
( cd tg2 && bash run.sh "$sm" 61821 9 > replay.csv )
~~~
