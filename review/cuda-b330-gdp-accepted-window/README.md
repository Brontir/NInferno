# Commit the NemoChonk GDP window alongside accepted step expansion

## Problem and scope

The positive-prefix branch in gdp_verify_fold launches one grid to restore the convolution window and another to expand accepted replay records. The two grids use different input planes and disjoint outputs. Both must finish before the next scan.

## Implementation

Use one grid for the split regime with fewer than 256 token-head pairs and two to four Householder steps. The additional CTAs commit the three taps. The preceding CTAs expand the saved Q, K, V, beta and decay with the original arithmetic. All window inputs for one channel are read by its owner before any store so a source slot can also be the destination. The zero-prefix copy, long expansion and recurrent update are unchanged.

## Verification

The harness feeds the same saved plane for both logits and convolution outputs, as in replay. Compare Q/K/V and both FP32 arrays bitwise to the separate launches and check a host index and double precision gate oracle. Compare the entire two-slot convolution pool including untouched channels with host copies of the final three columns. Test in-place and distinct destinations. Extend the operator test to cross the split transition at 10 versus 11 accepted tokens with 24 heads.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 3.441 | 2.680 | 1.284× | 804/804 | 0 | 1.070× |
| RTX 3080 | 3.136 | 2.253 | 1.392× | 804/804 | 0 | 1.196× |
| RTX 4060 Ti | 2.594 | 1.952 | 1.329× | 804/804 | 0 | 1.113× |
| RTX 5080 | 2.352 | 1.870 | 1.258× | 804/804 | 0 | 1.058× |
| RTX 5090 | 2.299 | 1.755 | 1.309× | 804/804 | 0 | 1.212× |
| All | 2.729 | 2.077 | 1.314× | 4020/4020 | 0 | 1.058× |

Keys encode heads, Householder steps, value width, accepted length and separate destination (1) versus in-place (0). The gate checks apply to ordinary finite inputs. The measured unit ends before the recurrent commit. Validation restores the state before each arm. Graph replays reuse the slots.

CUDA 12.8.93. Isolated operators from `016320005cffdffbe23c87a0277f0f85c59404f3` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events bracket graph replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 82217 and 9 pairs. The lowest primary ratio is on RTX 5080 at `24-4-64-10-0`.

Earlier screen on three GPUs for a scalar shift gave 2.607 to 1.929 µs, 1.351×, 1188/1188 at 1.05× or better, 0 slower, minimum 1.132×. A four-element window packet gave 2.607 to 1.924 µs, 1.355×, 1188/1188 at 1.05× or better, 0 slower, minimum 1.142×. The scalar path needs no new alignment contract and reuses the original copy logic. The short baseline is unchanged by the long expansion proposal #2881. The confirmation adds more head counts, every length through twelve and selected longer prefixes where the split condition holds. The standalone harness inlines the tap selection and retains the Q plane even when the subsequent scan can ignore it.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `gd2` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd gd && bash run.sh "$sm" 87816 5 > replay.csv )
( cd gd2 && bash run.sh "$sm" 82217 9 > replay.csv )
~~~
