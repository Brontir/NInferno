# Load the complete short Mamba2 convolution stencil before its FMAs

## Problem and scope

NemotronH and NemoChonk both run a depthwise four-tap convolution between the projection and scan. Before the existing eight-token time tiling starts, each CTA can issue the entire row together. This avoids separate dependent groups of four loads, particularly the scalar tail on verification rounds.

## Implementation

Issue one aligned 64-bit weight packet per channel and all the independent raw column loads before the ordered shift register. Retain the original FMAs, SiLU, BF16 store, record and rolling state logic. Specialize 1–15 columns below the existing tile threshold. Require an immutable source and aligned weights. The previous kernels handle overlapping input, unusual weight alignment and longer sequences. The release and dependency wait remain in place. Cost is fifteen short kernel instantiations per build.

## Verification

Compare output bits against stock, check every element against a host four-tap FMA and exponential reference with 0.008 times max(1, absolute reference) tolerance, and compare the entire state and optional raw record bytewise against CPU copies. Test with and without bias, permuted slots, a padded projection and one to eight sequences. Each arm starts from a restored state for validation. Timed replay advances the rolling history. It measures the convolution alone with PDL helpers stubbed. PDL overlap with the neighboring projection and scan remains unmeasured.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 3.769 | 3.163 | 1.192× | 886/960 | 12 | 0.980× |
| RTX 3080 | 2.750 | 2.229 | 1.234× | 947/960 | 1 | 0.981× |
| RTX 4060 Ti | 2.566 | 2.121 | 1.210× | 943/960 | 0 | 1.014× |
| RTX 5080 | 2.165 | 1.637 | 1.322× | 958/960 | 0 | 1.028× |
| RTX 5090 | 2.150 | 1.596 | 1.347× | 959/960 | 0 | 1.042× |
| All | 2.621 | 2.081 | 1.259× | 4693/4800 | 13 | 0.980× |

Key fields are tokens per sequence, channels, batch, recording enabled and bias enabled. The harness uses the production kernel body with a renamed scalar conversion helper. All lengths in the proposed interval are included.

CUDA 12.8.93. Isolated operators from `016320005cffdffbe23c87a0277f0f85c59404f3` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events bracket graph replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 224711 and 11 pairs. The lowest primary ratio is on RTX 3060 at `12-10240-8-0-0`.

My initial four-column split attempt on lengths 4–15 gave 2.443 to 2.236 µs, 1.092×, 424/720 at 1.05× or better, 191 slower, minimum 0.670×. An eight-column alternative at 16+ gave 5.400 to 4.894 µs, 1.103×, 215/400 at 1.05× or better, 65 slower, minimum 0.812×. Splitting already short rows showed regressions. Instead the one-stencil version tested on lengths 1–15 gave 2.489 to 1.971 µs, 1.263×, 952/960 at 1.05× or better, 0 slower, minimum 1.016×. The larger five-GPU confirmation above uses a separate seed and the final template. It includes the slower cases, especially at larger batches.

Compiled the production CUDA unit for SM120a and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `mc3` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd mc && bash run.sh "$sm" 554880 5 > replay.csv )
( cd mc2 && bash run.sh "$sm" 830111 9 > replay.csv )
( cd mc3 && bash run.sh "$sm" 224711 11 > replay.csv )
~~~
