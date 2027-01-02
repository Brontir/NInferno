# Pair the BF16 gain boundary for full Mamba2 norm groups

## Problem and scope

Mamba2 gated RMS normalization uses a warp per group on aligned inputs. For full groups every lane has the same number of 16-byte packets. This includes the 512-feature NemotronH norm group.

## Implementation

Make the group extent constant for the two- and four-packet cases. Convert pairs of normalized values to BF16 before multiplying by the BF16 gain in pairs. Preserve the FP32 SiLU, FMA order, XOR tree, intermediate rounding point, PDL release and dependency wait. Only dense aligned groups of 512 and 1024 use this implementation. The grouped GDP input and all partial widths are unchanged.

## Verification

Compare all result bits with the existing warp kernel and check stock against an independent double sum with the BF16 pre-gain round and a 0.018 times max(1, absolute reference) tolerance. Include signed zeros and small gain values. The test uses a padded gate stride and covers batches of 1–512 columns. The repository test adds neighboring sizes and 8 groups with a nonzero offset.

| GPU | Stock µs | Patch µs | Paired speedup | ≥1.05× | <1× | Minimum |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 5.644 | 5.200 | 1.085× | 142/180 | 3 | 0.997× |
| RTX 3080 | 4.539 | 4.209 | 1.078× | 152/180 | 0 | 1.001× |
| RTX 4060 Ti | 3.583 | 3.291 | 1.088× | 175/180 | 1 | 0.997× |
| RTX 5080 | 3.742 | 3.319 | 1.127× | 179/180 | 0 | 1.014× |
| RTX 5090 | 2.581 | 2.327 | 1.110× | 176/180 | 0 | 1.025× |
| All | 3.886 | 3.540 | 1.098× | 824/900 | 4 | 0.997× |

Keys encode features per group, groups, columns and SM count. The SM count is diagnostic only. This is the norm kernel alone with the PDL helpers stubbed. Neither projection overlap nor model throughput was measured.

CUDA 12.8.93. Isolated operators from `016320005cffdffbe23c87a0277f0f85c59404f3` on generated data. After warmup, each sample shuffles the arms and repeats them in reverse order. CUDA events bracket graph replay. Average the two observations per arm, then take the median of paired ratios within each case. The two time columns are geometric means of the individual medians, in microseconds. The speedup is a separate geometric mean of the paired ratios with equal weight per case. The confirmation uses seed 891832 and 13 pairs. The lowest primary ratio is on RTX 3060 at `1024-24-512-28`.

The 1.15x prediction was optimistic. Stable gains here are smaller. In the first sweep on RTX 3070, 3090, 4070 Ti and 5070 Ti, constant bounds alone gave 4.962 to 4.641 µs, 1.069×, 204/240 at 1.05× or better, 0 slower, minimum 1.000×. Pairs with variable bounds gave 4.962 to 4.816 µs, 1.030×, 31/240 at 1.05× or better, 2 slower, minimum 0.998×. Combining them gave 4.962 to 4.537 µs, 1.093×, 214/240 at 1.05× or better, 0 slower, minimum 1.000×. In a separate screen, issuing all independent gate activations earlier gave 2.861 to 2.627 µs, 1.089×, 594/640 at 1.05× or better, 0 slower, minimum 1.003×, compared with 2.861 to 2.592 µs, 1.104×, 620/640 at 1.05× or better, 0 slower, minimum 1.004× for the original schedule with packed output. Shared-CTA and 256-wide alternatives remain in the screen only. The confirmation compiles the final template body and includes both selected group widths.

Compiled the production CUDA unit for SM86 and syntax-checked the modified C++ test with MSVC. No full CTest or model throughput claim.

## Replay

Run from this directory on a machine with CUDA 12.8.1 and Python 3. Use 75 on Turing, 86 on Ampere, 89 on Ada or 120a on Blackwell. `mn3` is the confirmation. The other folders contain screening attempts. A harness aborts if validation fails. Files in `raw` contain paired times for each tested GPU. The `included` column of `cells.csv` marks the primary observations. 

~~~bash
sm=86
( cd mn && bash run.sh "$sm" 201615 7 > replay.csv )
( cd mn2 && bash run.sh "$sm" 911512 9 > replay.csv )
( cd mn3 && bash run.sh "$sm" 891832 13 > replay.csv )
~~~
