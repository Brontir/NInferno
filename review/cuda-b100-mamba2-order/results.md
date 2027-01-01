# Programmatic dependency replay

The direct chains have eight launches sharing recurrent state. Each result is checked against eight launches separated by explicit stream synchronizations. The convolution chains have eight convolution and scan pairs. Counts are individual graph replays. The delayed copy is an independent producer of recurrent state.

| Phase | GPU | Arm | Direct Y or state mismatch¹ | With conv | Delayed copy |
|---|---|---|---:|---:|---:|
| diag | RTX 5070 Ti | ship | 48/72 | 0/72 | — |
| diag | RTX 5070 Ti | stock | 0/72 | 0/72 | — |
| diag | RTX 5080 | ship | 48/72 | 0/72 | — |
| diag | RTX 5080 | stock | 0/72 | 0/72 | — |
| fixed | RTX 3090 | ship | 0/120 | 0/120 | 0/40 |
| fixed | RTX 3090 | stock | 0/120 | 0/120 | 0/40 |
| fixed | RTX 4070 Ti | ship | 0/120 | 0/120 | 0/40 |
| fixed | RTX 4070 Ti | stock | 0/120 | 0/120 | 0/40 |
| fixed | RTX 5070 Ti | ship | 0/120 | 0/120 | 0/40 |
| fixed | RTX 5070 Ti | stock | 24/120 | 0/120 | 24/40 |
| fixed | RTX 5080 | ship | 0/120 | 0/120 | 0/40 |
| fixed | RTX 5080 | stock | 24/120 | 0/120 | 24/40 |
| repair | RTX 3090 | ship | 0/120 | 0/120 | 0/40 |
| repair | RTX 3090 | stock | 0/120 | 0/120 | 0/40 |
| repair | RTX 4070 Ti | ship | 0/120 | 0/120 | 0/40 |
| repair | RTX 4070 Ti | stock | 0/120 | 0/120 | 0/40 |
| repair | RTX 5070 Ti | ship | 0/120 | 0/120 | 0/40 |
| repair | RTX 5070 Ti | stock | 24/120 | 0/120 | 24/40 |
| repair | RTX 5080 | ship | 0/120 | 0/120 | 0/40 |
| repair | RTX 5080 | stock | 24/120 | 0/120 | 24/40 |

¹ Larger of the two error counts per length. See chains.csv for Y and state separately. The negative control reports stock and pre-fix failures, not speedup.

The new API defaults to ordinary ordering. The actual producer/consumer form opts into PDL. The two tables show isolated T4096 cold µs, geometric mean speedups for T≥256 and minimum over every length at H64 G8 B1.

## Standalone scan

| GPU | T4096 | Long cold | Long warm | Minimum |
|---|---:|---:|---:|---:|
| RTX 3090 | 2777.37 → 1819.93 | 1.515× | 1.534× | 0.995× |
| RTX 4070 Ti | 2906.86 → 1832.57 | 1.492× | 1.501× | 0.976× |
| RTX 5070 Ti | 4093.27 → 2395.60 | 1.634× | 1.669× | 0.998× |
| RTX 5080 | 2346.74 → 1375.21 | 1.634× | 1.679× | 0.995× |

## Convolution and dependent scan

| GPU | T4096 | Long cold | Long warm | Minimum |
|---|---:|---:|---:|---:|
| RTX 3090 | 2915.58 → 1904.12 | 1.485× | 1.495× | 0.957× |
| RTX 4070 Ti | 3156.22 → 2073.34 | 1.446× | 1.469× | 1.000× |
| RTX 5070 Ti | 4270.77 → 2573.06 | 1.636× | 1.652× | 0.952× |
| RTX 5080 | 2467.84 → 1497.09 | 1.614× | 1.646× | 1.001× |

## Scoped tests

- fpublic on RTX 3090 passed.
- fpublic on RTX 4070 Ti passed.
- fpublic on RTX 5070 Ti passed.
- fpublic on RTX 5080 passed.
- rpublic on RTX 3090 passed.
- rpublic on RTX 4070 Ti passed.
- rpublic on RTX 5070 Ti passed.
- rpublic on RTX 5080 passed.
