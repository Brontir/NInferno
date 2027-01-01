# IQ2_S GateUp, fixed two-round production candidate

Each point times all eight schedules. A is ordinary R8 from #2442. P pairs gate
and up. On SM120 #2430 uses A below five tokens and P from five. U goes
through the proposed launcher. X is the corresponding direct screen body.
D and M use dynamic bounds at the original or eight-slot width. V and W
use full rows at the original width, staging one and two rows respectively.
The pilots and this phase have different labels and seeds. See each table.

## Uniform assignments, 256 experts

Times are geometric means of the per-width medians in microseconds.
The ratio labeled prior uses the faster of A and P within each trial.
The ratio labeled all uses the fastest per trial among the other seven
arms, including the equivalent X. It measures the opportunity left open.
The numerator is the prior time, so larger ratios are better.

| Device | Model | T | A | P | D | M | V | W | X | U | vs #2442 | vs #2430 | vs prior | vs all |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5070 Ti | Qwen4 | 3–4 | 53.307 | 53.207 | 45.105 | 45.349 | 44.148 | 44.247 | 44.189 | 44.204 | 1.206× | 1.206× | 1.204× | 0.997× |
| RTX 5070 Ti | Qwen4 | 5–80 | 209.129 | 177.737 | 163.364 | 163.361 | 159.035 | 157.996 | 158.060 | 158.042 | 1.323× | 1.125× | 1.125× | 0.999× |
| RTX 5070 Ti | Qwen3.6 MTP | 3–4 | 53.307 | 53.221 | 45.133 | 45.377 | 44.105 | 44.261 | 44.189 | 44.175 | 1.207× | 1.207× | 1.204× | 0.997× |
| RTX 5070 Ti | Qwen3.6 MTP | 5–80 | 209.147 | 177.666 | 163.377 | 163.345 | 159.013 | 158.024 | 158.028 | 158.001 | 1.324× | 1.124× | 1.124× | 0.999× |
| RTX 5080 | Qwen4 | 3–4 | 24.098 | 24.442 | 22.152 | 22.280 | 22.224 | 22.209 | 22.152 | 22.180 | 1.086× | 1.086× | 1.086× | 0.997× |
| RTX 5080 | Qwen4 | 5–80 | 91.836 | 81.811 | 79.791 | 79.795 | 79.125 | 78.915 | 78.946 | 78.986 | 1.163× | 1.036× | 1.036× | 0.998× |
| RTX 5080 | Qwen3.6 MTP | 3–4 | 24.084 | 24.427 | 22.135 | 22.295 | 22.209 | 22.209 | 22.123 | 22.166 | 1.087× | 1.087× | 1.087× | 0.997× |
| RTX 5080 | Qwen3.6 MTP | 5–80 | 91.951 | 81.906 | 79.822 | 79.790 | 79.219 | 78.917 | 78.915 | 78.969 | 1.164× | 1.037× | 1.037× | 0.998× |
| RTX 5090 | Qwen4 | 3–4 | 15.251 | 14.510 | 13.478 | 13.566 | 13.274 | 13.502 | 13.389 | 13.388 | 1.139× | 1.139× | 1.084× | 0.992× |
| RTX 5090 | Qwen4 | 5–80 | 53.832 | 47.149 | 45.026 | 45.031 | 43.873 | 43.843 | 43.865 | 43.888 | 1.227× | 1.074× | 1.074× | 0.996× |
| RTX 5090 | Qwen3.6 MTP | 3–4 | 15.252 | 14.510 | 13.478 | 13.566 | 13.274 | 13.474 | 13.390 | 13.389 | 1.139× | 1.139× | 1.084× | 0.991× |
| RTX 5090 | Qwen3.6 MTP | 5–80 | 53.661 | 47.048 | 45.008 | 45.017 | 43.775 | 43.866 | 43.848 | 43.795 | 1.225× | 1.074× | 1.074× | 0.996× |

## Every assignment regime

Ratios to the faster of A and P are geometric means. Parentheses give
the minimum, count at 1.05× and losses. Trial min is a separate sensitivity
check using the smallest single-trial ratio, without averaging across
widths. Wins counts widths where U wins at least five of nine paired trials.
All T widths are 3, 4, 5, 6, 7, 8, 12, 16, 24, 32, 48, 64, 80.

| Device | Model | Pool | U short | U at 5–8 | U all | Wins | Trial min |
|---|---|---:|---|---|---|---:|---:|
| RTX 5070 Ti | Qwen4 | 256 | 1.204 (1.198, 2/2, 0 losses) | 1.104 (1.100, 4/4, 0 losses) | 1.136 (1.100, 13/13, 0 losses) | 13/13 | 1.098 |
| RTX 5070 Ti | Qwen4 | 48 | 1.226 (1.216, 2/2, 0 losses) | 1.141 (1.122, 4/4, 0 losses) | 1.165 (1.122, 13/13, 0 losses) | 13/13 | 1.119 |
| RTX 5070 Ti | Qwen4 | 8 | 1.190 (1.184, 2/2, 0 losses) | 1.234 (1.186, 4/4, 0 losses) | 1.179 (1.133, 13/13, 0 losses) | 13/13 | 1.132 |
| RTX 5070 Ti | Qwen3.6 MTP | 256 | 1.204 (1.197, 2/2, 0 losses) | 1.104 (1.101, 4/4, 0 losses) | 1.136 (1.101, 13/13, 0 losses) | 13/13 | 1.095 |
| RTX 5070 Ti | Qwen3.6 MTP | 48 | 1.226 (1.216, 2/2, 0 losses) | 1.142 (1.124, 4/4, 0 losses) | 1.165 (1.124, 13/13, 0 losses) | 13/13 | 1.122 |
| RTX 5070 Ti | Qwen3.6 MTP | 8 | 1.190 (1.184, 2/2, 0 losses) | 1.232 (1.187, 4/4, 0 losses) | 1.179 (1.133, 13/13, 0 losses) | 13/13 | 1.133 |
| RTX 5080 | Qwen4 | 256 | 1.086 (1.084, 2/2, 0 losses) | 1.021 (1.019, 0/4, 0 losses) | 1.043 (1.013, 4/13, 0 losses) | 13/13 | 1.010 |
| RTX 5080 | Qwen4 | 48 | 1.107 (1.097, 2/2, 0 losses) | 1.044 (1.033, 1/4, 0 losses) | 1.096 (1.033, 10/13, 0 losses) | 13/13 | 1.030 |
| RTX 5080 | Qwen4 | 8 | 1.161 (1.154, 2/2, 0 losses) | 1.090 (1.072, 4/4, 0 losses) | 1.115 (1.072, 13/13, 0 losses) | 13/13 | 1.068 |
| RTX 5080 | Qwen3.6 MTP | 256 | 1.087 (1.084, 2/2, 0 losses) | 1.022 (1.020, 0/4, 0 losses) | 1.045 (1.016, 4/13, 0 losses) | 13/13 | 1.010 |
| RTX 5080 | Qwen3.6 MTP | 48 | 1.109 (1.097, 2/2, 0 losses) | 1.047 (1.034, 1/4, 0 losses) | 1.097 (1.034, 10/13, 0 losses) | 13/13 | 1.030 |
| RTX 5080 | Qwen3.6 MTP | 8 | 1.156 (1.147, 2/2, 0 losses) | 1.091 (1.072, 4/4, 0 losses) | 1.115 (1.072, 13/13, 0 losses) | 13/13 | 1.064 |
| RTX 5090 | Qwen4 | 256 | 1.084 (1.066, 2/2, 0 losses) | 1.063 (1.056, 4/4, 0 losses) | 1.076 (1.034, 11/13, 0 losses) | 13/13 | 1.022 |
| RTX 5090 | Qwen4 | 48 | 1.100 (1.096, 2/2, 0 losses) | 1.092 (1.076, 4/4, 0 losses) | 1.092 (1.075, 13/13, 0 losses) | 13/13 | 1.064 |
| RTX 5090 | Qwen4 | 8 | 1.252 (1.229, 2/2, 0 losses) | 1.091 (1.058, 4/4, 0 losses) | 1.093 (1.014, 7/13, 0 losses) | 13/13 | 1.010 |
| RTX 5090 | Qwen3.6 MTP | 256 | 1.084 (1.066, 2/2, 0 losses) | 1.061 (1.056, 4/4, 0 losses) | 1.076 (1.041, 12/13, 0 losses) | 13/13 | 1.028 |
| RTX 5090 | Qwen3.6 MTP | 48 | 1.100 (1.096, 2/2, 0 losses) | 1.090 (1.076, 4/4, 0 losses) | 1.090 (1.074, 13/13, 0 losses) | 13/13 | 1.060 |
| RTX 5090 | Qwen3.6 MTP | 8 | 1.256 (1.235, 2/2, 0 losses) | 1.092 (1.059, 4/4, 0 losses) | 1.095 (1.011, 7/13, 0 losses) | 13/13 | 1.010 |

## Candidate exposure at selected widths

Per-call savings in microseconds against the selected #2430 route, holding
that GPU, bank and assignment regime fixed. The 21 µs mark corresponds to
0.3% of a hypothetical 7 ms round. This call count does not establish a
served speedup. It assumes no overlap and similar time savings per layer.

| Device | Model | T | #2430 | U | Saved | Calls for 21 µs |
|---|---|---:|---:|---:|---:|---:|
| RTX 5070 Ti | Qwen4 | 3 | 47.975 | 39.987 | 7.988 | 3 |
| RTX 5070 Ti | Qwen4 | 4 | 59.232 | 48.866 | 10.366 | 3 |
| RTX 5070 Ti | Qwen4 | 8 | 96.192 | 87.040 | 9.152 | 3 |
| RTX 5070 Ti | Qwen4 | 12 | 143.019 | 129.707 | 13.312 | 2 |
| RTX 5070 Ti | Qwen4 | 16 | 177.920 | 160.000 | 17.920 | 2 |
| RTX 5070 Ti | Qwen3.6 MTP | 3 | 47.949 | 39.962 | 7.987 | 3 |
| RTX 5070 Ti | Qwen3.6 MTP | 4 | 59.265 | 48.832 | 10.433 | 3 |
| RTX 5070 Ti | Qwen3.6 MTP | 8 | 96.320 | 87.040 | 9.280 | 3 |
| RTX 5070 Ti | Qwen3.6 MTP | 12 | 143.019 | 129.707 | 13.312 | 2 |
| RTX 5070 Ti | Qwen3.6 MTP | 16 | 177.536 | 160.000 | 17.536 | 2 |
| RTX 5080 | Qwen4 | 3 | 21.760 | 20.070 | 1.690 | 13 |
| RTX 5080 | Qwen4 | 4 | 26.688 | 24.512 | 2.176 | 10 |
| RTX 5080 | Qwen4 | 8 | 44.928 | 44.032 | 0.896 | 24 |
| RTX 5080 | Qwen4 | 12 | 66.389 | 65.536 | 0.853 | 25 |
| RTX 5080 | Qwen4 | 16 | 81.920 | 80.896 | 1.024 | 21 |
| RTX 5080 | Qwen3.6 MTP | 3 | 21.760 | 20.070 | 1.690 | 13 |
| RTX 5080 | Qwen3.6 MTP | 4 | 26.656 | 24.480 | 2.176 | 10 |
| RTX 5080 | Qwen3.6 MTP | 8 | 44.928 | 44.032 | 0.896 | 24 |
| RTX 5080 | Qwen3.6 MTP | 12 | 66.560 | 65.451 | 1.109 | 19 |
| RTX 5080 | Qwen3.6 MTP | 16 | 82.176 | 80.896 | 1.280 | 17 |
| RTX 5090 | Qwen4 | 3 | 13.978 | 12.338 | 1.639 | 13 |
| RTX 5090 | Qwen4 | 4 | 16.640 | 14.527 | 2.113 | 10 |
| RTX 5090 | Qwen4 | 8 | 27.136 | 25.216 | 1.920 | 11 |
| RTX 5090 | Qwen4 | 12 | 39.253 | 37.547 | 1.707 | 13 |
| RTX 5090 | Qwen4 | 16 | 47.360 | 45.824 | 1.536 | 14 |
| RTX 5090 | Qwen3.6 MTP | 3 | 13.927 | 12.338 | 1.589 | 14 |
| RTX 5090 | Qwen3.6 MTP | 4 | 16.703 | 14.529 | 2.174 | 10 |
| RTX 5090 | Qwen3.6 MTP | 8 | 27.140 | 25.216 | 1.924 | 11 |
| RTX 5090 | Qwen3.6 MTP | 12 | 39.083 | 37.547 | 1.536 | 14 |
| RTX 5090 | Qwen3.6 MTP | 16 | 47.360 | 45.056 | 2.304 | 10 |

## Negative points

All medians below parity against the faster of A and P, in microseconds.

No aggregate losses. Some single trials can still lose.

## Resources for the eight-slot launch

Each cell gives registers per thread, local bytes per thread and theoretical
resident blocks returned by the CUDA occupancy API on the exact dynamic shared
memory footprint. Local bytes include any fixed stack or local arrays.

| Device | Model | A | P | D | M | U | V | X | W |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RTX 5070 Ti | Qwen4 | 72/32/7 | 72/32/7 | 54/32/9 | 54/32/9 | 54/32/9 | 56/32/9 | 54/32/9 | 54/32/9 |
| RTX 5070 Ti | Qwen3.6 MTP | 72/32/7 | 72/32/7 | 54/32/9 | 54/32/9 | 54/32/9 | 56/32/9 | 54/32/9 | 54/32/9 |
| RTX 5080 | Qwen4 | 72/32/7 | 72/32/7 | 54/32/9 | 54/32/9 | 54/32/9 | 56/32/9 | 54/32/9 | 54/32/9 |
| RTX 5080 | Qwen3.6 MTP | 72/32/7 | 72/32/7 | 54/32/9 | 54/32/9 | 54/32/9 | 56/32/9 | 54/32/9 | 54/32/9 |
| RTX 5090 | Qwen4 | 72/32/7 | 72/32/7 | 54/32/9 | 54/32/9 | 54/32/9 | 56/32/9 | 54/32/9 | 54/32/9 |
| RTX 5090 | Qwen3.6 MTP | 72/32/7 | 72/32/7 | 54/32/9 | 54/32/9 | 54/32/9 | 56/32/9 | 54/32/9 | 54/32/9 |
