## Selector confirmation

Times are median µs for one stock and one candidate launch at the synthetic spread. Other columns are geometric means of the paired speedups. The nominal column uses the full desktop reference configuration.

| GPU | Nominal | T3 | T4 | T3–4 | Rotating | Warm | Relocated U | X / best A,R,U |
|---|---|---|---|---:|---:|---:|---:|---:|
| RTX 3060 | yes | 47.05 → 36.98 | 54.64 → 42.65 | 1.273 | 1.300 | 1.286 | 1.289 | 1.018 |
| RTX 3080 | yes | 20.66 → 18.72 | 23.64 → 20.72 | 1.122 | 1.170 | 1.248 | 1.177 | 1.014 |
| RTX 3090 | yes | 19.59 → 16.21 | 22.36 → 18.57 | 1.207 | 1.240 | 1.218 | 1.247 | 1.023 |
| RTX 4090 | no | 14.19 → 15.14 | 15.45 → 15.60 | 0.963 | 1.025 | 1.148 | 0.999 | 1.003 |
| RTX 5060 Ti | yes | 28.29 → 26.20 | 31.83 → 29.92 | 1.071 | 1.060 | 1.334 | 1.041 | 1.000 |
| RTX 5070 Ti | yes | 31.82 → 27.84 | 35.34 → 31.96 | 1.125 | 1.106 | 1.277 | 1.065 | 0.992 |
| RTX 5080 | no | 14.35 → 13.24 | 16.45 → 15.37 | 1.077 | 1.050 | 1.292 | 1.048 | 0.999 |

For nominally admitted boards, 154 of 170 measured cells reached 1.05× and 0 were below stock. The lowest ratio was 1.017× on RTX 3080 at synth768 T4.

The strict control column divides the X speedup by the maximum of 1, R and U in the same rotating cell, then takes a geometric mean over spread and uniform rows. R and U are experimental variants. Only A was in production. The relocated column shows U, which retains word-aligned loads. The initial confirmation also measured X on aligned relocated banks and keeps those data in cells.csv.

## Alignment follow-up

Times are median µs for one stock and one candidate launch at the synthetic spread. Other columns are geometric means of the paired speedups. The nominal column uses the full desktop reference configuration.

| GPU | Nominal | T3 | T4 | T3–4 | Rotating | Relocated | Shifted | Shifted synthetic |
|---|---|---|---|---:|---:|---:|---:|---:|
| RTX 3060 | yes | 45.45 → 36.14 | 53.31 → 42.04 | 1.262 | 1.292 | 1.281 | 1.258 | 1.225 |
| RTX 3090 | yes | 19.75 → 16.33 | 22.29 → 18.57 | 1.205 | 1.231 | 1.249 | 1.216 | 1.254 |
| RTX 5070 Ti | yes | 31.27 → 27.68 | 34.86 → 32.02 | 1.109 | 1.104 | 1.063 | 1.097 | 1.099 |
| RTX 5080 | no | 14.37 → 13.19 | 16.39 → 15.44 | 1.076 | 1.057 | 1.050 | 1.083 | 1.074 |

For nominally admitted boards, 85 of 90 measured cells reached 1.05× and 0 were below stock. The lowest ratio was 1.023× on RTX 5070 Ti at relocated T32.

## Coverage and variability

| Phase | GPUs | Cells | ABBA or BAAB pairs | Byte comparisons | Largest median A skew |
|---|---:|---:|---:|---:|---:|
| probe | 4 | 864 | 4320 | 9216 | 1.029 |
| geometry | 4 | 968 | 6776 | 8800 | 1.015 |
| selectors | 4 | 968 | 6776 | 8800 | 1.038 |
| confirm | 7 | 546 | 6006 | 9072 | 1.011 |
| guarded | 4 | 120 | 1080 | 1920 | 1.009 |

A skew compares the slower and faster A observations within each trial. The table gives the largest median over trials in one cell. This is a timing stability check. These logs do not measure clock frequencies during a kernel.
