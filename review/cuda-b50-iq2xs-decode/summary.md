# IQ2_XS short Down

## Held-out layer 12, four CTA launch W

Strong uses the better of A, O and B independently in each cell. W over X divides their paired speedups against A. All uses A, O, B and X. The 28 real cells have equal weights.

| GPU | W over A | W over strong | X over strong | W over X | W over all | T3,4 rotating W over X | worst W over A | worst W over strong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX_3060 | 1.194 | 1.135 | 1.087 | 1.044 | 1.044 | 1.028 | 1.072 | 1.066 |
| RTX_3090 | 1.157 | 1.102 | 1.077 | 1.023 | 1.022 | 1.018 | 1.042 | 1.042 |
| RTX_4080S | 1.155 | 1.107 | 1.062 | 1.043 | 1.031 | 1.008 | 1.044 | 1.044 |
| RTX_4090 | 1.128 | 1.093 | 1.087 | 1.005 | 1.004 | 0.972 | 1.034 | 1.034 |
| RTX_5070_Ti | 1.147 | 1.107 | 1.093 | 1.013 | 1.009 | 0.993 | 1.022 | 1.002 |
| RTX_5080 | 1.143 | 1.099 | 1.096 | 1.003 | 1.000 | 1.005 | 1.012 | 1.010 |

W over X pooled 1.0218, T3,4 spread and relocated 1.0038. W meets the four-CTA timing gate = True.

### W per family over strong

Synthetic K=256/768 only compares W and A. Locations use equal cell weights within each column.

| GPU | T3,4 spread | T3,4 reloc | spread | uniform | relocated | warm | hotrel | K256 | K768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX_3060 | 1.137 | 1.154 | 1.142 | 1.154 | 1.147 | 1.097 | 1.115 | 1.296 | 1.230 |
| RTX_3090 | 1.113 | 1.150 | 1.106 | 1.127 | 1.135 | 1.048 | 1.074 | 1.283 | 1.225 |
| RTX_4080S | 1.133 | 1.171 | 1.115 | 1.115 | 1.150 | 1.050 | 1.076 | 1.190 | 1.187 |
| RTX_4090 | 1.121 | 1.148 | 1.097 | 1.099 | 1.126 | 1.047 | 1.076 | 1.191 | 1.162 |
| RTX_5070_Ti | 1.169 | 1.135 | 1.146 | 1.169 | 1.119 | 1.030 | 1.018 | 1.213 | 1.230 |
| RTX_5080 | 1.122 | 1.103 | 1.133 | 1.171 | 1.100 | 1.028 | 1.023 | 1.155 | 1.194 |

### Default-width cells

Microseconds for A and W are separate paired-arm medians. Ratios are medians of paired sums. The last column is W paired wins over A out of eleven.

| GPU | case | T | A us | W us | W over A | W over strong | X over strong | W wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX_3060 | spread | 3 | 39.139 | 34.255 | 1.142 | 1.142 | 1.067 | 11 |
| RTX_3060 | spread | 4 | 44.683 | 39.445 | 1.132 | 1.132 | 1.053 | 11 |
| RTX_3060 | relocated | 3 | 46.344 | 33.938 | 1.366 | 1.156 | 1.171 | 11 |
| RTX_3060 | relocated | 4 | 53.308 | 39.232 | 1.359 | 1.152 | 1.172 | 11 |
| RTX_3090 | spread | 3 | 19.410 | 17.499 | 1.109 | 1.109 | 1.059 | 11 |
| RTX_3090 | spread | 4 | 22.283 | 19.947 | 1.117 | 1.117 | 1.082 | 11 |
| RTX_3090 | relocated | 3 | 23.360 | 17.225 | 1.356 | 1.144 | 1.133 | 11 |
| RTX_3090 | relocated | 4 | 26.378 | 19.648 | 1.342 | 1.156 | 1.175 | 11 |
| RTX_4080S | spread | 3 | 12.918 | 11.520 | 1.122 | 1.122 | 1.077 | 11 |
| RTX_4080S | spread | 4 | 15.211 | 13.280 | 1.145 | 1.145 | 1.147 | 11 |
| RTX_4080S | relocated | 3 | 14.628 | 11.237 | 1.301 | 1.169 | 1.147 | 11 |
| RTX_4080S | relocated | 4 | 16.864 | 13.141 | 1.284 | 1.173 | 1.203 | 11 |
| RTX_4090 | spread | 3 | 10.770 | 9.499 | 1.134 | 1.134 | 1.120 | 11 |
| RTX_4090 | spread | 4 | 11.691 | 10.539 | 1.109 | 1.109 | 1.142 | 11 |
| RTX_4090 | relocated | 3 | 11.849 | 9.518 | 1.245 | 1.155 | 1.295 | 11 |
| RTX_4090 | relocated | 4 | 12.800 | 10.475 | 1.223 | 1.141 | 1.122 | 11 |
| RTX_5070_Ti | spread | 3 | 13.503 | 11.381 | 1.187 | 1.186 | 1.142 | 11 |
| RTX_5070_Ti | spread | 4 | 14.792 | 12.835 | 1.152 | 1.152 | 1.078 | 11 |
| RTX_5070_Ti | relocated | 3 | 15.275 | 12.041 | 1.269 | 1.147 | 1.226 | 11 |
| RTX_5070_Ti | relocated | 4 | 16.837 | 13.493 | 1.248 | 1.122 | 1.195 | 11 |
| RTX_5080 | spread | 3 | 11.712 | 10.311 | 1.139 | 1.139 | 1.057 | 11 |
| RTX_5080 | spread | 4 | 13.525 | 12.247 | 1.105 | 1.105 | 1.059 | 11 |
| RTX_5080 | relocated | 3 | 13.099 | 10.700 | 1.224 | 1.110 | 1.176 | 11 |
| RTX_5080 | relocated | 4 | 15.463 | 12.647 | 1.222 | 1.096 | 1.141 | 11 |

### Adverse cases and baseline drift

Lists every confirmation W/A regression. See cells.csv for all arms. Drift is the highest median larger/smaller A duration in the same quartet across all arms and cells.
- RTX_3060 drift 1.003 (relocated T3 B). No paired-median regression.
- RTX_3090 drift 1.003 (uniform T3 O). No paired-median regression.
- RTX_4080S drift 1.021 (relocated T16 O). No paired-median regression.
- RTX_4090 drift 1.006 (synth768 T8 W). No paired-median regression.
- RTX_5070_Ti drift 1.007 (spread T24 W). No paired-median regression.
- RTX_5080 drift 1.012 (relocated T16 W). No paired-median regression.

## Previous asymmetric confirmation on layer 0

Real bank only. Geometric means of paired speedups. Strong uses the better of A, O and B independently in each cell. All uses A, O, B, C, F and W. The last three are proposed variants.

| GPU | X over A | X over strong | C over strong | F over strong | W over strong | X over all | worst X over A | worst X over strong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX_3060 | 1.142 | 1.084 | 1.077 | 1.114 | 1.132 | 0.945 | 0.994 | 0.994 |
| RTX_3090 | 1.131 | 1.078 | 1.073 | 1.096 | 1.102 | 0.963 | 0.974 | 0.974 |
| RTX_4080S | 1.108 | 1.062 | 1.053 | 1.065 | 1.105 | 0.954 | 0.943 | 0.896 |
| RTX_4090 | 1.126 | 1.086 | 1.084 | 1.078 | 1.082 | 0.984 | 0.951 | 0.950 |
| RTX_5070_Ti | 1.135 | 1.093 | 1.085 | 1.106 | 1.091 | 0.958 | 0.950 | 0.950 |
| RTX_5080 | 1.138 | 1.095 | 1.087 | 1.106 | 1.100 | 0.956 | 0.931 | 0.931 |

### X per family over strong

Synthetic K=256/768 only compares X and A. Locations use equal cell weights within each column.

| GPU | T3,4 spread | T3,4 reloc | spread | uniform | relocated | warm | hotrel | K256 | K768 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX_3060 | 1.061 | 1.166 | 1.053 | 1.062 | 1.168 | 1.028 | 1.125 | 1.283 | 1.226 |
| RTX_3090 | 1.074 | 1.158 | 1.059 | 1.072 | 1.146 | 1.043 | 1.068 | 1.239 | 1.196 |
| RTX_4080S | 1.110 | 1.170 | 1.070 | 1.086 | 1.152 | 1.000 | 0.960 | 1.141 | 1.146 |
| RTX_4090 | 1.141 | 1.181 | 1.072 | 1.103 | 1.128 | 1.048 | 1.078 | 1.166 | 1.170 |
| RTX_5070_Ti | 1.135 | 1.180 | 1.088 | 1.110 | 1.164 | 1.003 | 1.082 | 1.268 | 1.223 |
| RTX_5080 | 1.051 | 1.152 | 1.075 | 1.108 | 1.166 | 1.041 | 1.082 | 1.214 | 1.176 |

### Default-width cells

Microseconds for A and X are separate paired-arm medians. Ratios are medians of paired sums. W is the four-CTA ablation. The last column is X paired wins over A out of nine.

| GPU | case | T | A us | X us | X over A | X over strong | W over strong | X wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX_3060 | spread | 3 | 40.869 | 38.272 | 1.068 | 1.067 | 1.141 | 9 |
| RTX_3060 | spread | 4 | 48.021 | 45.493 | 1.055 | 1.055 | 1.129 | 9 |
| RTX_3060 | relocated | 3 | 50.944 | 36.971 | 1.377 | 1.167 | 1.154 | 9 |
| RTX_3060 | relocated | 4 | 56.199 | 40.853 | 1.375 | 1.165 | 1.149 | 9 |
| RTX_3090 | spread | 3 | 17.609 | 16.594 | 1.061 | 1.060 | 1.104 | 9 |
| RTX_3090 | spread | 4 | 19.317 | 17.728 | 1.088 | 1.088 | 1.122 | 9 |
| RTX_3090 | relocated | 3 | 20.681 | 15.424 | 1.341 | 1.140 | 1.154 | 9 |
| RTX_3090 | relocated | 4 | 23.029 | 16.800 | 1.367 | 1.177 | 1.160 | 9 |
| RTX_4080S | spread | 3 | 12.864 | 11.931 | 1.078 | 1.078 | 1.124 | 9 |
| RTX_4080S | spread | 4 | 15.104 | 13.195 | 1.144 | 1.142 | 1.137 | 9 |
| RTX_4080S | relocated | 3 | 14.528 | 11.429 | 1.270 | 1.139 | 1.164 | 9 |
| RTX_4080S | relocated | 4 | 16.820 | 12.800 | 1.313 | 1.202 | 1.170 | 9 |
| RTX_4090 | spread | 3 | 10.578 | 9.371 | 1.129 | 1.129 | 1.113 | 9 |
| RTX_4090 | spread | 4 | 11.509 | 9.971 | 1.155 | 1.154 | 1.060 | 9 |
| RTX_4090 | relocated | 3 | 11.737 | 8.448 | 1.389 | 1.264 | 1.120 | 9 |
| RTX_4090 | relocated | 4 | 12.672 | 10.633 | 1.192 | 1.103 | 1.100 | 9 |
| RTX_5070_Ti | spread | 3 | 26.027 | 22.466 | 1.158 | 1.158 | 1.140 | 9 |
| RTX_5070_Ti | spread | 4 | 28.480 | 25.628 | 1.112 | 1.112 | 1.120 | 9 |
| RTX_5070_Ti | relocated | 3 | 29.654 | 22.248 | 1.333 | 1.183 | 1.117 | 9 |
| RTX_5070_Ti | relocated | 4 | 32.430 | 24.418 | 1.329 | 1.176 | 1.096 | 9 |
| RTX_5080 | spread | 3 | 11.539 | 11.109 | 1.038 | 1.038 | 1.130 | 9 |
| RTX_5080 | spread | 4 | 13.517 | 12.648 | 1.065 | 1.065 | 1.102 | 9 |
| RTX_5080 | relocated | 3 | 13.157 | 10.191 | 1.291 | 1.162 | 1.104 | 9 |
| RTX_5080 | relocated | 4 | 14.740 | 11.603 | 1.272 | 1.141 | 1.092 | 9 |

### Adverse cases and baseline drift

Lists every confirmation X/A regression. See cells.csv for all arms. Drift is the highest median larger/smaller A duration in the same quartet across all arms and cells.
- RTX_3060 drift 1.006 (relocated T3 W). warm T16 0.994.
- RTX_3090 drift 1.012 (spread T8 O). synth256 T4 0.997, synth768 T4 0.986, warm T16 0.974.
- RTX_4080S drift 1.012 (uniform T16 F). hotrel T8 0.968, spread T1 0.990, synth256 T3 0.944, synth256 T4 0.912, synth256 T8 0.983, synth768 T3 0.995, synth768 T4 0.969, warm T16 0.943.
- RTX_4090 drift 1.005 (spread T3 X). spread T2 0.951, synth256 T16 0.961.
- RTX_5070_Ti drift 1.004 (spread T4 X). synth768 T3 0.969, warm T8 0.950, warm T16 0.992.
- RTX_5080 drift 1.016 (relocated T32 X). synth256 T4 0.998, synth768 T3 0.997, synth768 T4 0.968, warm T16 0.931.

## Exploratory screens

Each number is the geometric mean against the existing A over 20 cells. Letters are phase-local. See the corresponding invoke.cuh and variants.cuh.

### pilot

| Arm | RTX_3090 | RTX_4080S |
| --- | ---: | ---: |
| B | 1.049 | 1.037 |
| C | 1.135 | 1.131 |
| D | 1.111 | 1.075 |
| E | 1.134 | 1.134 |
| F | 1.157 | 1.125 |
| G | 1.138 | 1.087 |
| H | 1.155 | 1.118 |
| I | 0.974 | 0.991 |
| J | 0.997 | 1.005 |
| K | 1.009 | 1.013 |
| L | 0.926 | 0.949 |
| M | 1.091 | 1.068 |
| N | 1.105 | 1.074 |
| O | 0.912 | 0.925 |
| P | 1.120 | 1.087 |
| Q | 1.023 | 1.025 |
| R | 1.143 | 1.128 |
| S | 1.113 | 1.079 |
| T | 1.120 | 1.120 |

### second

| Arm | RTX_3090 | RTX_4080S | RTX_4090 | RTX_5070_Ti |
| --- | ---: | ---: | ---: | ---: |
| B | 1.049 | 1.038 | 1.030 | 1.038 |
| C | 1.136 | 1.133 | 1.123 | 1.103 |
| D | 1.111 | 1.075 | 1.089 | 1.079 |
| E | 1.134 | 1.136 | 1.127 | 1.096 |
| F | 1.156 | 1.121 | 1.137 | 1.180 |
| G | 1.140 | 1.083 | 1.095 | 1.164 |
| H | 1.157 | 1.120 | 1.140 | 1.167 |
| I | 1.048 | 1.037 | 1.027 | 1.041 |
| J | 1.169 | 1.138 | 1.144 | 1.186 |
| K | 1.150 | 1.096 | 1.100 | 1.172 |
| L | 1.165 | 1.123 | 1.142 | 1.171 |
| M | 1.143 | 1.144 | 1.126 | 1.102 |
| N | 1.115 | 1.076 | 1.088 | 1.078 |
| P | 1.148 | 1.144 | 1.136 | 1.094 |
| Q | 1.138 | 1.145 | 1.126 | 1.085 |
| R | 1.119 | 1.105 | 1.108 | 1.108 |
| S | 1.157 | 1.127 | 1.128 | 1.149 |
| T | 1.133 | 1.102 | 1.121 | 1.168 |
| U | 1.138 | 1.143 | 1.123 | 1.085 |
| V | 1.123 | 1.109 | 1.110 | 1.114 |
| W | 1.163 | 1.131 | 1.130 | 1.162 |
| X | 1.153 | 1.111 | 1.122 | 1.169 |
