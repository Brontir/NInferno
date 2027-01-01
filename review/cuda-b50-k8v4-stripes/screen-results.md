# Exploratory screens

A is always stock. Throughput figures are geometric means of the
within-trial stock-to-candidate ratios after taking each cell's
median. The last two columns include all stages of the screen and
summarize the highest geometric-mean arm besides A. That arm is
held constant across its full grid. See screens.csv for per-cell control comparisons.

| Phase | GPU | B | C | D | E | F | G | Best arm minimum vs A | Cells below A |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pilot | RTX 3090 | 1.009× | 1.009× | – | – | – | – | B 1.003× | 0/16 |
| pilot | RTX 4090 | 1.012× | 1.008× | – | – | – | – | B 1.000× | 0/16 |
| split | RTX 3080 | 1.006× | 1.013× | 1.042× | 0.933× | 1.091× | 1.102× | G 1.059× | 0/8 |
| split | RTX 3090 | 1.007× | 1.016× | 1.044× | 0.940× | 1.097× | 1.110× | G 1.065× | 0/8 |
| split | RTX 4090 | 1.010× | 0.985× | 0.998× | 0.965× | 0.957× | 0.970× | B 1.003× | 0/8 |
| wave | RTX 3070 | 1.109× | 1.118× | 1.099× | 1.117× | – | – | C 1.042× | 0/20 |
| wave | RTX 3090 | 1.116× | 1.125× | 1.110× | 1.127× | – | – | E 1.059× | 0/20 |
| wave | RTX 4090 | 0.998× | 1.005× | 0.992× | 1.008× | – | – | E 0.931× | 10/20 |
| append | RTX 3070 | 1.012× | 1.017× | 1.042× | – | – | – | D 0.997× | 4/24 |
| append | RTX 3090 | 1.016× | 1.020× | 1.050× | – | – | – | D 0.998× | 2/24 |
| append | RTX 4090 | 1.027× | 1.033× | 1.047× | – | – | – | D 0.989× | 7/24 |
| append | RTX 5080 | 1.032× | 1.032× | 1.082× | – | – | – | D 1.015× | 0/24 |
