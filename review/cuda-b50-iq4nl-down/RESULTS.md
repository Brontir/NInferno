# Exact Down benchmark results

1.253× across 195 real-weight spread cells. 180 reached
1.05×. Every median improved. The smallest speedup was 1.026× on
RTX 4070 Ti, K=1856, T=8. The 705 secondary cells
also improved in every case. These are isolated kernel results.

The A → B times below are microseconds per CUDA graph node at T=8.
The multipliers are geometric means over 13 widths. Columns are
checkpoints and the last column averages all three checkpoints.

| GPU | Gemma 4 | Inkling 2 | Nemotron 3.5 | All widths |
|---|---|---|---|---|
| RTX 3090 | 86.78 → 67.65 (1.318×) | 119.15 → 105.69 (1.134×) | 200.91 → 147.05 (1.298×) | 1.247× |
| RTX 4070 Ti | 100.03 → 95.87 (1.067×) | 164.72 → 135.46 (1.202×) | 235.32 → 229.38 (1.038×) | 1.100× |
| RTX 4080 SUPER | 72.38 → 65.92 (1.143×) | 115.42 → 95.15 (1.188×) | 170.60 → 158.11 (1.097×) | 1.142× |
| RTX 5060 Ti | 161.30 → 112.08 (1.439×) | 253.58 → 162.27 (1.542×) | 373.49 → 257.57 (1.456×) | 1.478× |
| RTX 5070 Ti | 134.62 → 104.68 (1.281×) | 203.56 → 144.01 (1.425×) | 307.25 → 239.10 (1.294×) | 1.332× |

## Coverage and forecast

The frozen ranges apply to spread inputs. K=704 and K=1856 were
expected at 1.10–1.35× and K=1152 at 1.03–1.15×. The table counts
all cells below, within and above those forecasts. No widths are
discarded. A cell can fall below the forecast and still be faster.

| Device | Bank | Below | Within | Above | At least 1.05× | Minimum |
|---|---|---:|---:|---:|---:|---:|
| RTX 3090 | gemma | 0 | 10 | 3 | 13/13 | 1.268× |
| RTX 3090 | ink | 0 | 10 | 3 | 13/13 | 1.088× |
| RTX 3090 | nemo | 0 | 13 | 0 | 13/13 | 1.255× |
| RTX 4070 Ti | gemma | 12 | 1 | 0 | 10/13 | 1.042× |
| RTX 4070 Ti | ink | 0 | 1 | 12 | 13/13 | 1.149× |
| RTX 4070 Ti | nemo | 13 | 0 | 0 | 1/13 | 1.026× |
| RTX 4080 SUPER | gemma | 1 | 12 | 0 | 13/13 | 1.098× |
| RTX 4080 SUPER | ink | 0 | 1 | 12 | 13/13 | 1.119× |
| RTX 4080 SUPER | nemo | 10 | 3 | 0 | 13/13 | 1.080× |
| RTX 5060 Ti | gemma | 0 | 0 | 13 | 13/13 | 1.400× |
| RTX 5060 Ti | ink | 0 | 0 | 13 | 13/13 | 1.404× |
| RTX 5060 Ti | nemo | 0 | 0 | 13 | 13/13 | 1.446× |
| RTX 5070 Ti | gemma | 0 | 13 | 0 | 13/13 | 1.236× |
| RTX 5070 Ti | ink | 0 | 0 | 13 | 13/13 | 1.282× |
| RTX 5070 Ti | nemo | 0 | 13 | 0 | 13/13 | 1.283× |

## Other probes

A was faster than W for every spread cell. The U challenger reached
1.206× against A with two slower medians and a worst cell of 0.960×.
The proposed B reached 1.253×.
All 16,620 byte comparisons passed across the confirmation cards.
The pilot used only generated weights and is excluded here.

| Secondary workload | Cells | Geometric mean | At least 1.05× | Minimum |
|---|---:|---:|---:|---:|
| uniform | 195 | 1.239× | 179 | 1.024× |
| warm | 195 | 1.329× | 195 | 1.108× |
| relocated | 195 | 1.224× | 195 | 1.050× |
| synthetic | 120 | 1.195× | 97 | 1.007× |
