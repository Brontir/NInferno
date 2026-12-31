### INT8 prompt attention on #2437, non-RDC confirmation

The earlier standalone replay used -rdc=true. These are measurements
of the same source with -rdc=false, matching the attention object
library. Use these results for this overlay on #2437 at 6a3f5211a.
No other kernel changes are stacked. CUDA 12.8 with -lineinfo, seed
22857, nine mirrored trials per cell, four D256 head geometries.
Timings include prompt attention and merge on generated KV pages.

A is #2437. B uses an early vote for V scales alone.
C is the proposed overlay. The stronger control takes min(A,B)
within each trial. Aggregate ratios are geometric means of paired
median ratios. Times are geometric means of cell medians in µs.

| RTX | A → C | vs A | vs stronger | min vs A | losses vs A / cells |
|---|---:|---:|---:|---:|---:|
| 3090 | 253.49 → 234.74 | 1.0798× | 1.0704× | 0.9812× | 24 / 168 |
| 4090 | 133.83 → 123.70 | 1.0820× | 1.0721× | 0.9773× | 25 / 168 |
| 5070 Ti | 178.29 → 165.12 | 1.0796× | 1.0692× | 1.0138× | 0 / 168 |
| 5080 | 161.91 → 150.22 | 1.0777× | 1.0669× | 1.0155× | 0 / 168 |
| 5090 | 114.71 → 106.23 | 1.0797× | 1.0694× | 1.0149× | 0 / 168 |

Across 840 cells the ratio is 1.0798× over A. 516 cleared 5%,
49 lost. Against the stronger control 1.0696×, 415 cleared
5%, 58 lost. Minimum vs stronger 0.9644×.
The lowest vs A was RTX 4090, 24/4, W4096 at 12288 keys
(append, 0.9773×).
Append at 1.0789× vs A, 1.0687× vs stronger.
Cached at 1.0806× vs A, 1.0705× vs stronger.
RTX 3090 W≤256 measured 1.1311× over A, 0 losses over 64 cells.
RTX 3090 W>256 measured 1.0494× over A, 24 losses over 104 cells.
RTX 4090 W≤256 measured 1.1346× over A, 0 losses over 64 cells.
RTX 4090 W>256 measured 1.0509× over A, 25 losses over 104 cells.
The smaller INT8 widths require the explicit prefill route.

All 2,000 output and guard comparisons passed over 5 runs.
The suite also checked 65,536 raw BF16 queries and half scales, repeated and outlier. No full-model timing.
