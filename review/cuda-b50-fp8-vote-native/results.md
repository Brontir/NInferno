### FP8 prompt attention on #2437, non-RDC confirmation

The earlier standalone replay used -rdc=true. These are measurements
of the same source with -rdc=false, matching the attention object
library. Use these results for this overlay on #2437 at 6a3f5211a.
No other kernel changes are stacked. CUDA 12.8 with -lineinfo, seed
22857, nine mirrored trials per cell, four D256 head geometries.
Timings include prompt attention and merge on generated KV pages.

A is #2437. B uses the query maximum alone.
C is the proposed overlay. The stronger control takes min(A,B)
within each trial. Aggregate ratios are geometric means of paired
median ratios. Times are geometric means of cell medians in µs.

| RTX | A → C | vs A | vs stronger | min vs A | losses vs A / cells |
|---|---:|---:|---:|---:|---:|
| 5070 Ti | 330.18 → 310.51 | 1.0632× | 1.0481× | 1.0332× | 0 / 152 |
| 5080 | 287.07 → 270.34 | 1.0622× | 1.0485× | 1.0401× | 0 / 152 |
| 5090 | 182.82 → 171.69 | 1.0647× | 1.0507× | 1.0390× | 0 / 152 |

Across 456 cells the ratio is 1.0633× over A. 268 cleared 5%,
0 lost. Against the stronger control 1.0491×, 168 cleared
5%, 0 lost. Minimum vs stronger 1.0147×.
The lowest vs A was RTX 5070 Ti, 8/2, W257 at 6401 keys
(cached, 1.0332×).
Append at 1.0630× vs A, 1.0489× vs stronger.
Cached at 1.0637× vs A, 1.0493× vs stronger.

The FP8 overlay is for sm_120a. The kit forces it on other
architectures as a negative control. Keep the existing path there.
The local non-RDC disassembly compared the guarded source to the
timed one on sm_120a and to stock on sm_86 and sm_89.

| RTX, forced only | A → C | vs A | vs stronger | min vs A | losses vs A / cells |
|---|---:|---:|---:|---:|---:|
| 3090 | 745.11 → 729.03 | 1.0216× | 1.0173× | 0.9937× | 1 / 152 |
| 4090 | 230.84 → 224.80 | 1.0270× | 1.0232× | 0.9932× | 2 / 152 |

All 1,680 output and guard comparisons passed over 5 runs.
The suite also checked 16,777,216 raw code and scale combinations per position and all 65,536 BF16 query bits. No full-model timing.
