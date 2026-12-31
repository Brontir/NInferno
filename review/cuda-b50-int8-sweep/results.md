### INT8 prompt attention, select the reduction by CTA

In the first non-RDC replay on #2437, all 49 losses to stock
came from a sweep or a mixed schedule on pre-Blackwell boards.
The guard keeps the original eight-warp sweep before sm_120.
The four-warp parallel CTA uses the new integer magnitude maximum
everywhere. On sm_120 both CTAs retain it. No width threshold,
new launch or change to the scheduling cost model.

I compared the original launcher A, unrestricted #2433 B and
guarded C on both bases with fresh seeds. CUDA 12.8 with
-rdc=false and -lineinfo, generated KV pages, nine shuffled
forward/reverse trials per cell. Ratios are geometric means
of paired medians and µs are geometric means of cell medians.
Both the parallel and sweep subsets use their ordinary launchers
and any prescribed merge. Mixed calls run both kinds of CTA.

| Base | RTX | A → C, µs | C vs A | C vs B | Parallel vs A | Sweep vs A | Mixed vs A | Min vs A |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 97513f1a0 | 3090 | 254.46 → 235.23 | 1.0816× | 1.0006× | 1.1117× | 0.9998× | 1.0111× | 0.9926× |
| 97513f1a0 | 4090 | 131.16 → 121.03 | 1.0837× | 1.0023× | 1.1090× | 1.0001× | 1.0146× | 0.9970× |
| 97513f1a0 | 5080 | 169.56 → 157.71 | 1.0751× | 1.0002× | 1.0941× | 1.0366× | 1.0198× | 1.0136× |
| #2437 | 3090 | 252.95 → 233.80 | 1.0810× | 0.9999× | 1.1123× | 1.0012× | 1.0115× | 0.9921× |
| #2437 | 4090 | 131.22 → 121.05 | 1.0841× | 1.0011× | 1.1094× | 0.9999× | 1.0182× | 0.9955× |
| #2437 | 5080 | 168.41 → 156.70 | 1.0747× | 0.9999× | 1.0944× | 1.0370× | 1.0199× | 1.0130× |

97513f1a0 across 504 timed cases measured 1.0801× vs A.
300 gained ≥5%, 29 below parity, 0 below 0.99×.
The 374 purely parallel cells achieved 1.1050× vs A
(minimum 1.0318×, 294 at least 5%). Against min(A,B)
per pair C measured 0.9997×, minimum 0.9426×.
The 56 retained pre-sm_120 pure sweeps gave 0.99998×
against A, 0.99989× against B.
For W>256, 312 cases gave 1.0527× vs A
and 1.0013× vs B. Smaller widths require
the explicit prefill route in this comparison.
The lowest vs A was RTX 3090, 16/4, W2048
at 2048 keys, sweep, 0.9926×.
The worst trade against B was RTX 3090, 24/4,
W2048 at 2048 keys, cached. B took 693.12 µs,
C 735.36 µs (0.9426×).
Across the pre-sm_120 table the sum of median paired savings vs B
was 2166.8 µs for one call per cell.
This weights long calls more heavily and is not a workload estimate.

#2437 across 504 timed cases measured 1.0799× vs A.
296 gained ≥5%, 25 below parity, 0 below 0.99×.
The 370 purely parallel cells achieved 1.1055× vs A
(minimum 1.0320×, 292 at least 5%). Against min(A,B)
per pair C measured 0.9990×, minimum 0.9418×.
The 58 retained pre-sm_120 pure sweeps gave 1.00042×
against A, 0.99916× against B.
For W>256, 312 cases gave 1.0524× vs A
and 1.0010× vs B. Smaller widths require
the explicit prefill route in this comparison.
The lowest vs A was RTX 3090, 16/4, W2048
at 2048 keys, sweep, 0.9921×.
The worst trade against B was RTX 3090, 24/4,
W2048 at 2048 keys, append. B took 693.50 µs,
C 737.15 µs (0.9418×).
Across the pre-sm_120 table the sum of median paired savings vs B
was 2161.2 µs for one call per cell.
This weights long calls more heavily and is not a workload estimate.

All 2,400 byte comparisons of full outputs, scratch and guards passed.
Raw BF16 query and half-scale checks also passed. Timings are
for this attention stage only. Other operations and the tested
variants of the QSA and FP8 kernels are outside this comparison.

A separate local CUDA 13.4.59 -rdc=false cuobjdump comparison
found identical instruction words for all 48 checked CTA streams
(two bases × sm_86, sm_89, sm_120a × eight kernels per base and
target). On sm_86 and sm_89, sweep code equals A and parallel
code equals B. Both paths equal B on sm_120a. The cause of the
small sweep loss is not established by register counts. The
original and unrestricted 24/4 sweeps both reported 255 registers
and 20/28 B of spills on the original RTX 4090 replay.
