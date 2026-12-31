### Confirmation with the attention target's -rdc=false

The first standalone builds used -rdc=true. On these architectures
the attention translation units belong to ninferno_ops_non_rdc.
I repeated the comparison with that setting and the current
test_fp8_e4m3.cu from #2444. The original measurements remain
in the earlier bundle. Use these for the performance claim.

A is #2437 at 6a3f5211a. B adds #2434 to A. C is #2444, without
#2434. Same generated pages, seed and nine mirrored randomized
trials. Ratios are per-cell medians over paired timings, aggregated
as geometric means. The stronger control is min(A,B) in each pair.
Times in µs include the full prompt launcher with merge.

| RTX | Q/KV heads | cache | Cells | A → C | vs A | vs faster | Minimum vs faster |
|---|---|---|---:|---:|---:|---:|---:|
| 3060 | 16/2, 24/4 | FP8 | 48 | 973.867 → 750.579 | 1.2972× | 1.2684× | 1.0537× |
| 3060 | 16/2, 24/4 | K8V4 | 48 | 1064.322 → 864.853 | 1.2308× | 1.2264× | 1.0386× |
| 3080 | 16/2, 24/4 | FP8 | 48 | 494.826 → 380.514 | 1.2999× | 1.2704× | 1.0700× |
| 3080 | 16/2, 24/4 | K8V4 | 48 | 544.485 → 441.441 | 1.2333× | 1.2278× | 1.0473× |
| 3080 | 8/2, 16/4 | FP8 | 48 | 399.000 → 308.785 | 1.2901× | 1.2613× | 1.0685× |
| 3080 | 8/2, 16/4 | K8V4 | 48 | 431.267 → 351.851 | 1.2225× | 1.2203× | 1.0466× |
| 3090 | 16/2, 24/4 | FP8 | 48 | 491.630 → 375.540 | 1.3111× | 1.2827× | 1.0600× |
| 3090 | 16/2, 24/4 | K8V4 | 48 | 533.961 → 429.333 | 1.2430× | 1.2382× | 1.0423× |

FP8 across 192 cells measured 554.49 → 426.60 µs, 1.2996× vs A, 1.2707× vs stronger.
K8V4 across 192 cells measured 604.41 → 490.05 µs, 1.2324× vs A, 1.2282× vs stronger.

Across 384 timed cells, 374 ≥5% over A, 372 ≥5% vs the stronger
control. Minimum ratios 1.04074× vs A and 1.03864× vs stronger.
All 928 full-output, workspace and guard comparisons passed.
Each run passed the exhaustive FP32 input-bit check and the pair
checks. Local CUDA 13.4.59 -rdc=false disassembly matched all
16 existing CTA streams on sm_89 and all 16 on sm_120a.
No end-to-end inference measurement.

The minimum against the stronger control was on RTX 3060
at 16/2, K8V4, 512 tokens after 24576 keys.
That point beat the stronger control in 9/9 pairs.
