# DFlash2 linear top-16 merge at 1bf0bcb3b

Run `python3 verify.py > rebuilt.csv` in this directory to check status lines, paired orders, completeness and timings. Compare with cells.csv. The verify script uses only the standard library. The main and extra directories correspond to separate leases and use the same measurement seed. Use the first 3090 run for aggregates and retain the other as a repeat.

Unpack each kit separately. Run `bash run.sh 86 6 29871` for pilot and `bash run.sh 86 12 30477` for final. Change 86 to 75, 89 or 120a as appropriate. Used CUDA 12.8.93 through SM89, CUDA 13.4.59 for SM120a. The graph timing path uses one call after a 160 MiB scrub for cold, 16 back-to-back calls for warm final. The pilot has warm calls only. Timing omits graph construction, scrubbing and oracle work.

Pilot arm 0 uses 32 lists, 1 widens the last 33..64 only, 2 all levels with more than 32, 3 only intermediate levels above 64. Arms 4..7 apply the same options with a warp shuffle for the final pair. The pilot tests a scheduling loop with device code extracted from the implementation. The final kit includes the two actual source bodies from the first unnamed namespace to the end of the launcher. Tiny structs supply the pointers, counts and optional mapping. Compare those source regions in main.cu with src/ops/linear_topk/merge.cu. All scratch arrays use the production capacities. The Windows functional check was separate.

## Fold the last two DFlash2 top-16 merges when 33–64 lists remain

For a 248320-row Q8 or FP8 proposal head with 128 rows per producer, 1940 partial lists become 61, then two, then one. A 512-thread final CTA can consume the 61 directly. The same change handles the 64 lists left by a 131072-row Q4 head at 64 rows per producer. The 256-thread kernels still run all intermediate levels and tails up to 32 lists. The public workspace calculation remains conservative.

The same order keys, zero padding, descending network and final optional ID translation apply. No new draft tree or sampling decision. The new mapped-subset test ties the first and last of 33 partial lists with a reversed local-to-global ID table. It exercises the 512-thread finalizer directly.

### Full merge, not projection or decode speed

CUDA graphs, 16 columns of the 1940-list workload, warm input, µs for all merge levels. Keys are generated from ordered FP32 score bits with ties. The linked test separately exercises the real projection, graph replay and remap.

| GPU | Old µs | New µs |
|---|---:|---:|
| 2080 Ti | 12.761 | 11.766 |
| 3060 | 17.344 | 16.320 |
| 3070 | 10.624 | 9.792 |
| 3090 | 10.368 | 9.152 |
| 4070 Ti | 6.720 | 6.080 |
| 4080 Super | 7.424 | 6.578 |
| 5070 Ti | 5.768 | 5.127 |
| 5080 | 5.120 | 4.480 |

The second 3090 run measured 8.384 → 7.424 µs. It is separate from the eight-card summary. Each cell uses the median of 24 paired time ratios, twelve randomized forward/reverse rounds.

- **1940 lists, 1–32 columns.** Median +11.47% warm (36/40 reached +5%), +5.28% cold (22/40).
- **2048 lists, 24–128 columns.** Median +4.98% warm (16/32), +1.87% cold (7/32). The unaffected first level dominates at large widths.
- **61-list tail alone.** Median +41.85% warm. These timings isolate the two launches replaced by one. They do not add to the first row.
- **All changed tests including boundary probes.** 391/464 reached +5%, none below parity. Unchanged paths ranged from 0.981× to 1.033×. Single cold calls use coarse event ticks, so exact parity can hide a small difference.

The pilot rejected doubling the fan-in of all levels (22/40 regressions on long cases) and changing the last shared reduction independently (no +5% win there). The final packet captures the real merge launcher, checks the graph node count, and compares IDs and scores to independent CPU partial sorts. Each of nine final runs includes 97 checks, 80 also timed. Synthetic partial rows include tied scores, negative infinity, missing candidates, unsorted lists and projected IDs.
