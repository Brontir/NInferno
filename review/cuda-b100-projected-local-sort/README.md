# Projected top-16 producer at 1bf0bcb3b

Run `python3 verify.py > rebuilt.csv` in this directory and compare with cells.csv. Unpack each kit separately. Use `bash run.sh 86 7 61407` for the pilot and `bash run.sh 86 9 61437` for final. Change 86 to 75, 89 or 120a. CUDA 12.8.93 through SM89, CUDA 13.4.59 for SM120a.

Pilot arm 0 is the stock producer. Bit 0 enables the new register network. Bit 1 moves one reduction level to a warp exchange and bit 2 assigns neighboring rows to registers. The final packet compares 0 and 1 alone. Its source includes the entire producer kernel and its constants from src/ops/linear_topk/projected.cu in two namespaces, plus the same order key and top-16 helper definitions. Main and extra series are independent GPU instances. All durations in µs. The linked test was separate.

## Partial lists from projected logits

The projected DFlash2 route already has BF16 logits. Each producer CTA keeps 16 keys from 1024 rows, then the unchanged merge stage consumes these lists. This changes only the producer, before #2540's merge. It does not touch the specialized Q4/Q8/FP8 projection schedules.

The original half warp sorts four separate lists of 16, with 40 shuffle comparisons. With the new layout each thread starts one four-sort in registers. Two bitonic stages merge to lists of eight, then sixteen. A two-bit register/lane transpose puts one list back in each register so the existing top-16 reduction can consume them. This part takes 12 comparison shuffles and four transpose shuffles. The later two-list merges still use their original 12 shuffles. Tradeoff: additional lane-local comparisons and selects.

Key construction, ordering at ties, padding and 64-bit expansion are unchanged. The new in-tree check creates equal maxima in each register of the same lane in both warp halves, with a reversed local-to-global ID table. It passed together with #2540's 33-list check.

### Timings per producer grid

Generated BF16 logits, row counts 16 to 248320 and columns 1–128. This times all producer blocks, excluding the input projection, subsequent merges and draft acceptance. These are warm graph medians in µs for 151936 rows × 16 columns.

| RTX | Stock | Register | Speedup |
|---|---:|---:|---:|
| 2080 Ti | 25.088 | 20.660 | +21.4% |
| 3070 | 32.988 | 27.380 | +20.5% |
| 3090 | 19.456 | 16.128 | +20.6% |
| 4070 Ti | 17.660 | 14.592 | +21.0% |
| 4080 Super | 16.716 | 14.028 | +19.2% |
| 5070 Ti | 30.160 | 21.476 | +40.4% |
| 5080 | 12.540 | 9.264 | +35.4% |

Across 728 final cells the median of paired ratios improved by 13.62%. 507 cells cleared 5%. At least 32768 rows gave +18.74%, with 370 of 420 over 5% and none below parity. At 4096 rows only 34 of 84 cleared 5%. Seven measurements overall were below parity. The worst was a cold 1023 × 8 on 2080 Ti, 5.056 → 5.328 µs with a paired ratio of 0.956 and MAD 0.130. Tiny grids are a weak case.

### Validation

Each arm compares every emitted 64-bit key and its guards to an independent CPU partial sort. Inputs include all ties, signed zeros, NaNs, negative infinities, padded logits above the validity cutoff and partial 1024-row blocks. The pilot also tested moving the first reduction into the warp and four adjacent rather than strided inputs per lane. Moving that reduction degraded wide cases. The alternative input layout did not give a stable extra gain across generations, so the existing loads remain.

Final timings are medians of nine randomized runs and their reverse, 18 ratios per comparison. Cold measures one invocation after a 160 MiB scrub, warm replays batches. CUDA event quantization limits the cold measurements on very small grids.
