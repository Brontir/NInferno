### QSA score kernels, non-RDC confirmation

The first standalone builds used -rdc=true. These repeat the
same score kits with -rdc=false, matching the QSA object library.
CUDA 12.8 with -lineinfo, generated BF16 pages and FP32 queries,
sm_120a. Times cover score launches only. The strict replay uses
11 mirrored trials and the verification-width replay uses 21.

Each shape compares F against the original dispatch at 3489c3c43,
then the fastest old tile (A/B/C) and the fastest of five forced
tiles (including the experimental D and E) within a trial.
Some forced controls differ in last-place FP32 rounding. The
dispatched original is the byte reference. Aggregate ratios are
geometric means of paired medians. Time columns are geometric
means of cell medians in µs.

| RTX | Rows | Old → F | vs dispatch | vs best 3 | vs best 5 | ≥5% vs dispatch |
|---|---|---:|---:|---:|---:|---:|
| 5070 Ti | 1-2 | 6.560 → 5.853 | 1.1207× | 1.1207× | 1.1207× | 66 / 78 |
| 5070 Ti | 3-8 | 8.108 → 6.799 | 1.1925× | 1.1130× | 1.0831× | 232 / 234 |
| 5070 Ti | 3/4 valid | 7.213 → 5.799 | 1.2436× | 1.1867× | 1.1044× | 26 / 26 |
| 5080 | 1-2 | 6.125 → 5.503 | 1.1130× | 1.1130× | 1.1130× | 63 / 78 |
| 5080 | 3-8 | 7.574 → 6.340 | 1.1947× | 1.1109× | 1.0835× | 230 / 234 |
| 5080 | 3/4 valid | 7.005 → 5.607 | 1.2495× | 1.1867× | 1.1128× | 26 / 26 |
| 5090 | 1-2 | 4.461 → 3.936 | 1.1334× | 1.1334× | 1.1334× | 70 / 78 |
| 5090 | 3-8 | 5.605 → 4.496 | 1.2467× | 1.1142× | 1.0876× | 212 / 234 |
| 5090 | 3/4 valid | 4.952 → 3.887 | 1.2734× | 1.1817× | 1.1118× | 26 / 26 |

On 936 rotating short cases, 1.1882× vs dispatch (minimum
1.0208×, 0 losses) and 1.0940× vs best five
(18 losses, minimum 0.8850× on RTX 5070 Ti W7 B4
at 2052 keys). Separate warm controls gave 1.2663× vs dispatch.
The 54 unchanged wide cells measured 1.0001×, minimum 0.9951×.
With non-null valid-column counts and ten distinct score nodes,
78 verification-width cases gave 1.2554× vs dispatch
and 1.1097× vs best five, minimum 0.9804×.

The ten Qwen4 35B trunk launches below are projected savings
over dispatch in µs for widths 3 / 4. A 7 ms reference round
has a 21 µs review threshold. This excludes every other stage.

| RTX | B1 65,536 keys | B1 131,072 | B1 262,144 | B4 131,072 |
|---|---:|---:|---:|---:|
| 5070 Ti | 18.80 / 18.59 | 27.28 / 27.65 | 34.48 / 36.82 | 47.44 / 49.26 |
| 5080 | 16.06 / 16.13 | 27.55 / 28.88 | 30.03 / 32.22 | 34.66 / 35.60 |
| 5090 | 5.10 / 6.03 | 16.32 / 16.86 | 26.74 / 29.14 | 31.23 / 27.52 |

The verification-width replay crossed 21 µs in 26/78 cells vs
dispatch and 15/78 vs the five controls. No serving claim.

Per board, all 60,446,939 strict and 8,188,995 verification-width
visible scores matched stock, including the full workspace checks.
All 660 API selection bitmaps matched. Local -rdc=false, CUDA
13.4.59 disassembly matched all five timed score kernels after
applying the sm_120 restriction. All three original score kernels
remain identical on each of sm_86 and sm_89.
