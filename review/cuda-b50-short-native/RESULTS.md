# Confirmation with production flags

The first measurement used relocatable device code on both sides. src/ops/softmax_attention/sources.cmake assigns these launches to ninferno_ops_non_rdc on the tested targets. This repeat therefore uses -rdc=false for every arm. It preserves the exact seeds, shapes, code, comparison order and timing protocol of the original proofb and proof8 kits. The build flag and resulting file digests are the only kit changes. Use this repeat for the performance claims.

For #2410, keep the current #2437 schedule and assign two warps to each 16-query group when all 32-row CTAs fit in one wave. Each warp keeps half of PV. BF16 and FP8 with half sums exchange the original FP16 partials in 8 KiB of shared memory and add upper plus lower in FP32. The FP8 path with an uninterrupted FP32 sum splits independent key columns, preserving its complete reduction.

This keeps the original query and cache formats, key cuts, sweep width, workspace, masks, FP16 rounding and final merge. BF16 still requires the whole-tile path. Admission is per parallel launch. The number of 32-row groups per KV head times KV heads times launch blocks must fit on the available SMs. No model or GPU identifiers drive this decision.

Timings include the grouped prompt launch and its merge at D256. The final kits cover 8/2, 16/2, 16/4 and 24/4 heads, paged generated cache data and both metadata modes. Each cell has nine paired rounds with reversed arm order. Ratios are geometric means across admitted cells only. The standalone baseline is #2437 at 6a3f5211a. The integrated FP8 baseline includes the SM120 change from #2434, the Ampere converter and the K8V4 worker hooks. The strongest comparison also includes a forced ordinary 32-row tile. Standalone and integrated runs use the same workloads. The ten FP8 cells below five percent against the best control all occur on the RTX 3090 when the standalone pair competes with the faster conversion branch. Integrated FP8 clears five percent against the strongest tested control in all 255 admitted cells.

| Group | Cells | vs own baseline | vs best | Worst vs best | At least +5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 standalone | 255 | 1.4874 | 1.4818 | 1.3323 | 255 |
| BF16 with overlays | 255 | 1.4871 | 1.4818 | 1.3338 | 255 |
| FP8 standalone | 255 | 1.6634 | 1.4629 | 1.0093 | 245 |
| FP8 with overlays | 255 | 1.6110 | 1.6053 | 1.5153 | 255 |

The final comparisons passed 7,776 byte checks across output, workspace and guards, including width 513 with 510 valid rows after 6,789 keys, signed zeros, empty lanes, chunked workspaces and admission boundaries. The added repository tests passed host syntax checking only. The timed runs used CUDA 12.8.93 on Linux. Both focused kits compiled under Windows with CUDA 13.4.59 as a separate build check, BF16 for sm_89 and FP8 for sm_120a. The two final kits invoke the public BF16 and FP8 launch functions and test the overlay launchers separately.

## Matched times at 16/4 heads

The columns use query count plus preceding keys, and explicit valid columns. Each time is the median in microseconds vs the corresponding original baseline. A fallback used the original dispatch. Remaining geometries, widths and the absent-metadata mode are in cells.csv.

| Launch | GPU | 17 + 2048 | 17 + 8192 | 64 + 2048 | 64 + 8192 |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 standalone | RTX 3090 | 71.17 -> 49.66 | 77.47 -> 77.31 (fallback) | 72.58 -> 72.69 (fallback) | 133.58 -> 133.30 (fallback) |
| BF16 standalone | RTX 4090 | 49.41 -> 34.82 | 52.22 -> 38.14 | 49.92 -> 35.33 | 90.09 -> 90.11 (fallback) |
| BF16 standalone | RTX 5080 | 45.88 -> 29.79 | 48.38 -> 48.32 (fallback) | 47.18 -> 47.15 (fallback) | 78.47 -> 78.49 (fallback) |
| BF16 standalone | RTX 5090 | 46.39 -> 29.88 | 49.06 -> 33.46 | 46.98 -> 30.66 | 50.19 -> 50.11 (fallback) |
| BF16 with overlays | RTX 3090 | 71.17 -> 49.66 | 77.47 -> 77.29 (fallback) | 72.58 -> 72.69 (fallback) | 133.58 -> 133.59 (fallback) |
| BF16 with overlays | RTX 4090 | 49.41 -> 34.69 | 52.22 -> 38.14 | 49.92 -> 35.31 | 90.09 -> 90.07 (fallback) |
| BF16 with overlays | RTX 5080 | 45.88 -> 29.76 | 48.38 -> 48.37 (fallback) | 47.18 -> 47.15 (fallback) | 78.47 -> 78.35 (fallback) |
| BF16 with overlays | RTX 5090 | 46.39 -> 30.03 | 49.06 -> 33.27 | 46.98 -> 30.78 | 50.19 -> 50.20 (fallback) |
| FP8 standalone | RTX 3090 | 120.06 -> 71.64 | 127.94 -> 127.92 (fallback) | 126.81 -> 125.68 (fallback) | 173.45 -> 174.26 (fallback) |
| FP8 standalone | RTX 4090 | 55.94 -> 35.84 | 58.55 -> 38.34 | 57.09 -> 36.80 | 77.82 -> 77.57 (fallback) |
| FP8 standalone | RTX 5080 | 50.40 -> 30.56 | 52.40 -> 52.58 (fallback) | 51.29 -> 51.31 (fallback) | 74.97 -> 74.95 (fallback) |
| FP8 standalone | RTX 5090 | 51.24 -> 31.05 | 53.26 -> 33.79 | 51.62 -> 31.72 | 54.22 -> 54.32 (fallback) |
| FP8 with overlays | RTX 3090 | 98.43 -> 60.16 | 105.41 -> 105.66 (fallback) | 95.22 -> 94.72 (fallback) | 137.67 -> 138.24 (fallback) |
| FP8 with overlays | RTX 4090 | 55.92 -> 35.84 | 58.53 -> 38.34 | 57.06 -> 36.84 | 77.82 -> 77.82 (fallback) |
| FP8 with overlays | RTX 5080 | 45.38 -> 28.86 | 47.74 -> 47.70 (fallback) | 46.35 -> 46.31 (fallback) | 70.83 -> 70.86 (fallback) |
| FP8 with overlays | RTX 5090 | 46.14 -> 29.25 | 48.13 -> 31.71 | 46.62 -> 29.96 | 49.10 -> 49.07 (fallback) |

## Admitted calls by device

| Group | Cells | vs own baseline | vs best | Worst vs best | At least +5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 standalone RTX 3090 | 54 | 1.4601 | 1.4525 | 1.3433 | 54 |
| BF16 standalone RTX 4090 | 67 | 1.4391 | 1.4351 | 1.3699 | 67 |
| BF16 standalone RTX 5080 | 55 | 1.5328 | 1.5230 | 1.4276 | 55 |
| BF16 standalone RTX 5090 | 79 | 1.5170 | 1.5142 | 1.3323 | 79 |
| BF16 with overlays RTX 3090 | 54 | 1.4604 | 1.4534 | 1.3433 | 54 |
| BF16 with overlays RTX 4090 | 67 | 1.4392 | 1.4344 | 1.3706 | 67 |
| BF16 with overlays RTX 5080 | 55 | 1.5323 | 1.5238 | 1.4190 | 55 |
| BF16 with overlays RTX 5090 | 79 | 1.5160 | 1.5136 | 1.3338 | 79 |
| FP8 standalone RTX 3090 | 54 | 1.7798 | 1.2426 | 1.0093 | 44 |
| FP8 standalone RTX 4090 | 67 | 1.5962 | 1.5900 | 1.5262 | 67 |
| FP8 standalone RTX 5080 | 55 | 1.6616 | 1.5049 | 1.4385 | 55 |
| FP8 standalone RTX 5090 | 79 | 1.6459 | 1.4941 | 1.4226 | 79 |
| FP8 with overlays RTX 3090 | 54 | 1.6779 | 1.6701 | 1.6107 | 54 |
| FP8 with overlays RTX 4090 | 67 | 1.5940 | 1.5880 | 1.5265 | 67 |
| FP8 with overlays RTX 5080 | 55 | 1.6046 | 1.5968 | 1.5282 | 55 |
| FP8 with overlays RTX 5090 | 79 | 1.5855 | 1.5827 | 1.5153 | 79 |

## Unchanged routing outside one wave

At 64 queries after 8,192 keys, 16/4 heads would take 288 CTAs. All tested boards keep their existing launch there. Outside the one-wave region, BF16 averaged 1.0000x and integrated FP8 0.9998x vs their own baselines. Forced alternatives sometimes beat both defaults. All fallback results are retained. The prefix plus the turn is the visible capacity in these tests. A larger declared capacity can change admission. These are isolated attention calls on generated inputs.

| Group | GPU | Cells | GM vs own baseline | Worst vs own | Worst vs forced or own |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 standalone | RTX 3090 | 42 | 1.0000 | 0.9966 | 0.9966 |
| BF16 standalone | RTX 4090 | 29 | 0.9994 | 0.9964 | 0.9964 |
| BF16 standalone | RTX 5080 | 41 | 1.0004 | 0.9971 | 0.9971 |
| BF16 standalone | RTX 5090 | 17 | 0.9997 | 0.9941 | 0.9941 |
| BF16 with overlays | RTX 3090 | 42 | 0.9999 | 0.9967 | 0.9967 |
| BF16 with overlays | RTX 4090 | 29 | 0.9994 | 0.9951 | 0.9951 |
| BF16 with overlays | RTX 5080 | 41 | 1.0003 | 0.9953 | 0.9953 |
| BF16 with overlays | RTX 5090 | 17 | 0.9997 | 0.9951 | 0.9951 |
| FP8 standalone | RTX 3090 | 42 | 1.0000 | 0.9957 | 0.7425 |
| FP8 standalone | RTX 4090 | 29 | 0.9995 | 0.9966 | 0.8026 |
| FP8 standalone | RTX 5080 | 41 | 1.0001 | 0.9949 | 0.7042 |
| FP8 standalone | RTX 5090 | 17 | 0.9994 | 0.9968 | 0.9003 |
| FP8 with overlays | RTX 3090 | 42 | 1.0004 | 0.9895 | 0.9511 |
| FP8 with overlays | RTX 4090 | 29 | 0.9995 | 0.9962 | 0.7990 |
| FP8 with overlays | RTX 5080 | 41 | 0.9995 | 0.9905 | 0.7362 |
| FP8 with overlays | RTX 5090 | 17 | 0.9998 | 0.9952 | 0.9952 |

The packet records 3,456 per-arm summaries from 31,104 forward/reverse event pairs. Results are interpreted per cell. They do not model production shape frequencies. All timings and losses remain available for independent comparisons.
