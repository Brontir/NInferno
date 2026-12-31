# Confirmation of paired prompt attention

Timings include the grouped prompt launch and its merge at D256. The final kits cover 8/2, 16/2, 16/4 and 24/4 heads, paged generated cache data and both metadata modes. Each cell has nine paired rounds with reversed arm order. Ratios are geometric means across admitted cells only. The standalone baseline is #2437 at 6a3f5211a. The integrated FP8 baseline includes the SM120 change from #2434, the Ampere converter and the K8V4 worker hooks. The strongest comparison also includes a forced ordinary 32-row tile. Standalone and integration columns measure the same workloads and are not additive.

| Group | Cells | vs own baseline | vs best | Worst vs best | At least +5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 standalone | 255 | 1.4695 | 1.4662 | 1.3214 | 255 |
| BF16 with overlays | 255 | 1.4696 | 1.4662 | 1.3211 | 255 |
| FP8 standalone | 255 | 1.6594 | 1.4513 | 1.0367 | 252 |
| FP8 with overlays | 255 | 1.5998 | 1.5880 | 1.4878 | 255 |

The final comparisons passed 7,776 byte checks across output, workspace and guards, including width 513 with 510 valid rows after 6,789 keys, signed zeros, empty lanes, chunked workspaces and admission boundaries. All 13,556 checks across the full search passed. The added repository tests passed host syntax checking only. The timed runs used CUDA 12.8.93 on Linux. All five combined CUDA prompt translation units compiled for sm_120a on Windows with CUDA 13.4.59. The two final kits invoke the public BF16 and FP8 launch functions and test the overlay launchers separately.

## Matched times at 16/4 heads

The columns use query count plus preceding keys, and explicit valid columns. Each time is the median in microseconds vs the corresponding original baseline. A fallback used the original dispatch. Remaining geometries, widths and the absent-metadata mode are in cells.csv.

| Launch | GPU | 17 + 2048 | 17 + 8192 | 64 + 2048 | 64 + 8192 |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 standalone | RTX 3090 | 72.31 -> 51.20 | 78.06 -> 77.82 (fallback) | 73.47 -> 73.46 (fallback) | 138.46 -> 138.24 (fallback) |
| BF16 standalone | RTX 4090 | 48.50 -> 34.78 | 51.63 -> 38.58 | 49.41 -> 36.03 | 91.14 -> 91.34 (fallback) |
| BF16 standalone | RTX 5080 | 45.64 -> 29.94 | 48.28 -> 48.26 (fallback) | 46.64 -> 46.66 (fallback) | 77.98 -> 77.99 (fallback) |
| BF16 standalone | RTX 5090 | 44.32 -> 28.95 | 46.62 -> 32.40 | 44.82 -> 29.56 | 48.62 -> 48.64 (fallback) |
| BF16 with overlays | RTX 3090 | 72.31 -> 51.33 | 78.06 -> 77.82 (fallback) | 73.47 -> 73.47 (fallback) | 138.46 -> 138.24 (fallback) |
| BF16 with overlays | RTX 4090 | 48.50 -> 34.78 | 51.63 -> 38.40 | 49.41 -> 35.94 | 91.14 -> 91.33 (fallback) |
| BF16 with overlays | RTX 5080 | 45.64 -> 29.77 | 48.28 -> 48.26 (fallback) | 46.64 -> 46.63 (fallback) | 77.98 -> 77.96 (fallback) |
| BF16 with overlays | RTX 5090 | 44.32 -> 29.00 | 46.62 -> 32.38 | 44.82 -> 29.52 | 48.62 -> 48.28 (fallback) |
| FP8 standalone | RTX 3090 | 116.99 -> 69.63 | 124.67 -> 124.64 (fallback) | 125.42 -> 126.46 (fallback) | 171.26 -> 172.29 (fallback) |
| FP8 standalone | RTX 4090 | 55.68 -> 36.22 | 58.62 -> 38.91 | 56.58 -> 37.12 | 77.81 -> 77.78 (fallback) |
| FP8 standalone | RTX 5080 | 50.97 -> 30.60 | 52.54 -> 52.65 (fallback) | 51.09 -> 51.07 (fallback) | 73.52 -> 73.44 (fallback) |
| FP8 standalone | RTX 5090 | 51.76 -> 31.18 | 53.46 -> 33.75 | 51.86 -> 31.86 | 54.50 -> 54.29 (fallback) |
| FP8 with overlays | RTX 3090 | 94.32 -> 58.62 | 102.40 -> 102.65 (fallback) | 93.70 -> 94.21 (fallback) | 134.91 -> 136.19 (fallback) |
| FP8 with overlays | RTX 4090 | 55.80 -> 36.22 | 58.62 -> 38.91 | 56.58 -> 37.10 | 77.82 -> 77.82 (fallback) |
| FP8 with overlays | RTX 5080 | 45.36 -> 28.97 | 47.34 -> 47.28 (fallback) | 45.74 -> 45.71 (fallback) | 69.04 -> 68.91 (fallback) |
| FP8 with overlays | RTX 5090 | 46.43 -> 29.32 | 48.13 -> 31.74 | 46.60 -> 30.25 | 49.11 -> 49.11 (fallback) |

## Admitted calls by device

| Group | Cells | vs own baseline | vs best | Worst vs best | At least +5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 standalone RTX 3090 | 54 | 1.4292 | 1.4252 | 1.3415 | 54 |
| BF16 standalone RTX 4090 | 67 | 1.4114 | 1.4082 | 1.3290 | 67 |
| BF16 standalone RTX 5080 | 55 | 1.5251 | 1.5202 | 1.4382 | 55 |
| BF16 standalone RTX 5090 | 79 | 1.5103 | 1.5085 | 1.3214 | 79 |
| BF16 with overlays RTX 3090 | 54 | 1.4306 | 1.4262 | 1.3456 | 54 |
| BF16 with overlays RTX 4090 | 67 | 1.4101 | 1.4067 | 1.3342 | 67 |
| BF16 with overlays RTX 5080 | 55 | 1.5254 | 1.5209 | 1.4502 | 55 |
| BF16 with overlays RTX 5090 | 79 | 1.5105 | 1.5086 | 1.3211 | 79 |
| FP8 standalone RTX 3090 | 54 | 1.7714 | 1.2472 | 1.0367 | 51 |
| FP8 standalone RTX 4090 | 67 | 1.5698 | 1.5616 | 1.4943 | 67 |
| FP8 standalone RTX 5080 | 55 | 1.6706 | 1.4930 | 1.4340 | 55 |
| FP8 standalone RTX 5090 | 79 | 1.6556 | 1.4833 | 1.4107 | 79 |
| FP8 with overlays RTX 3090 | 54 | 1.6795 | 1.6682 | 1.6022 | 54 |
| FP8 with overlays RTX 4090 | 67 | 1.5703 | 1.5622 | 1.5000 | 67 |
| FP8 with overlays RTX 5080 | 55 | 1.5923 | 1.5737 | 1.4954 | 55 |
| FP8 with overlays RTX 5090 | 79 | 1.5774 | 1.5668 | 1.4878 | 79 |

## Unchanged routing outside one wave

At 64 queries after 8,192 keys, 16/4 heads would take 288 CTAs. All tested boards keep their existing launch there. Outside the one-wave region, BF16 averaged 0.9997x and integrated FP8 1.0001x vs their own baselines. Forced alternatives sometimes beat both defaults. All fallback results are retained. The prefix plus the turn is the visible capacity in these tests. A larger declared capacity can change admission. These are isolated attention calls on generated inputs.

| Group | GPU | Cells | GM vs own baseline | Worst vs own | Worst vs forced or own |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 standalone | RTX 3090 | 42 | 0.9994 | 0.9967 | 0.9967 |
| BF16 standalone | RTX 4090 | 29 | 0.9993 | 0.9951 | 0.9951 |
| BF16 standalone | RTX 5080 | 41 | 1.0003 | 0.9962 | 0.9962 |
| BF16 standalone | RTX 5090 | 17 | 0.9998 | 0.9934 | 0.9934 |
| BF16 with overlays | RTX 3090 | 42 | 1.0000 | 0.9968 | 0.9968 |
| BF16 with overlays | RTX 4090 | 29 | 0.9990 | 0.9949 | 0.9949 |
| BF16 with overlays | RTX 5080 | 41 | 1.0003 | 0.9962 | 0.9962 |
| BF16 with overlays | RTX 5090 | 17 | 1.0009 | 0.9961 | 0.9961 |
| FP8 standalone | RTX 3090 | 42 | 0.9990 | 0.9874 | 0.7410 |
| FP8 standalone | RTX 4090 | 29 | 1.0000 | 0.9967 | 0.7987 |
| FP8 standalone | RTX 5080 | 41 | 1.0000 | 0.9922 | 0.6869 |
| FP8 standalone | RTX 5090 | 17 | 1.0008 | 0.9962 | 0.8949 |
| FP8 with overlays | RTX 3090 | 42 | 1.0006 | 0.9868 | 0.9330 |
| FP8 with overlays | RTX 4090 | 29 | 0.9998 | 0.9961 | 0.7988 |
| FP8 with overlays | RTX 5080 | 41 | 1.0000 | 0.9910 | 0.7285 |
| FP8 with overlays | RTX 5090 | 17 | 0.9996 | 0.9928 | 0.9928 |

The packet records 7,724 per-arm summaries from 64,052 forward/reverse event pairs. Results are interpreted per cell. They do not model production shape frequencies. All timings and losses remain available for independent comparisons.
