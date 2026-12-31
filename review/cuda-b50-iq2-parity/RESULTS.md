# Confirmation on held-out IQ2 layers

The pinned Qwen4 35B-A3B UD-IQ2_XXS uses mixed IQ2_XXS Gate and IQ2_XS Up plus IQ2_XS Down on blocks 0-23, and combined IQ2_XS GateUp on 24-31. UD-IQ2_XS has combined IQ2_XS GateUp on its first 24 blocks. On the grouped prefill route at 256 experts, top-k 8, 385-1024 tokens give 32-slot jobs and 1025+ give 64 where two wide CTAs fit. Only the mixed path changes at 32 slots.

Confirmation used full real-weight banks on held-out blocks 23 and 24, generated activations and routing, and the same job list for every arm. One graph node for GateUp or Down, two for mixed. Each control and candidate has seven ABBA/BAAB event samples. Ratios are geometric means of paired median speedups. A is the ordinary matching-width unrestricted tile. The strongest control per case also considers the opposite width, a forced 16-slot split, a two-CTA 32-slot carveout and, for Down, paired stores alone.

| Group | Cells | vs A | vs best | Worst vs best | At least +5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed Gate + Up, 32 | 45 | 1.0847 | 1.0726 | 0.9236 | 37 |
| Mixed Gate + Up, 64 | 70 | 1.1629 | 1.0850 | 1.0010 | 60 |
| XS GateUp, 64 | 70 | 1.1893 | 1.1375 | 1.0294 | 68 |
| XS Down, 64 | 70 | 1.2844 | 1.1250 | 1.0272 | 66 |
| All real banks | 255 | 1.1878 | 1.1079 | 0.9236 | 231 |

| Group | Cells | vs A | vs best | Worst vs best | At least +5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 3090 | 51 | 1.1925 | 1.1339 | 0.9982 | 49 |
| RTX 4080 SUPER | 51 | 1.1775 | 1.1199 | 1.0128 | 48 |
| RTX 4090 | 51 | 1.1663 | 1.1010 | 1.0010 | 43 |
| RTX 5070 Ti | 51 | 1.2240 | 1.0941 | 0.9236 | 44 |
| RTX 5080 | 51 | 1.1794 | 1.0913 | 1.0141 | 47 |
| Synthetic only | 80 | 1.2404 | 1.1040 | 0.9394 | 68 |

All 255 real-weight cases beat A. Two lost to the forced 16-slot split on perfectly balanced T=512, by 7.64% on RTX 5070 Ti and 0.18% on RTX 3090. Synthetic mixed K=1024/3072 lost up to 6.06% vs the best forced alternative and 0.93% vs A. The 5070 Ti had unusually high absolute times. Compare within each device. Activation quantization, routing, combine and model execution are outside these timings.

Zero mismatches in 3,300 confirmation checks and 12,586 across the search including controls. Every BF16 output byte and mixed gate temporary matched A. Separate sampled raw-block scalar checks, output guards and dispatch refusals also passed. Local sm_89 and sm_120a codebook builds passed both on #2436 and with #2431 resolved. The repository test additions passed host syntax checking only. The isolated production helper ran on all five confirmation GPUs.

## Selected spread routes

All times in microseconds. The best comparator is identified by its arm. Each normalized ratio uses that arm's own paired A measurements. See README.md for every control and cells.csv for all cases.

| GPU | T | Projection, width | A -> B us | Best control | vs best |
| --- | ---: | --- | ---: | --- | ---: |
| RTX 3090 | 512 | Mixed Gate + Up, 32 | 859.1 -> 748.0 | P | 1.1061 |
| RTX 3090 | 1024 | Mixed Gate + Up, 32 | 1046.5 -> 905.7 | A | 1.1555 |
| RTX 3090 | 1025 | Mixed Gate + Up, 64 | 1430.5 -> 930.8 | W | 1.1555 |
| RTX 3090 | 2048 | Mixed Gate + Up, 64 | 1777.2 -> 1529.3 | W | 1.1470 |
| RTX 3090 | 4096 | Mixed Gate + Up, 64 | 2910.2 -> 2608.1 | A | 1.1161 |
| RTX 3090 | 1025 | XS GateUp, 64 | 1477.1 -> 1025.0 | Q | 1.1585 |
| RTX 3090 | 2048 | XS GateUp, 64 | 1799.2 -> 1488.9 | A | 1.2085 |
| RTX 3090 | 4096 | XS GateUp, 64 | 2970.6 -> 2591.7 | A | 1.1468 |
| RTX 3090 | 1025 | XS Down, 64 | 838.7 -> 589.8 | Q | 1.2196 |
| RTX 3090 | 2048 | XS Down, 64 | 1042.4 -> 825.9 | L | 1.1636 |
| RTX 3090 | 4096 | XS Down, 64 | 1773.1 -> 1443.3 | L | 1.1141 |
| RTX 4080 SUPER | 512 | Mixed Gate + Up, 32 | 507.4 -> 460.3 | A | 1.1003 |
| RTX 4080 SUPER | 1024 | Mixed Gate + Up, 32 | 655.9 -> 582.1 | A | 1.1257 |
| RTX 4080 SUPER | 1025 | Mixed Gate + Up, 64 | 884.7 -> 589.8 | W | 1.1245 |
| RTX 4080 SUPER | 2048 | Mixed Gate + Up, 64 | 1126.4 -> 983.6 | W | 1.1255 |
| RTX 4080 SUPER | 4096 | Mixed Gate + Up, 64 | 1833.0 -> 1650.7 | A | 1.1104 |
| RTX 4080 SUPER | 1025 | XS GateUp, 64 | 903.7 -> 645.6 | Q | 1.1232 |
| RTX 4080 SUPER | 2048 | XS GateUp, 64 | 1124.4 -> 937.0 | A | 1.2013 |
| RTX 4080 SUPER | 4096 | XS GateUp, 64 | 1851.4 -> 1612.2 | A | 1.1484 |
| RTX 4080 SUPER | 1025 | XS Down, 64 | 514.0 -> 369.2 | W | 1.2056 |
| RTX 4080 SUPER | 2048 | XS Down, 64 | 650.2 -> 518.1 | L | 1.1524 |
| RTX 4080 SUPER | 4096 | XS Down, 64 | 1106.4 -> 893.4 | L | 1.1060 |
| RTX 4090 | 512 | Mixed Gate + Up, 32 | 328.7 -> 307.7 | A | 1.0648 |
| RTX 4090 | 1024 | Mixed Gate + Up, 32 | 412.7 -> 386.0 | A | 1.0690 |
| RTX 4090 | 1025 | Mixed Gate + Up, 64 | 535.6 -> 397.7 | W | 1.0539 |
| RTX 4090 | 2048 | Mixed Gate + Up, 64 | 733.2 -> 645.6 | W | 1.1189 |
| RTX 4090 | 4096 | Mixed Gate + Up, 64 | 1195.0 -> 1088.0 | A | 1.0984 |
| RTX 4090 | 1025 | XS GateUp, 64 | 575.0 -> 417.7 | W | 1.1099 |
| RTX 4090 | 2048 | XS GateUp, 64 | 731.1 -> 614.9 | A | 1.1821 |
| RTX 4090 | 4096 | XS GateUp, 64 | 1201.2 -> 1049.1 | A | 1.1444 |
| RTX 4090 | 1025 | XS Down, 64 | 309.8 -> 229.4 | W | 1.1560 |
| RTX 4090 | 2048 | XS Down, 64 | 422.3 -> 329.7 | L | 1.1398 |
| RTX 4090 | 4096 | XS Down, 64 | 739.8 -> 565.8 | L | 1.1170 |
| RTX 5070 Ti | 512 | Mixed Gate + Up, 32 | 1080.1 -> 1023.3 | P | 1.0425 |
| RTX 5070 Ti | 1024 | Mixed Gate + Up, 32 | 1320.9 -> 1246.7 | A | 1.0594 |
| RTX 5070 Ti | 1025 | Mixed Gate + Up, 64 | 1979.0 -> 1266.6 | W | 1.0621 |
| RTX 5070 Ti | 2048 | Mixed Gate + Up, 64 | 2512.7 -> 2145.5 | W | 1.0201 |
| RTX 5070 Ti | 4096 | Mixed Gate + Up, 64 | 4124.1 -> 3641.9 | W | 1.0857 |
| RTX 5070 Ti | 1025 | XS GateUp, 64 | 2074.4 -> 1414.8 | W | 1.0294 |
| RTX 5070 Ti | 2048 | XS GateUp, 64 | 2556.7 -> 2055.5 | W | 1.1468 |
| RTX 5070 Ti | 4096 | XS GateUp, 64 | 4187.8 -> 3589.5 | A | 1.1667 |
| RTX 5070 Ti | 1025 | XS Down, 64 | 1173.5 -> 776.8 | W | 1.0548 |
| RTX 5070 Ti | 2048 | XS Down, 64 | 1529.2 -> 1097.2 | L | 1.1993 |
| RTX 5070 Ti | 4096 | XS Down, 64 | 2575.6 -> 1911.6 | L | 1.1441 |
| RTX 5080 | 512 | Mixed Gate + Up, 32 | 460.0 -> 432.7 | A | 1.0636 |
| RTX 5080 | 1024 | Mixed Gate + Up, 32 | 616.4 -> 583.9 | A | 1.0555 |
| RTX 5080 | 1025 | Mixed Gate + Up, 64 | 806.2 -> 544.0 | W | 1.0613 |
| RTX 5080 | 2048 | Mixed Gate + Up, 64 | 1041.4 -> 904.3 | W | 1.0326 |
| RTX 5080 | 4096 | Mixed Gate + Up, 64 | 1699.0 -> 1521.0 | W | 1.1031 |
| RTX 5080 | 1025 | XS GateUp, 64 | 831.7 -> 592.6 | W | 1.0348 |
| RTX 5080 | 2048 | XS GateUp, 64 | 1056.8 -> 881.4 | W | 1.1552 |
| RTX 5080 | 4096 | XS GateUp, 64 | 1723.7 -> 1517.6 | A | 1.1348 |
| RTX 5080 | 1025 | XS Down, 64 | 466.0 -> 328.0 | W | 1.0450 |
| RTX 5080 | 2048 | XS Down, 64 | 585.2 -> 453.1 | L | 1.1752 |
| RTX 5080 | 4096 | XS Down, 64 | 1040.4 -> 833.6 | L | 1.0984 |

## Every loss to the strongest forced or ordinary control

| GPU | Bank | Width | T | Skew | vs A | Control | vs best |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| RTX 3090 | mixed | 32 | 512 | 2 | 1.1449 | P | 0.9982 |
| RTX 4090 | syn3072_mixed | 32 | 256 | 1 | 0.9972 | A | 0.9972 |
| RTX 4090 | syn3072_mixed | 32 | 512 | 1 | 0.9907 | A | 0.9907 |
| RTX 4090 | syn3072_mixed | 64 | 640 | 1 | 1.2133 | W | 0.9992 |
| RTX 5070 Ti | mixed | 32 | 512 | 2 | 1.0599 | P | 0.9236 |
| RTX 5070 Ti | syn1024_mixed | 64 | 2048 | 1 | 1.0564 | W | 0.9414 |
| RTX 5080 | syn1024_mixed | 64 | 640 | 1 | 1.2748 | Q | 0.9895 |
| RTX 5080 | syn1024_mixed | 64 | 2048 | 1 | 1.0470 | W | 0.9394 |
