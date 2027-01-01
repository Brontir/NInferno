# D128 gated RMSNorm replay

Median paired speedups vs the current launcher selection, geometric mean across cases. Short means the original path prefetches the gates. Dynamic and fixed controls use the existing general kernel. Grid indexes each group, token and position in the group directly. Plain removes the permutation branch entirely.

| Phase | GPU | Kernel | Heads | Layout | Prefetch | Cache | N | Geomean | ≥1.05× | Below parity | Minimum |
|---|---|---|---:|---|---|---|---:|---:|---:|---:|---:|
| pilot | RTX 3090 | dyn128 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0263 | 2 | 1 | 0.9472 |
| pilot | RTX 3090 | dyn128 | 32 | ordinary sigmoid | 0 | cold | 6 | 0.9942 | 0 | 3 | 0.9630 |
| pilot | RTX 3090 | dyn128 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0163 | 2 | 2 | 0.9447 |
| pilot | RTX 3090 | dyn128 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.0074 | 0 | 3 | 0.9687 |
| pilot | RTX 3090 | fixed128 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0577 | 3 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed128 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0026 | 1 | 4 | 0.9703 |
| pilot | RTX 3090 | fixed128 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0677 | 4 | 2 | 0.9795 |
| pilot | RTX 3090 | fixed128 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.0499 | 3 | 3 | 0.9739 |
| pilot | RTX 3090 | fixed256 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0447 | 2 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed256 | 32 | ordinary sigmoid | 0 | cold | 6 | 0.9982 | 1 | 4 | 0.9630 |
| pilot | RTX 3090 | fixed256 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0770 | 4 | 1 | 0.9926 |
| pilot | RTX 3090 | fixed256 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.0460 | 2 | 3 | 0.9763 |
| pilot | RTX 3090 | fixed512 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0745 | 4 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed512 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0023 | 1 | 4 | 0.9703 |
| pilot | RTX 3090 | fixed512 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0650 | 4 | 0 | 1.0405 |
| pilot | RTX 3090 | fixed512 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.0383 | 2 | 3 | 0.9716 |
| pilot | RTX 3090 | plain128 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0583 | 3 | 2 | 0.9629 |
| pilot | RTX 3090 | plain128 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0028 | 1 | 4 | 0.9630 |
| pilot | RTX 3090 | plain128 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0739 | 4 | 1 | 0.9795 |
| pilot | RTX 3090 | plain128 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.0498 | 3 | 3 | 0.9738 |
| pilot | RTX 3090 | plain256 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0239 | 3 | 1 | 0.9258 |
| pilot | RTX 3090 | plain256 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0036 | 1 | 4 | 0.9703 |
| pilot | RTX 3090 | plain256 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0907 | 4 | 1 | 0.9923 |
| pilot | RTX 3090 | plain256 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.0460 | 2 | 3 | 0.9764 |
| pilot | RTX 3090 | plain512 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0714 | 4 | 0 | 1.0000 |
| pilot | RTX 3090 | plain512 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0043 | 1 | 3 | 0.9703 |
| pilot | RTX 3090 | plain512 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0712 | 5 | 0 | 1.0446 |
| pilot | RTX 3090 | plain512 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.0379 | 2 | 3 | 0.9688 |
| pilot | RTX 3090 | dyn128 | 32 | tiled silu | 1 | cold | 6 | 1.0481 | 3 | 1 | 0.9541 |
| pilot | RTX 3090 | dyn128 | 32 | tiled silu | 0 | cold | 6 | 1.0218 | 0 | 0 | 1.0019 |
| pilot | RTX 3090 | dyn128 | 32 | tiled silu | 1 | warm | 6 | 1.0384 | 2 | 1 | 0.9625 |
| pilot | RTX 3090 | dyn128 | 32 | tiled silu | 0 | warm | 6 | 1.0386 | 2 | 0 | 1.0206 |
| pilot | RTX 3090 | fixed128 | 32 | tiled silu | 1 | cold | 6 | 1.0811 | 3 | 0 | 1.0031 |
| pilot | RTX 3090 | fixed128 | 32 | tiled silu | 0 | cold | 6 | 1.0295 | 1 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed128 | 32 | tiled silu | 1 | warm | 6 | 1.1124 | 5 | 0 | 1.0235 |
| pilot | RTX 3090 | fixed128 | 32 | tiled silu | 0 | warm | 6 | 1.0842 | 3 | 0 | 1.0081 |
| pilot | RTX 3090 | fixed256 | 32 | tiled silu | 1 | cold | 6 | 1.0502 | 2 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed256 | 32 | tiled silu | 0 | cold | 6 | 1.0348 | 2 | 0 | 1.0075 |
| pilot | RTX 3090 | fixed256 | 32 | tiled silu | 1 | warm | 6 | 1.1070 | 5 | 0 | 1.0116 |
| pilot | RTX 3090 | fixed256 | 32 | tiled silu | 0 | warm | 6 | 1.0774 | 3 | 0 | 1.0041 |
| pilot | RTX 3090 | fixed512 | 32 | tiled silu | 1 | cold | 6 | 1.0466 | 3 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed512 | 32 | tiled silu | 0 | cold | 6 | 1.0296 | 1 | 0 | 1.0040 |
| pilot | RTX 3090 | fixed512 | 32 | tiled silu | 1 | warm | 6 | 1.0530 | 5 | 0 | 1.0118 |
| pilot | RTX 3090 | fixed512 | 32 | tiled silu | 0 | warm | 6 | 1.0637 | 2 | 0 | 1.0123 |
| pilot | RTX 3090 | uint | 32 | tiled silu | 1 | cold | 6 | 1.1261 | 6 | 0 | 1.0621 |
| pilot | RTX 3090 | uint | 32 | tiled silu | 0 | cold | 6 | 1.0486 | 2 | 0 | 1.0080 |
| pilot | RTX 3090 | uint | 32 | tiled silu | 1 | warm | 6 | 1.2382 | 6 | 0 | 1.1223 |
| pilot | RTX 3090 | uint | 32 | tiled silu | 0 | warm | 6 | 1.1349 | 3 | 0 | 1.0109 |
| pilot | RTX 3090 | grid128 | 32 | tiled silu | 1 | cold | 6 | 1.1342 | 6 | 0 | 1.0769 |
| pilot | RTX 3090 | grid128 | 32 | tiled silu | 0 | cold | 6 | 1.0320 | 1 | 0 | 1.0000 |
| pilot | RTX 3090 | grid128 | 32 | tiled silu | 1 | warm | 6 | 1.2282 | 6 | 0 | 1.1269 |
| pilot | RTX 3090 | grid128 | 32 | tiled silu | 0 | warm | 6 | 1.1606 | 3 | 0 | 1.0164 |
| pilot | RTX 3090 | grid256 | 32 | tiled silu | 1 | cold | 6 | 1.1033 | 5 | 0 | 1.0058 |
| pilot | RTX 3090 | grid256 | 32 | tiled silu | 0 | cold | 6 | 1.0250 | 1 | 1 | 0.9873 |
| pilot | RTX 3090 | grid256 | 32 | tiled silu | 1 | warm | 6 | 1.2456 | 6 | 0 | 1.1173 |
| pilot | RTX 3090 | grid256 | 32 | tiled silu | 0 | warm | 6 | 1.1537 | 3 | 0 | 1.0134 |
| pilot | RTX 3090 | grid512 | 32 | tiled silu | 1 | cold | 6 | 1.0938 | 6 | 0 | 1.0590 |
| pilot | RTX 3090 | grid512 | 32 | tiled silu | 0 | cold | 6 | 1.0354 | 1 | 1 | 0.9984 |
| pilot | RTX 3090 | grid512 | 32 | tiled silu | 1 | warm | 6 | 1.1986 | 6 | 0 | 1.1369 |
| pilot | RTX 3090 | grid512 | 32 | tiled silu | 0 | warm | 6 | 1.1457 | 3 | 0 | 1.0135 |
| pilot | RTX 3090 | dyn128 | 48 | ordinary silu | 1 | cold | 5 | 1.0033 | 0 | 1 | 0.9629 |
| pilot | RTX 3090 | dyn128 | 48 | ordinary silu | 0 | cold | 7 | 1.0084 | 1 | 3 | 0.9746 |
| pilot | RTX 3090 | dyn128 | 48 | ordinary silu | 1 | warm | 5 | 1.0481 | 3 | 1 | 0.9713 |
| pilot | RTX 3090 | dyn128 | 48 | ordinary silu | 0 | warm | 7 | 1.0010 | 0 | 4 | 0.9732 |
| pilot | RTX 3090 | fixed128 | 48 | ordinary silu | 1 | cold | 5 | 1.0465 | 1 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed128 | 48 | ordinary silu | 0 | cold | 7 | 0.9863 | 0 | 5 | 0.9691 |
| pilot | RTX 3090 | fixed128 | 48 | ordinary silu | 1 | warm | 5 | 1.1264 | 5 | 0 | 1.0538 |
| pilot | RTX 3090 | fixed128 | 48 | ordinary silu | 0 | warm | 7 | 1.0336 | 3 | 4 | 0.9645 |
| pilot | RTX 3090 | fixed256 | 48 | ordinary silu | 1 | cold | 5 | 1.0583 | 2 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed256 | 48 | ordinary silu | 0 | cold | 7 | 0.9819 | 0 | 6 | 0.9653 |
| pilot | RTX 3090 | fixed256 | 48 | ordinary silu | 1 | warm | 5 | 1.1166 | 4 | 0 | 1.0305 |
| pilot | RTX 3090 | fixed256 | 48 | ordinary silu | 0 | warm | 7 | 1.0267 | 2 | 4 | 0.9682 |
| pilot | RTX 3090 | fixed512 | 48 | ordinary silu | 1 | cold | 5 | 1.0126 | 1 | 1 | 0.8944 |
| pilot | RTX 3090 | fixed512 | 48 | ordinary silu | 0 | cold | 7 | 0.9970 | 1 | 5 | 0.9752 |
| pilot | RTX 3090 | fixed512 | 48 | ordinary silu | 1 | warm | 5 | 1.0701 | 4 | 0 | 1.0367 |
| pilot | RTX 3090 | fixed512 | 48 | ordinary silu | 0 | warm | 7 | 1.0268 | 2 | 4 | 0.9732 |
| pilot | RTX 3090 | plain128 | 48 | ordinary silu | 1 | cold | 5 | 1.0677 | 3 | 0 | 1.0000 |
| pilot | RTX 3090 | plain128 | 48 | ordinary silu | 0 | cold | 7 | 0.9948 | 0 | 5 | 0.9691 |
| pilot | RTX 3090 | plain128 | 48 | ordinary silu | 1 | warm | 5 | 1.1332 | 5 | 0 | 1.0580 |
| pilot | RTX 3090 | plain128 | 48 | ordinary silu | 0 | warm | 7 | 1.0377 | 3 | 4 | 0.9629 |
| pilot | RTX 3090 | plain256 | 48 | ordinary silu | 1 | cold | 5 | 1.0337 | 2 | 1 | 0.9866 |
| pilot | RTX 3090 | plain256 | 48 | ordinary silu | 0 | cold | 7 | 0.9975 | 0 | 5 | 0.9734 |
| pilot | RTX 3090 | plain256 | 48 | ordinary silu | 1 | warm | 5 | 1.1203 | 4 | 0 | 1.0392 |
| pilot | RTX 3090 | plain256 | 48 | ordinary silu | 0 | warm | 7 | 1.0303 | 2 | 4 | 0.9696 |
| pilot | RTX 3090 | plain512 | 48 | ordinary silu | 1 | cold | 5 | 1.0112 | 2 | 2 | 0.9488 |
| pilot | RTX 3090 | plain512 | 48 | ordinary silu | 0 | cold | 7 | 0.9952 | 0 | 3 | 0.9740 |
| pilot | RTX 3090 | plain512 | 48 | ordinary silu | 1 | warm | 5 | 1.0847 | 5 | 0 | 1.0680 |
| pilot | RTX 3090 | plain512 | 48 | ordinary silu | 0 | warm | 7 | 1.0258 | 2 | 3 | 0.9750 |
| pilot | RTX 3090 | dyn128 | 48 | tiled silu | 1 | cold | 5 | 1.0120 | 1 | 1 | 0.9564 |
| pilot | RTX 3090 | dyn128 | 48 | tiled silu | 0 | cold | 7 | 1.0270 | 0 | 0 | 1.0000 |
| pilot | RTX 3090 | dyn128 | 48 | tiled silu | 1 | warm | 5 | 1.0638 | 3 | 0 | 1.0005 |
| pilot | RTX 3090 | dyn128 | 48 | tiled silu | 0 | warm | 7 | 1.0407 | 2 | 0 | 1.0263 |
| pilot | RTX 3090 | fixed128 | 48 | tiled silu | 1 | cold | 5 | 1.0661 | 3 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed128 | 48 | tiled silu | 0 | cold | 7 | 1.0115 | 0 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed128 | 48 | tiled silu | 1 | warm | 5 | 1.1304 | 5 | 0 | 1.0874 |
| pilot | RTX 3090 | fixed128 | 48 | tiled silu | 0 | warm | 7 | 1.0726 | 3 | 0 | 1.0088 |
| pilot | RTX 3090 | fixed256 | 48 | tiled silu | 1 | cold | 5 | 1.0324 | 2 | 1 | 0.9981 |
| pilot | RTX 3090 | fixed256 | 48 | tiled silu | 0 | cold | 7 | 1.0123 | 0 | 0 | 1.0000 |
| pilot | RTX 3090 | fixed256 | 48 | tiled silu | 1 | warm | 5 | 1.1201 | 4 | 0 | 1.0465 |
| pilot | RTX 3090 | fixed256 | 48 | tiled silu | 0 | warm | 7 | 1.0709 | 3 | 0 | 1.0120 |
| pilot | RTX 3090 | fixed512 | 48 | tiled silu | 1 | cold | 5 | 1.0335 | 2 | 2 | 0.9969 |
| pilot | RTX 3090 | fixed512 | 48 | tiled silu | 0 | cold | 7 | 1.0173 | 0 | 0 | 1.0022 |
| pilot | RTX 3090 | fixed512 | 48 | tiled silu | 1 | warm | 5 | 1.0738 | 5 | 0 | 1.0537 |
| pilot | RTX 3090 | fixed512 | 48 | tiled silu | 0 | warm | 7 | 1.0612 | 3 | 0 | 1.0147 |
| pilot | RTX 3090 | uint | 48 | tiled silu | 1 | cold | 5 | 1.1142 | 4 | 0 | 1.0000 |
| pilot | RTX 3090 | uint | 48 | tiled silu | 0 | cold | 7 | 1.0433 | 2 | 0 | 1.0095 |
| pilot | RTX 3090 | uint | 48 | tiled silu | 1 | warm | 5 | 1.2600 | 5 | 0 | 1.1845 |
| pilot | RTX 3090 | uint | 48 | tiled silu | 0 | warm | 7 | 1.1105 | 3 | 0 | 1.0157 |
| pilot | RTX 3090 | grid128 | 48 | tiled silu | 1 | cold | 5 | 1.1088 | 4 | 0 | 1.0000 |
| pilot | RTX 3090 | grid128 | 48 | tiled silu | 0 | cold | 7 | 1.0179 | 1 | 1 | 0.9813 |
| pilot | RTX 3090 | grid128 | 48 | tiled silu | 1 | warm | 5 | 1.2604 | 5 | 0 | 1.2053 |
| pilot | RTX 3090 | grid128 | 48 | tiled silu | 0 | warm | 7 | 1.1428 | 3 | 0 | 1.0110 |
| pilot | RTX 3090 | grid256 | 48 | tiled silu | 1 | cold | 5 | 1.1036 | 3 | 0 | 1.0000 |
| pilot | RTX 3090 | grid256 | 48 | tiled silu | 0 | cold | 7 | 1.0222 | 1 | 0 | 1.0000 |
| pilot | RTX 3090 | grid256 | 48 | tiled silu | 1 | warm | 5 | 1.2622 | 5 | 0 | 1.1942 |
| pilot | RTX 3090 | grid256 | 48 | tiled silu | 0 | warm | 7 | 1.1410 | 3 | 0 | 1.0092 |
| pilot | RTX 3090 | grid512 | 48 | tiled silu | 1 | cold | 5 | 1.0940 | 4 | 0 | 1.0000 |
| pilot | RTX 3090 | grid512 | 48 | tiled silu | 0 | cold | 7 | 1.0335 | 2 | 0 | 1.0089 |
| pilot | RTX 3090 | grid512 | 48 | tiled silu | 1 | warm | 5 | 1.2215 | 5 | 0 | 1.1935 |
| pilot | RTX 3090 | grid512 | 48 | tiled silu | 0 | warm | 7 | 1.1325 | 3 | 0 | 1.0119 |
| pilot | RTX 4080S | dyn128 | 32 | ordinary sigmoid | 1 | cold | 6 | 0.9570 | 1 | 4 | 0.8948 |
| pilot | RTX 4080S | dyn128 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0142 | 0 | 0 | 1.0029 |
| pilot | RTX 4080S | dyn128 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0288 | 1 | 1 | 0.9969 |
| pilot | RTX 4080S | dyn128 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.0505 | 4 | 1 | 0.9802 |
| pilot | RTX 4080S | fixed128 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0060 | 1 | 3 | 0.9679 |
| pilot | RTX 4080S | fixed128 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0369 | 2 | 1 | 0.9985 |
| pilot | RTX 4080S | fixed128 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0944 | 6 | 0 | 1.0652 |
| pilot | RTX 4080S | fixed128 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.2148 | 5 | 1 | 0.9739 |
| pilot | RTX 4080S | fixed256 | 32 | ordinary sigmoid | 1 | cold | 6 | 0.9810 | 0 | 2 | 0.9303 |
| pilot | RTX 4080S | fixed256 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0445 | 3 | 0 | 1.0031 |
| pilot | RTX 4080S | fixed256 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0925 | 6 | 0 | 1.0667 |
| pilot | RTX 4080S | fixed256 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.2073 | 5 | 1 | 0.9807 |
| pilot | RTX 4080S | fixed512 | 32 | ordinary sigmoid | 1 | cold | 6 | 0.9991 | 1 | 3 | 0.9346 |
| pilot | RTX 4080S | fixed512 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0230 | 1 | 1 | 0.9977 |
| pilot | RTX 4080S | fixed512 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0682 | 6 | 0 | 1.0610 |
| pilot | RTX 4080S | fixed512 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.1549 | 5 | 1 | 0.9932 |
| pilot | RTX 4080S | plain128 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0028 | 1 | 3 | 0.9414 |
| pilot | RTX 4080S | plain128 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0409 | 2 | 1 | 0.9969 |
| pilot | RTX 4080S | plain128 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.1025 | 6 | 0 | 1.0672 |
| pilot | RTX 4080S | plain128 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.2396 | 5 | 1 | 0.9828 |
| pilot | RTX 4080S | plain256 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0130 | 1 | 3 | 0.9287 |
| pilot | RTX 4080S | plain256 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0323 | 2 | 0 | 1.0035 |
| pilot | RTX 4080S | plain256 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0924 | 6 | 0 | 1.0653 |
| pilot | RTX 4080S | plain256 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.2210 | 5 | 1 | 0.9825 |
| pilot | RTX 4080S | plain512 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0030 | 1 | 2 | 0.9459 |
| pilot | RTX 4080S | plain512 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0383 | 3 | 1 | 0.9905 |
| pilot | RTX 4080S | plain512 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0749 | 6 | 0 | 1.0652 |
| pilot | RTX 4080S | plain512 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.1868 | 5 | 1 | 0.9936 |
| pilot | RTX 4080S | dyn128 | 32 | tiled silu | 1 | cold | 6 | 1.0015 | 0 | 2 | 0.9559 |
| pilot | RTX 4080S | dyn128 | 32 | tiled silu | 0 | cold | 6 | 1.0157 | 1 | 1 | 0.9815 |
| pilot | RTX 4080S | dyn128 | 32 | tiled silu | 1 | warm | 6 | 1.0470 | 3 | 1 | 0.9966 |
| pilot | RTX 4080S | dyn128 | 32 | tiled silu | 0 | warm | 6 | 1.0462 | 4 | 1 | 0.9807 |
| pilot | RTX 4080S | fixed128 | 32 | tiled silu | 1 | cold | 6 | 1.0183 | 2 | 2 | 0.9330 |
| pilot | RTX 4080S | fixed128 | 32 | tiled silu | 0 | cold | 6 | 1.0393 | 3 | 2 | 0.9838 |
| pilot | RTX 4080S | fixed128 | 32 | tiled silu | 1 | warm | 6 | 1.1195 | 6 | 0 | 1.0655 |
| pilot | RTX 4080S | fixed128 | 32 | tiled silu | 0 | warm | 6 | 1.1760 | 5 | 1 | 0.9867 |
| pilot | RTX 4080S | fixed256 | 32 | tiled silu | 1 | cold | 6 | 1.0281 | 2 | 2 | 0.9669 |
| pilot | RTX 4080S | fixed256 | 32 | tiled silu | 0 | cold | 6 | 1.0363 | 2 | 2 | 0.9752 |
| pilot | RTX 4080S | fixed256 | 32 | tiled silu | 1 | warm | 6 | 1.1057 | 6 | 0 | 1.0567 |
| pilot | RTX 4080S | fixed256 | 32 | tiled silu | 0 | warm | 6 | 1.1672 | 5 | 1 | 0.9809 |
| pilot | RTX 4080S | fixed512 | 32 | tiled silu | 1 | cold | 6 | 1.0333 | 4 | 2 | 0.9385 |
| pilot | RTX 4080S | fixed512 | 32 | tiled silu | 0 | cold | 6 | 1.0305 | 2 | 1 | 0.9755 |
| pilot | RTX 4080S | fixed512 | 32 | tiled silu | 1 | warm | 6 | 1.0520 | 3 | 0 | 1.0396 |
| pilot | RTX 4080S | fixed512 | 32 | tiled silu | 0 | warm | 6 | 1.1372 | 5 | 1 | 0.9908 |
| pilot | RTX 4080S | uint | 32 | tiled silu | 1 | cold | 6 | 1.1240 | 6 | 0 | 1.0649 |
| pilot | RTX 4080S | uint | 32 | tiled silu | 0 | cold | 6 | 1.0647 | 3 | 0 | 1.0001 |
| pilot | RTX 4080S | uint | 32 | tiled silu | 1 | warm | 6 | 1.2488 | 6 | 0 | 1.1854 |
| pilot | RTX 4080S | uint | 32 | tiled silu | 0 | warm | 6 | 1.2923 | 5 | 1 | 0.9791 |
| pilot | RTX 4080S | grid128 | 32 | tiled silu | 1 | cold | 6 | 1.0885 | 5 | 0 | 1.0062 |
| pilot | RTX 4080S | grid128 | 32 | tiled silu | 0 | cold | 6 | 1.0200 | 2 | 3 | 0.9414 |
| pilot | RTX 4080S | grid128 | 32 | tiled silu | 1 | warm | 6 | 1.2581 | 6 | 0 | 1.1986 |
| pilot | RTX 4080S | grid128 | 32 | tiled silu | 0 | warm | 6 | 1.5034 | 5 | 1 | 0.9888 |
| pilot | RTX 4080S | grid256 | 32 | tiled silu | 1 | cold | 6 | 1.1160 | 5 | 0 | 1.0433 |
| pilot | RTX 4080S | grid256 | 32 | tiled silu | 0 | cold | 6 | 1.0174 | 3 | 3 | 0.9465 |
| pilot | RTX 4080S | grid256 | 32 | tiled silu | 1 | warm | 6 | 1.2533 | 6 | 0 | 1.1937 |
| pilot | RTX 4080S | grid256 | 32 | tiled silu | 0 | warm | 6 | 1.4891 | 5 | 1 | 0.9971 |
| pilot | RTX 4080S | grid512 | 32 | tiled silu | 1 | cold | 6 | 1.1114 | 5 | 0 | 1.0447 |
| pilot | RTX 4080S | grid512 | 32 | tiled silu | 0 | cold | 6 | 1.0290 | 3 | 3 | 0.9526 |
| pilot | RTX 4080S | grid512 | 32 | tiled silu | 1 | warm | 6 | 1.2046 | 6 | 0 | 1.1746 |
| pilot | RTX 4080S | grid512 | 32 | tiled silu | 0 | warm | 6 | 1.4272 | 5 | 1 | 0.9969 |
| pilot | RTX 4080S | dyn128 | 48 | ordinary silu | 1 | cold | 5 | 1.0459 | 2 | 1 | 0.9948 |
| pilot | RTX 4080S | dyn128 | 48 | ordinary silu | 0 | cold | 7 | 1.0073 | 1 | 1 | 0.9677 |
| pilot | RTX 4080S | dyn128 | 48 | ordinary silu | 1 | warm | 5 | 1.0627 | 4 | 0 | 1.0000 |
| pilot | RTX 4080S | dyn128 | 48 | ordinary silu | 0 | warm | 7 | 1.0363 | 3 | 2 | 0.9932 |
| pilot | RTX 4080S | fixed128 | 48 | ordinary silu | 1 | cold | 5 | 1.0511 | 2 | 0 | 1.0000 |
| pilot | RTX 4080S | fixed128 | 48 | ordinary silu | 0 | cold | 7 | 1.0306 | 2 | 1 | 0.9997 |
| pilot | RTX 4080S | fixed128 | 48 | ordinary silu | 1 | warm | 5 | 1.1415 | 5 | 0 | 1.0698 |
| pilot | RTX 4080S | fixed128 | 48 | ordinary silu | 0 | warm | 7 | 1.1529 | 5 | 2 | 0.9902 |
| pilot | RTX 4080S | fixed256 | 48 | ordinary silu | 1 | cold | 5 | 1.0848 | 4 | 0 | 1.0062 |
| pilot | RTX 4080S | fixed256 | 48 | ordinary silu | 0 | cold | 7 | 1.0121 | 1 | 1 | 0.9932 |
| pilot | RTX 4080S | fixed256 | 48 | ordinary silu | 1 | warm | 5 | 1.1321 | 5 | 0 | 1.0798 |
| pilot | RTX 4080S | fixed256 | 48 | ordinary silu | 0 | warm | 7 | 1.1488 | 5 | 2 | 0.9926 |
| pilot | RTX 4080S | fixed512 | 48 | ordinary silu | 1 | cold | 5 | 1.0304 | 1 | 2 | 0.9845 |
| pilot | RTX 4080S | fixed512 | 48 | ordinary silu | 0 | cold | 7 | 1.0141 | 0 | 2 | 0.9765 |
| pilot | RTX 4080S | fixed512 | 48 | ordinary silu | 1 | warm | 5 | 1.0850 | 5 | 0 | 1.0576 |
| pilot | RTX 4080S | fixed512 | 48 | ordinary silu | 0 | warm | 7 | 1.1181 | 5 | 2 | 0.9893 |
| pilot | RTX 4080S | plain128 | 48 | ordinary silu | 1 | cold | 5 | 1.0305 | 2 | 1 | 0.9621 |
| pilot | RTX 4080S | plain128 | 48 | ordinary silu | 0 | cold | 7 | 1.0157 | 1 | 1 | 0.9998 |
| pilot | RTX 4080S | plain128 | 48 | ordinary silu | 1 | warm | 5 | 1.1462 | 5 | 0 | 1.0761 |
| pilot | RTX 4080S | plain128 | 48 | ordinary silu | 0 | warm | 7 | 1.1772 | 5 | 1 | 0.9979 |
| pilot | RTX 4080S | plain256 | 48 | ordinary silu | 1 | cold | 5 | 1.0605 | 4 | 0 | 1.0040 |
| pilot | RTX 4080S | plain256 | 48 | ordinary silu | 0 | cold | 7 | 1.0146 | 1 | 1 | 0.9861 |
| pilot | RTX 4080S | plain256 | 48 | ordinary silu | 1 | warm | 5 | 1.1395 | 5 | 0 | 1.0874 |
| pilot | RTX 4080S | plain256 | 48 | ordinary silu | 0 | warm | 7 | 1.1634 | 5 | 2 | 0.9957 |
| pilot | RTX 4080S | plain512 | 48 | ordinary silu | 1 | cold | 5 | 1.0881 | 4 | 1 | 0.9924 |
| pilot | RTX 4080S | plain512 | 48 | ordinary silu | 0 | cold | 7 | 1.0186 | 1 | 1 | 0.9916 |
| pilot | RTX 4080S | plain512 | 48 | ordinary silu | 1 | warm | 5 | 1.0951 | 5 | 0 | 1.0754 |
| pilot | RTX 4080S | plain512 | 48 | ordinary silu | 0 | warm | 7 | 1.1285 | 5 | 2 | 0.9955 |
| pilot | RTX 4080S | dyn128 | 48 | tiled silu | 1 | cold | 5 | 1.0207 | 2 | 2 | 0.9399 |
| pilot | RTX 4080S | dyn128 | 48 | tiled silu | 0 | cold | 7 | 1.0113 | 0 | 1 | 0.9516 |
| pilot | RTX 4080S | dyn128 | 48 | tiled silu | 1 | warm | 5 | 1.0600 | 4 | 1 | 0.9970 |
| pilot | RTX 4080S | dyn128 | 48 | tiled silu | 0 | warm | 7 | 1.0341 | 3 | 2 | 0.9933 |
| pilot | RTX 4080S | fixed128 | 48 | tiled silu | 1 | cold | 5 | 1.0617 | 3 | 1 | 0.9541 |
| pilot | RTX 4080S | fixed128 | 48 | tiled silu | 0 | cold | 7 | 1.0206 | 0 | 1 | 0.9947 |
| pilot | RTX 4080S | fixed128 | 48 | tiled silu | 1 | warm | 5 | 1.1297 | 5 | 0 | 1.0801 |
| pilot | RTX 4080S | fixed128 | 48 | tiled silu | 0 | warm | 7 | 1.1417 | 5 | 2 | 0.9908 |
| pilot | RTX 4080S | fixed256 | 48 | tiled silu | 1 | cold | 5 | 1.0323 | 2 | 1 | 0.9330 |
| pilot | RTX 4080S | fixed256 | 48 | tiled silu | 0 | cold | 7 | 1.0100 | 0 | 3 | 0.9917 |
| pilot | RTX 4080S | fixed256 | 48 | tiled silu | 1 | warm | 5 | 1.1279 | 5 | 0 | 1.0869 |
| pilot | RTX 4080S | fixed256 | 48 | tiled silu | 0 | warm | 7 | 1.1358 | 5 | 2 | 0.9892 |
| pilot | RTX 4080S | fixed512 | 48 | tiled silu | 1 | cold | 5 | 0.9979 | 2 | 3 | 0.8750 |
| pilot | RTX 4080S | fixed512 | 48 | tiled silu | 0 | cold | 7 | 1.0039 | 0 | 2 | 0.9667 |
| pilot | RTX 4080S | fixed512 | 48 | tiled silu | 1 | warm | 5 | 1.0521 | 3 | 0 | 1.0347 |
| pilot | RTX 4080S | fixed512 | 48 | tiled silu | 0 | warm | 7 | 1.1088 | 5 | 2 | 0.9924 |
| pilot | RTX 4080S | uint | 48 | tiled silu | 1 | cold | 5 | 1.1418 | 5 | 0 | 1.0622 |
| pilot | RTX 4080S | uint | 48 | tiled silu | 0 | cold | 7 | 1.0376 | 3 | 0 | 1.0073 |
| pilot | RTX 4080S | uint | 48 | tiled silu | 1 | warm | 5 | 1.2403 | 5 | 0 | 1.1650 |
| pilot | RTX 4080S | uint | 48 | tiled silu | 0 | warm | 7 | 1.2295 | 5 | 1 | 0.9860 |
| pilot | RTX 4080S | grid128 | 48 | tiled silu | 1 | cold | 5 | 1.1722 | 5 | 0 | 1.0954 |
| pilot | RTX 4080S | grid128 | 48 | tiled silu | 0 | cold | 7 | 0.9330 | 0 | 5 | 0.8422 |
| pilot | RTX 4080S | grid128 | 48 | tiled silu | 1 | warm | 5 | 1.2686 | 5 | 0 | 1.1831 |
| pilot | RTX 4080S | grid128 | 48 | tiled silu | 0 | warm | 7 | 1.3726 | 5 | 1 | 0.9454 |
| pilot | RTX 4080S | grid256 | 48 | tiled silu | 1 | cold | 5 | 1.1338 | 5 | 0 | 1.0775 |
| pilot | RTX 4080S | grid256 | 48 | tiled silu | 0 | cold | 7 | 0.9441 | 1 | 5 | 0.8443 |
| pilot | RTX 4080S | grid256 | 48 | tiled silu | 1 | warm | 5 | 1.2480 | 5 | 0 | 1.2145 |
| pilot | RTX 4080S | grid256 | 48 | tiled silu | 0 | warm | 7 | 1.3694 | 5 | 1 | 0.9426 |
| pilot | RTX 4080S | grid512 | 48 | tiled silu | 1 | cold | 5 | 1.1889 | 5 | 0 | 1.1180 |
| pilot | RTX 4080S | grid512 | 48 | tiled silu | 0 | cold | 7 | 0.9571 | 1 | 4 | 0.8317 |
| pilot | RTX 4080S | grid512 | 48 | tiled silu | 1 | warm | 5 | 1.2103 | 5 | 0 | 1.1800 |
| pilot | RTX 4080S | grid512 | 48 | tiled silu | 0 | warm | 7 | 1.3306 | 5 | 1 | 0.9513 |
| pilot | RTX 5080 | dyn128 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | dyn128 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0099 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | dyn128 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0008 | 0 | 1 | 0.9998 |
| pilot | RTX 5080 | dyn128 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.0440 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0489 | 2 | 1 | 0.9957 |
| pilot | RTX 5080 | fixed128 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0029 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.2322 | 4 | 0 | 1.0428 |
| pilot | RTX 5080 | fixed256 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed256 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0462 | 1 | 1 | 0.9913 |
| pilot | RTX 5080 | fixed256 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0000 | 0 | 1 | 0.9998 |
| pilot | RTX 5080 | fixed256 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.2546 | 4 | 0 | 1.0397 |
| pilot | RTX 5080 | fixed512 | 32 | ordinary sigmoid | 1 | cold | 6 | 0.9668 | 0 | 1 | 0.8165 |
| pilot | RTX 5080 | fixed512 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0426 | 1 | 1 | 0.9957 |
| pilot | RTX 5080 | fixed512 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0079 | 0 | 1 | 0.9998 |
| pilot | RTX 5080 | fixed512 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.2294 | 4 | 0 | 1.0374 |
| pilot | RTX 5080 | plain128 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0181 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | plain128 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0426 | 2 | 1 | 0.9913 |
| pilot | RTX 5080 | plain128 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0037 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | plain128 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.2322 | 4 | 0 | 1.0427 |
| pilot | RTX 5080 | plain256 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | plain256 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0402 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | plain256 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0008 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | plain256 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.2711 | 4 | 0 | 1.0411 |
| pilot | RTX 5080 | plain512 | 32 | ordinary sigmoid | 1 | cold | 6 | 1.0034 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | plain512 | 32 | ordinary sigmoid | 0 | cold | 6 | 1.0489 | 2 | 1 | 0.9957 |
| pilot | RTX 5080 | plain512 | 32 | ordinary sigmoid | 1 | warm | 6 | 1.0000 | 0 | 1 | 0.9998 |
| pilot | RTX 5080 | plain512 | 32 | ordinary sigmoid | 0 | warm | 6 | 1.2326 | 4 | 0 | 1.0446 |
| pilot | RTX 5080 | dyn128 | 32 | tiled silu | 1 | cold | 6 | 1.0179 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | dyn128 | 32 | tiled silu | 0 | cold | 6 | 1.0154 | 1 | 1 | 0.9990 |
| pilot | RTX 5080 | dyn128 | 32 | tiled silu | 1 | warm | 6 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | dyn128 | 32 | tiled silu | 0 | warm | 6 | 1.0312 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 32 | tiled silu | 1 | cold | 6 | 1.0529 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 32 | tiled silu | 0 | cold | 6 | 1.0517 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 32 | tiled silu | 1 | warm | 6 | 1.0018 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 32 | tiled silu | 0 | warm | 6 | 1.1494 | 4 | 0 | 1.0417 |
| pilot | RTX 5080 | fixed256 | 32 | tiled silu | 1 | cold | 6 | 1.0179 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed256 | 32 | tiled silu | 0 | cold | 6 | 1.0491 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed256 | 32 | tiled silu | 1 | warm | 6 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed256 | 32 | tiled silu | 0 | warm | 6 | 1.1456 | 4 | 0 | 1.0308 |
| pilot | RTX 5080 | fixed512 | 32 | tiled silu | 1 | cold | 6 | 1.0176 | 1 | 1 | 0.9980 |
| pilot | RTX 5080 | fixed512 | 32 | tiled silu | 0 | cold | 6 | 1.0513 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed512 | 32 | tiled silu | 1 | warm | 6 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed512 | 32 | tiled silu | 0 | warm | 6 | 1.1390 | 4 | 0 | 1.0000 |
| pilot | RTX 5080 | uint | 32 | tiled silu | 1 | cold | 6 | 1.0529 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | uint | 32 | tiled silu | 0 | cold | 6 | 1.0736 | 4 | 0 | 1.0000 |
| pilot | RTX 5080 | uint | 32 | tiled silu | 1 | warm | 6 | 1.1150 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | uint | 32 | tiled silu | 0 | warm | 6 | 1.2908 | 6 | 0 | 1.0625 |
| pilot | RTX 5080 | grid128 | 32 | tiled silu | 1 | cold | 6 | 1.0529 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | grid128 | 32 | tiled silu | 0 | cold | 6 | 1.0577 | 3 | 1 | 0.9703 |
| pilot | RTX 5080 | grid128 | 32 | tiled silu | 1 | warm | 6 | 1.1158 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | grid128 | 32 | tiled silu | 0 | warm | 6 | 1.4098 | 5 | 0 | 1.0376 |
| pilot | RTX 5080 | grid256 | 32 | tiled silu | 1 | cold | 6 | 1.0529 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | grid256 | 32 | tiled silu | 0 | cold | 6 | 1.0552 | 3 | 1 | 0.9829 |
| pilot | RTX 5080 | grid256 | 32 | tiled silu | 1 | warm | 6 | 1.1158 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | grid256 | 32 | tiled silu | 0 | warm | 6 | 1.4050 | 5 | 0 | 1.0342 |
| pilot | RTX 5080 | grid512 | 32 | tiled silu | 1 | cold | 6 | 1.0361 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | grid512 | 32 | tiled silu | 0 | cold | 6 | 1.0591 | 3 | 1 | 0.9786 |
| pilot | RTX 5080 | grid512 | 32 | tiled silu | 1 | warm | 6 | 1.1149 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | grid512 | 32 | tiled silu | 0 | warm | 6 | 1.3602 | 5 | 0 | 1.0425 |
| pilot | RTX 5080 | dyn128 | 48 | ordinary silu | 1 | cold | 5 | 0.9622 | 0 | 2 | 0.9082 |
| pilot | RTX 5080 | dyn128 | 48 | ordinary silu | 0 | cold | 7 | 0.9989 | 0 | 1 | 0.9330 |
| pilot | RTX 5080 | dyn128 | 48 | ordinary silu | 1 | warm | 5 | 1.1394 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | dyn128 | 48 | ordinary silu | 0 | warm | 7 | 1.0275 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 48 | ordinary silu | 1 | cold | 5 | 0.9809 | 0 | 1 | 0.9082 |
| pilot | RTX 5080 | fixed128 | 48 | ordinary silu | 0 | cold | 7 | 1.0615 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 48 | ordinary silu | 1 | warm | 5 | 1.1416 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 48 | ordinary silu | 0 | warm | 7 | 1.1107 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed256 | 48 | ordinary silu | 1 | cold | 5 | 0.9809 | 0 | 1 | 0.9082 |
| pilot | RTX 5080 | fixed256 | 48 | ordinary silu | 0 | cold | 7 | 1.0591 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed256 | 48 | ordinary silu | 1 | warm | 5 | 1.1428 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed256 | 48 | ordinary silu | 0 | warm | 7 | 1.1132 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed512 | 48 | ordinary silu | 1 | cold | 5 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed512 | 48 | ordinary silu | 0 | cold | 7 | 1.0550 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed512 | 48 | ordinary silu | 1 | warm | 5 | 1.1405 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed512 | 48 | ordinary silu | 0 | warm | 7 | 1.0900 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | plain128 | 48 | ordinary silu | 1 | cold | 5 | 0.9809 | 0 | 1 | 0.9082 |
| pilot | RTX 5080 | plain128 | 48 | ordinary silu | 0 | cold | 7 | 1.0606 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | plain128 | 48 | ordinary silu | 1 | warm | 5 | 1.1475 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | plain128 | 48 | ordinary silu | 0 | warm | 7 | 1.1135 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | plain256 | 48 | ordinary silu | 1 | cold | 5 | 0.9809 | 0 | 1 | 0.9082 |
| pilot | RTX 5080 | plain256 | 48 | ordinary silu | 0 | cold | 7 | 1.0605 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | plain256 | 48 | ordinary silu | 1 | warm | 5 | 1.1416 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | plain256 | 48 | ordinary silu | 0 | warm | 7 | 1.1128 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | plain512 | 48 | ordinary silu | 1 | cold | 5 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | plain512 | 48 | ordinary silu | 0 | cold | 7 | 1.0592 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | plain512 | 48 | ordinary silu | 1 | warm | 5 | 1.1405 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | plain512 | 48 | ordinary silu | 0 | warm | 7 | 1.0889 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | dyn128 | 48 | tiled silu | 1 | cold | 5 | 1.0638 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | dyn128 | 48 | tiled silu | 0 | cold | 7 | 1.0336 | 2 | 1 | 1.0000 |
| pilot | RTX 5080 | dyn128 | 48 | tiled silu | 1 | warm | 5 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | dyn128 | 48 | tiled silu | 0 | warm | 7 | 1.0232 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 48 | tiled silu | 1 | cold | 5 | 1.0638 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 48 | tiled silu | 0 | cold | 7 | 1.0929 | 5 | 0 | 1.0059 |
| pilot | RTX 5080 | fixed128 | 48 | tiled silu | 1 | warm | 5 | 1.1394 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed128 | 48 | tiled silu | 0 | warm | 7 | 1.2115 | 5 | 0 | 1.0108 |
| pilot | RTX 5080 | fixed256 | 48 | tiled silu | 1 | cold | 5 | 1.0456 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed256 | 48 | tiled silu | 0 | cold | 7 | 1.0812 | 4 | 0 | 1.0118 |
| pilot | RTX 5080 | fixed256 | 48 | tiled silu | 1 | warm | 5 | 1.1394 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed256 | 48 | tiled silu | 0 | warm | 7 | 1.2109 | 5 | 0 | 1.0117 |
| pilot | RTX 5080 | fixed512 | 48 | tiled silu | 1 | cold | 5 | 1.0041 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed512 | 48 | tiled silu | 0 | cold | 7 | 1.0994 | 4 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed512 | 48 | tiled silu | 1 | warm | 5 | 1.0000 | 0 | 0 | 1.0000 |
| pilot | RTX 5080 | fixed512 | 48 | tiled silu | 0 | warm | 7 | 1.1767 | 5 | 0 | 1.0058 |
| pilot | RTX 5080 | uint | 48 | tiled silu | 1 | cold | 5 | 1.0435 | 2 | 1 | 0.9082 |
| pilot | RTX 5080 | uint | 48 | tiled silu | 0 | cold | 7 | 1.1216 | 5 | 0 | 1.0088 |
| pilot | RTX 5080 | uint | 48 | tiled silu | 1 | warm | 5 | 1.1452 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | uint | 48 | tiled silu | 0 | warm | 7 | 1.2421 | 5 | 0 | 1.0098 |
| pilot | RTX 5080 | grid128 | 48 | tiled silu | 1 | cold | 5 | 1.0845 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | grid128 | 48 | tiled silu | 0 | cold | 7 | 1.0387 | 3 | 3 | 0.9167 |
| pilot | RTX 5080 | grid128 | 48 | tiled silu | 1 | warm | 5 | 1.1394 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | grid128 | 48 | tiled silu | 0 | warm | 7 | 1.3053 | 5 | 1 | 0.9745 |
| pilot | RTX 5080 | grid256 | 48 | tiled silu | 1 | cold | 5 | 1.0862 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | grid256 | 48 | tiled silu | 0 | cold | 7 | 1.0422 | 3 | 3 | 0.9351 |
| pilot | RTX 5080 | grid256 | 48 | tiled silu | 1 | warm | 5 | 1.1525 | 2 | 0 | 1.0000 |
| pilot | RTX 5080 | grid256 | 48 | tiled silu | 0 | warm | 7 | 1.2990 | 5 | 1 | 0.9764 |
| pilot | RTX 5080 | grid512 | 48 | tiled silu | 1 | cold | 5 | 1.1078 | 3 | 0 | 1.0000 |
| pilot | RTX 5080 | grid512 | 48 | tiled silu | 0 | cold | 7 | 1.0467 | 3 | 3 | 0.9167 |
| pilot | RTX 5080 | grid512 | 48 | tiled silu | 1 | warm | 5 | 1.1405 | 1 | 0 | 1.0000 |
| pilot | RTX 5080 | grid512 | 48 | tiled silu | 0 | warm | 7 | 1.2370 | 4 | 1 | 0.9792 |
| tiled | RTX 3090 | fixed | 32 | tiled sigmoid | 1 | cold | 1 | 1.0031 | 0 | 0 | 1.0031 |
| tiled | RTX 3090 | fixed | 32 | tiled sigmoid | 0 | cold | 2 | 1.0288 | 0 | 0 | 1.0163 |
| tiled | RTX 3090 | fixed | 32 | tiled sigmoid | 1 | warm | 1 | 1.1328 | 1 | 0 | 1.1328 |
| tiled | RTX 3090 | fixed | 32 | tiled sigmoid | 0 | warm | 2 | 1.0451 | 1 | 0 | 1.0074 |
| tiled | RTX 3090 | fixed | 32 | tiled sigmoid | 1 | fresh | 1 | 1.1120 | 1 | 0 | 1.1120 |
| tiled | RTX 3090 | fixed | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0451 | 1 | 0 | 1.0124 |
| tiled | RTX 3090 | br | 32 | tiled sigmoid | 1 | cold | 1 | 1.0982 | 1 | 0 | 1.0982 |
| tiled | RTX 3090 | br | 32 | tiled sigmoid | 0 | cold | 2 | 1.0326 | 0 | 0 | 1.0274 |
| tiled | RTX 3090 | br | 32 | tiled sigmoid | 1 | warm | 1 | 1.1375 | 1 | 0 | 1.1375 |
| tiled | RTX 3090 | br | 32 | tiled sigmoid | 0 | warm | 2 | 1.0486 | 1 | 0 | 1.0368 |
| tiled | RTX 3090 | br | 32 | tiled sigmoid | 1 | fresh | 1 | 1.3017 | 1 | 0 | 1.3017 |
| tiled | RTX 3090 | br | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0445 | 0 | 0 | 1.0423 |
| tiled | RTX 3090 | uint | 32 | tiled sigmoid | 1 | cold | 1 | 1.1631 | 1 | 0 | 1.1631 |
| tiled | RTX 3090 | uint | 32 | tiled sigmoid | 0 | cold | 2 | 1.0358 | 1 | 0 | 1.0164 |
| tiled | RTX 3090 | uint | 32 | tiled sigmoid | 1 | warm | 1 | 1.3062 | 1 | 0 | 1.3062 |
| tiled | RTX 3090 | uint | 32 | tiled sigmoid | 0 | warm | 2 | 1.0583 | 1 | 0 | 1.0137 |
| tiled | RTX 3090 | uint | 32 | tiled sigmoid | 1 | fresh | 1 | 1.1926 | 1 | 0 | 1.1926 |
| tiled | RTX 3090 | uint | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0643 | 1 | 0 | 1.0165 |
| tiled | RTX 3090 | row | 32 | tiled sigmoid | 1 | cold | 1 | 1.1714 | 1 | 0 | 1.1714 |
| tiled | RTX 3090 | row | 32 | tiled sigmoid | 0 | cold | 2 | 1.0464 | 1 | 0 | 1.0247 |
| tiled | RTX 3090 | row | 32 | tiled sigmoid | 1 | warm | 1 | 1.3000 | 1 | 0 | 1.3000 |
| tiled | RTX 3090 | row | 32 | tiled sigmoid | 0 | warm | 2 | 1.0578 | 1 | 0 | 1.0116 |
| tiled | RTX 3090 | row | 32 | tiled sigmoid | 1 | fresh | 1 | 1.1951 | 1 | 0 | 1.1951 |
| tiled | RTX 3090 | row | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0692 | 1 | 0 | 1.0250 |
| tiled | RTX 3090 | grid | 32 | tiled sigmoid | 1 | cold | 1 | 1.1135 | 1 | 0 | 1.1135 |
| tiled | RTX 3090 | grid | 32 | tiled sigmoid | 0 | cold | 2 | 1.0207 | 0 | 0 | 1.0164 |
| tiled | RTX 3090 | grid | 32 | tiled sigmoid | 1 | warm | 1 | 1.2409 | 1 | 0 | 1.2409 |
| tiled | RTX 3090 | grid | 32 | tiled sigmoid | 0 | warm | 2 | 1.0643 | 1 | 0 | 1.0116 |
| tiled | RTX 3090 | grid | 32 | tiled sigmoid | 1 | fresh | 1 | 1.2351 | 1 | 0 | 1.2351 |
| tiled | RTX 3090 | grid | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0600 | 1 | 0 | 1.0250 |
| tiled | RTX 3090 | tile128 | 32 | tiled sigmoid | 1 | cold | 1 | 1.2069 | 1 | 0 | 1.2069 |
| tiled | RTX 3090 | tile128 | 32 | tiled sigmoid | 0 | cold | 2 | 1.0358 | 1 | 0 | 1.0165 |
| tiled | RTX 3090 | tile128 | 32 | tiled sigmoid | 1 | warm | 1 | 1.3002 | 1 | 0 | 1.3002 |
| tiled | RTX 3090 | tile128 | 32 | tiled sigmoid | 0 | warm | 2 | 1.0558 | 1 | 0 | 1.0105 |
| tiled | RTX 3090 | tile128 | 32 | tiled sigmoid | 1 | fresh | 1 | 1.2944 | 1 | 0 | 1.2944 |
| tiled | RTX 3090 | tile128 | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0748 | 1 | 0 | 1.0207 |
| tiled | RTX 3090 | tile256 | 32 | tiled sigmoid | 1 | cold | 1 | 1.1141 | 1 | 0 | 1.1141 |
| tiled | RTX 3090 | tile256 | 32 | tiled sigmoid | 0 | cold | 2 | 1.0400 | 1 | 0 | 1.0247 |
| tiled | RTX 3090 | tile256 | 32 | tiled sigmoid | 1 | warm | 1 | 1.3382 | 1 | 0 | 1.3382 |
| tiled | RTX 3090 | tile256 | 32 | tiled sigmoid | 0 | warm | 2 | 1.0536 | 1 | 0 | 1.0170 |
| tiled | RTX 3090 | tile256 | 32 | tiled sigmoid | 1 | fresh | 1 | 1.2568 | 1 | 0 | 1.2568 |
| tiled | RTX 3090 | tile256 | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0684 | 1 | 0 | 1.0245 |
| tiled | RTX 3090 | tile512 | 32 | tiled sigmoid | 1 | cold | 1 | 1.1714 | 1 | 0 | 1.1714 |
| tiled | RTX 3090 | tile512 | 32 | tiled sigmoid | 0 | cold | 2 | 1.0383 | 1 | 0 | 1.0205 |
| tiled | RTX 3090 | tile512 | 32 | tiled sigmoid | 1 | warm | 1 | 1.2711 | 1 | 0 | 1.2711 |
| tiled | RTX 3090 | tile512 | 32 | tiled sigmoid | 0 | warm | 2 | 1.0518 | 1 | 0 | 1.0202 |
| tiled | RTX 3090 | tile512 | 32 | tiled sigmoid | 1 | fresh | 1 | 1.3017 | 1 | 0 | 1.3017 |
| tiled | RTX 3090 | tile512 | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0672 | 1 | 0 | 1.0250 |
| tiled | RTX 3090 | early | 32 | tiled sigmoid | 1 | cold | 1 | 1.1298 | 1 | 0 | 1.1298 |
| tiled | RTX 3090 | early | 32 | tiled sigmoid | 0 | cold | 2 | 1.0350 | 1 | 0 | 1.0160 |
| tiled | RTX 3090 | early | 32 | tiled sigmoid | 1 | warm | 1 | 1.2939 | 1 | 0 | 1.2939 |
| tiled | RTX 3090 | early | 32 | tiled sigmoid | 0 | warm | 2 | 1.0802 | 1 | 0 | 1.0181 |
| tiled | RTX 3090 | early | 32 | tiled sigmoid | 1 | fresh | 1 | 1.1642 | 1 | 0 | 1.1642 |
| tiled | RTX 3090 | early | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0578 | 1 | 0 | 1.0207 |
| tiled | RTX 3090 | fixed | 32 | tiled silu | 1 | cold | 8 | 1.0214 | 2 | 0 | 1.0000 |
| tiled | RTX 3090 | fixed | 32 | tiled silu | 0 | cold | 7 | 1.0301 | 3 | 1 | 0.9644 |
| tiled | RTX 3090 | fixed | 32 | tiled silu | 1 | warm | 8 | 1.1647 | 7 | 0 | 1.0497 |
| tiled | RTX 3090 | fixed | 32 | tiled silu | 0 | warm | 7 | 1.1082 | 4 | 1 | 0.9980 |
| tiled | RTX 3090 | fixed | 32 | tiled silu | 1 | fresh | 8 | 1.0745 | 5 | 0 | 1.0000 |
| tiled | RTX 3090 | fixed | 32 | tiled silu | 0 | fresh | 7 | 1.0730 | 4 | 0 | 1.0202 |
| tiled | RTX 3090 | br | 32 | tiled silu | 1 | cold | 8 | 1.0599 | 4 | 0 | 1.0000 |
| tiled | RTX 3090 | br | 32 | tiled silu | 0 | cold | 7 | 1.0454 | 4 | 0 | 1.0030 |
| tiled | RTX 3090 | br | 32 | tiled silu | 1 | warm | 8 | 1.1184 | 8 | 0 | 1.0775 |
| tiled | RTX 3090 | br | 32 | tiled silu | 0 | warm | 7 | 1.0831 | 4 | 0 | 1.0367 |
| tiled | RTX 3090 | br | 32 | tiled silu | 1 | fresh | 8 | 1.0779 | 6 | 0 | 1.0000 |
| tiled | RTX 3090 | br | 32 | tiled silu | 0 | fresh | 7 | 1.0655 | 4 | 0 | 1.0370 |
| tiled | RTX 3090 | uint | 32 | tiled silu | 1 | cold | 8 | 1.0918 | 6 | 0 | 1.0000 |
| tiled | RTX 3090 | uint | 32 | tiled silu | 0 | cold | 7 | 1.0392 | 2 | 0 | 1.0171 |
| tiled | RTX 3090 | uint | 32 | tiled silu | 1 | warm | 8 | 1.3198 | 8 | 0 | 1.1955 |
| tiled | RTX 3090 | uint | 32 | tiled silu | 0 | warm | 7 | 1.1747 | 4 | 0 | 1.0084 |
| tiled | RTX 3090 | uint | 32 | tiled silu | 1 | fresh | 8 | 1.0669 | 5 | 1 | 0.9129 |
| tiled | RTX 3090 | uint | 32 | tiled silu | 0 | fresh | 7 | 1.1362 | 4 | 0 | 1.0236 |
| tiled | RTX 3090 | row | 32 | tiled silu | 1 | cold | 8 | 1.0705 | 5 | 0 | 1.0000 |
| tiled | RTX 3090 | row | 32 | tiled silu | 0 | cold | 7 | 1.0467 | 3 | 0 | 1.0205 |
| tiled | RTX 3090 | row | 32 | tiled silu | 1 | warm | 8 | 1.3249 | 8 | 0 | 1.1822 |
| tiled | RTX 3090 | row | 32 | tiled silu | 0 | warm | 7 | 1.1931 | 4 | 0 | 1.0116 |
| tiled | RTX 3090 | row | 32 | tiled silu | 1 | fresh | 8 | 1.0968 | 7 | 0 | 1.0000 |
| tiled | RTX 3090 | row | 32 | tiled silu | 0 | fresh | 7 | 1.1198 | 4 | 0 | 1.0280 |
| tiled | RTX 3090 | grid | 32 | tiled silu | 1 | cold | 8 | 1.0676 | 4 | 1 | 0.9564 |
| tiled | RTX 3090 | grid | 32 | tiled silu | 0 | cold | 7 | 1.0339 | 2 | 0 | 1.0021 |
| tiled | RTX 3090 | grid | 32 | tiled silu | 1 | warm | 8 | 1.3166 | 8 | 0 | 1.1691 |
| tiled | RTX 3090 | grid | 32 | tiled silu | 0 | warm | 7 | 1.2406 | 4 | 0 | 1.0159 |
| tiled | RTX 3090 | grid | 32 | tiled silu | 1 | fresh | 8 | 1.0830 | 6 | 0 | 1.0000 |
| tiled | RTX 3090 | grid | 32 | tiled silu | 0 | fresh | 7 | 1.0989 | 4 | 0 | 1.0236 |
| tiled | RTX 3090 | tile128 | 32 | tiled silu | 1 | cold | 8 | 1.0978 | 6 | 0 | 1.0477 |
| tiled | RTX 3090 | tile128 | 32 | tiled silu | 0 | cold | 7 | 1.0385 | 2 | 0 | 1.0123 |
| tiled | RTX 3090 | tile128 | 32 | tiled silu | 1 | warm | 8 | 1.3434 | 8 | 0 | 1.2146 |
| tiled | RTX 3090 | tile128 | 32 | tiled silu | 0 | warm | 7 | 1.2363 | 4 | 0 | 1.0105 |
| tiled | RTX 3090 | tile128 | 32 | tiled silu | 1 | fresh | 8 | 1.1307 | 7 | 0 | 1.0000 |
| tiled | RTX 3090 | tile128 | 32 | tiled silu | 0 | fresh | 7 | 1.0966 | 4 | 0 | 1.0237 |
| tiled | RTX 3090 | tile256 | 32 | tiled silu | 1 | cold | 8 | 1.0617 | 4 | 0 | 1.0000 |
| tiled | RTX 3090 | tile256 | 32 | tiled silu | 0 | cold | 7 | 1.0516 | 4 | 0 | 1.0193 |
| tiled | RTX 3090 | tile256 | 32 | tiled silu | 1 | warm | 8 | 1.3187 | 8 | 0 | 1.1962 |
| tiled | RTX 3090 | tile256 | 32 | tiled silu | 0 | warm | 7 | 1.2224 | 4 | 0 | 1.0082 |
| tiled | RTX 3090 | tile256 | 32 | tiled silu | 1 | fresh | 8 | 1.0841 | 6 | 1 | 0.9954 |
| tiled | RTX 3090 | tile256 | 32 | tiled silu | 0 | fresh | 7 | 1.1099 | 4 | 0 | 1.0213 |
| tiled | RTX 3090 | tile512 | 32 | tiled silu | 1 | cold | 8 | 1.0806 | 5 | 0 | 1.0477 |
| tiled | RTX 3090 | tile512 | 32 | tiled silu | 0 | cold | 7 | 1.0622 | 4 | 0 | 1.0205 |
| tiled | RTX 3090 | tile512 | 32 | tiled silu | 1 | warm | 8 | 1.2527 | 8 | 0 | 1.1863 |
| tiled | RTX 3090 | tile512 | 32 | tiled silu | 0 | warm | 7 | 1.2163 | 4 | 0 | 1.0202 |
| tiled | RTX 3090 | tile512 | 32 | tiled silu | 1 | fresh | 8 | 1.0591 | 5 | 0 | 1.0000 |
| tiled | RTX 3090 | tile512 | 32 | tiled silu | 0 | fresh | 7 | 1.1030 | 4 | 0 | 1.0209 |
| tiled | RTX 3090 | early | 32 | tiled silu | 1 | cold | 8 | 1.0679 | 3 | 0 | 1.0000 |
| tiled | RTX 3090 | early | 32 | tiled silu | 0 | cold | 7 | 1.0512 | 3 | 0 | 1.0150 |
| tiled | RTX 3090 | early | 32 | tiled silu | 1 | warm | 8 | 1.3419 | 8 | 0 | 1.2071 |
| tiled | RTX 3090 | early | 32 | tiled silu | 0 | warm | 7 | 1.2636 | 4 | 0 | 1.0162 |
| tiled | RTX 3090 | early | 32 | tiled silu | 1 | fresh | 8 | 1.1178 | 7 | 1 | 0.9564 |
| tiled | RTX 3090 | early | 32 | tiled silu | 0 | fresh | 7 | 1.1553 | 5 | 0 | 1.0214 |
| tiled | RTX 3090 | fixed | 48 | tiled silu | 1 | cold | 6 | 1.0571 | 3 | 0 | 1.0000 |
| tiled | RTX 3090 | fixed | 48 | tiled silu | 0 | cold | 9 | 1.0274 | 4 | 1 | 0.9306 |
| tiled | RTX 3090 | fixed | 48 | tiled silu | 1 | warm | 6 | 1.1564 | 5 | 0 | 1.0250 |
| tiled | RTX 3090 | fixed | 48 | tiled silu | 0 | warm | 9 | 1.1175 | 6 | 0 | 1.0069 |
| tiled | RTX 3090 | fixed | 48 | tiled silu | 1 | fresh | 6 | 1.0189 | 1 | 0 | 1.0000 |
| tiled | RTX 3090 | fixed | 48 | tiled silu | 0 | fresh | 9 | 1.0646 | 4 | 0 | 1.0217 |
| tiled | RTX 3090 | br | 48 | tiled silu | 1 | cold | 6 | 1.0778 | 4 | 0 | 1.0477 |
| tiled | RTX 3090 | br | 48 | tiled silu | 0 | cold | 9 | 1.0553 | 5 | 0 | 1.0164 |
| tiled | RTX 3090 | br | 48 | tiled silu | 1 | warm | 6 | 1.1148 | 6 | 0 | 1.0880 |
| tiled | RTX 3090 | br | 48 | tiled silu | 0 | warm | 9 | 1.0909 | 5 | 0 | 1.0367 |
| tiled | RTX 3090 | br | 48 | tiled silu | 1 | fresh | 6 | 1.0718 | 5 | 0 | 1.0039 |
| tiled | RTX 3090 | br | 48 | tiled silu | 0 | fresh | 9 | 1.0625 | 4 | 0 | 1.0000 |
| tiled | RTX 3090 | uint | 48 | tiled silu | 1 | cold | 6 | 1.0953 | 4 | 0 | 1.0401 |
| tiled | RTX 3090 | uint | 48 | tiled silu | 0 | cold | 9 | 1.0625 | 3 | 0 | 1.0213 |
| tiled | RTX 3090 | uint | 48 | tiled silu | 1 | warm | 6 | 1.3131 | 6 | 0 | 1.1634 |
| tiled | RTX 3090 | uint | 48 | tiled silu | 0 | warm | 9 | 1.1816 | 5 | 0 | 1.0152 |
| tiled | RTX 3090 | uint | 48 | tiled silu | 1 | fresh | 6 | 1.1054 | 6 | 0 | 1.0590 |
| tiled | RTX 3090 | uint | 48 | tiled silu | 0 | fresh | 9 | 1.1151 | 5 | 0 | 1.0263 |
| tiled | RTX 3090 | row | 48 | tiled silu | 1 | cold | 6 | 1.1440 | 6 | 0 | 1.0801 |
| tiled | RTX 3090 | row | 48 | tiled silu | 0 | cold | 9 | 1.0520 | 3 | 0 | 1.0167 |
| tiled | RTX 3090 | row | 48 | tiled silu | 1 | warm | 6 | 1.3134 | 6 | 0 | 1.1542 |
| tiled | RTX 3090 | row | 48 | tiled silu | 0 | warm | 9 | 1.2010 | 5 | 0 | 1.0110 |
| tiled | RTX 3090 | row | 48 | tiled silu | 1 | fresh | 6 | 1.1053 | 6 | 0 | 1.0590 |
| tiled | RTX 3090 | row | 48 | tiled silu | 0 | fresh | 9 | 1.1114 | 6 | 0 | 1.0261 |
| tiled | RTX 3090 | grid | 48 | tiled silu | 1 | cold | 6 | 1.1336 | 5 | 0 | 1.0000 |
| tiled | RTX 3090 | grid | 48 | tiled silu | 0 | cold | 9 | 1.0499 | 4 | 1 | 0.9682 |
| tiled | RTX 3090 | grid | 48 | tiled silu | 1 | warm | 6 | 1.3252 | 6 | 0 | 1.1406 |
| tiled | RTX 3090 | grid | 48 | tiled silu | 0 | warm | 9 | 1.2416 | 5 | 0 | 1.0064 |
| tiled | RTX 3090 | grid | 48 | tiled silu | 1 | fresh | 6 | 1.0644 | 4 | 0 | 1.0000 |
| tiled | RTX 3090 | grid | 48 | tiled silu | 0 | fresh | 9 | 1.0832 | 6 | 0 | 1.0140 |
| tiled | RTX 3090 | tile128 | 48 | tiled silu | 1 | cold | 6 | 1.1221 | 6 | 0 | 1.0610 |
| tiled | RTX 3090 | tile128 | 48 | tiled silu | 0 | cold | 9 | 1.0696 | 4 | 0 | 1.0190 |
| tiled | RTX 3090 | tile128 | 48 | tiled silu | 1 | warm | 6 | 1.3364 | 6 | 0 | 1.1875 |
| tiled | RTX 3090 | tile128 | 48 | tiled silu | 0 | warm | 9 | 1.2470 | 5 | 0 | 1.0152 |
| tiled | RTX 3090 | tile128 | 48 | tiled silu | 1 | fresh | 6 | 1.1275 | 6 | 0 | 1.0590 |
| tiled | RTX 3090 | tile128 | 48 | tiled silu | 0 | fresh | 9 | 1.1163 | 6 | 0 | 1.0254 |
| tiled | RTX 3090 | tile256 | 48 | tiled silu | 1 | cold | 6 | 1.1439 | 6 | 0 | 1.1046 |
| tiled | RTX 3090 | tile256 | 48 | tiled silu | 0 | cold | 9 | 1.0657 | 4 | 0 | 1.0217 |
| tiled | RTX 3090 | tile256 | 48 | tiled silu | 1 | warm | 6 | 1.3369 | 6 | 0 | 1.1587 |
| tiled | RTX 3090 | tile256 | 48 | tiled silu | 0 | warm | 9 | 1.2402 | 6 | 0 | 1.0165 |
| tiled | RTX 3090 | tile256 | 48 | tiled silu | 1 | fresh | 6 | 1.0831 | 4 | 0 | 1.0039 |
| tiled | RTX 3090 | tile256 | 48 | tiled silu | 0 | fresh | 9 | 1.1244 | 6 | 0 | 1.0312 |
| tiled | RTX 3090 | tile512 | 48 | tiled silu | 1 | cold | 6 | 1.1312 | 5 | 0 | 1.0345 |
| tiled | RTX 3090 | tile512 | 48 | tiled silu | 0 | cold | 9 | 1.0632 | 5 | 0 | 1.0164 |
| tiled | RTX 3090 | tile512 | 48 | tiled silu | 1 | warm | 6 | 1.2806 | 6 | 0 | 1.1926 |
| tiled | RTX 3090 | tile512 | 48 | tiled silu | 0 | warm | 9 | 1.2284 | 6 | 0 | 1.0202 |
| tiled | RTX 3090 | tile512 | 48 | tiled silu | 1 | fresh | 6 | 1.0781 | 5 | 0 | 1.0039 |
| tiled | RTX 3090 | tile512 | 48 | tiled silu | 0 | fresh | 9 | 1.0881 | 6 | 0 | 1.0313 |
| tiled | RTX 3090 | early | 48 | tiled silu | 1 | cold | 6 | 1.1410 | 5 | 0 | 1.0477 |
| tiled | RTX 3090 | early | 48 | tiled silu | 0 | cold | 9 | 1.0645 | 3 | 0 | 1.0000 |
| tiled | RTX 3090 | early | 48 | tiled silu | 1 | warm | 6 | 1.3373 | 6 | 0 | 1.1823 |
| tiled | RTX 3090 | early | 48 | tiled silu | 0 | warm | 9 | 1.2651 | 6 | 0 | 1.0165 |
| tiled | RTX 3090 | early | 48 | tiled silu | 1 | fresh | 6 | 1.1499 | 6 | 0 | 1.0812 |
| tiled | RTX 3090 | early | 48 | tiled silu | 0 | fresh | 9 | 1.1481 | 6 | 0 | 1.0244 |
| tiled | RTX 3090 | fixed | 64 | tiled silu | 1 | cold | 1 | 1.0062 | 0 | 0 | 1.0062 |
| tiled | RTX 3090 | fixed | 64 | tiled silu | 0 | cold | 2 | 1.0112 | 0 | 0 | 1.0075 |
| tiled | RTX 3090 | fixed | 64 | tiled silu | 1 | warm | 1 | 1.0487 | 0 | 0 | 1.0487 |
| tiled | RTX 3090 | fixed | 64 | tiled silu | 0 | warm | 2 | 1.0057 | 0 | 1 | 0.9953 |
| tiled | RTX 3090 | fixed | 64 | tiled silu | 1 | fresh | 1 | 1.0590 | 1 | 0 | 1.0590 |
| tiled | RTX 3090 | fixed | 64 | tiled silu | 0 | fresh | 2 | 1.0325 | 0 | 0 | 1.0258 |
| tiled | RTX 3090 | br | 64 | tiled silu | 1 | cold | 1 | 1.0590 | 1 | 0 | 1.0590 |
| tiled | RTX 3090 | br | 64 | tiled silu | 0 | cold | 2 | 1.0358 | 0 | 0 | 1.0328 |
| tiled | RTX 3090 | br | 64 | tiled silu | 1 | warm | 1 | 1.1297 | 1 | 0 | 1.1297 |
| tiled | RTX 3090 | br | 64 | tiled silu | 0 | warm | 2 | 1.0424 | 0 | 0 | 1.0365 |
| tiled | RTX 3090 | br | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 3090 | br | 64 | tiled silu | 0 | fresh | 2 | 1.0499 | 1 | 0 | 1.0435 |
| tiled | RTX 3090 | uint | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 3090 | uint | 64 | tiled silu | 0 | cold | 2 | 1.0217 | 0 | 0 | 1.0127 |
| tiled | RTX 3090 | uint | 64 | tiled silu | 1 | warm | 1 | 1.2060 | 1 | 0 | 1.2060 |
| tiled | RTX 3090 | uint | 64 | tiled silu | 0 | warm | 2 | 1.0254 | 0 | 0 | 1.0190 |
| tiled | RTX 3090 | uint | 64 | tiled silu | 1 | fresh | 1 | 1.0035 | 0 | 0 | 1.0035 |
| tiled | RTX 3090 | uint | 64 | tiled silu | 0 | fresh | 2 | 1.0434 | 1 | 0 | 1.0301 |
| tiled | RTX 3090 | row | 64 | tiled silu | 1 | cold | 1 | 1.1180 | 1 | 0 | 1.1180 |
| tiled | RTX 3090 | row | 64 | tiled silu | 0 | cold | 2 | 1.0124 | 0 | 0 | 1.0075 |
| tiled | RTX 3090 | row | 64 | tiled silu | 1 | warm | 1 | 1.2218 | 1 | 0 | 1.2218 |
| tiled | RTX 3090 | row | 64 | tiled silu | 0 | warm | 2 | 1.0235 | 0 | 0 | 1.0196 |
| tiled | RTX 3090 | row | 64 | tiled silu | 1 | fresh | 1 | 1.1455 | 1 | 0 | 1.1455 |
| tiled | RTX 3090 | row | 64 | tiled silu | 0 | fresh | 2 | 1.0402 | 0 | 0 | 1.0323 |
| tiled | RTX 3090 | grid | 64 | tiled silu | 1 | cold | 1 | 1.1180 | 1 | 0 | 1.1180 |
| tiled | RTX 3090 | grid | 64 | tiled silu | 0 | cold | 2 | 0.9980 | 0 | 1 | 0.9958 |
| tiled | RTX 3090 | grid | 64 | tiled silu | 1 | warm | 1 | 1.1667 | 1 | 0 | 1.1667 |
| tiled | RTX 3090 | grid | 64 | tiled silu | 0 | warm | 2 | 1.0117 | 0 | 0 | 1.0038 |
| tiled | RTX 3090 | grid | 64 | tiled silu | 1 | fresh | 1 | 1.1180 | 1 | 0 | 1.1180 |
| tiled | RTX 3090 | grid | 64 | tiled silu | 0 | fresh | 2 | 1.0199 | 0 | 0 | 1.0084 |
| tiled | RTX 3090 | tile128 | 64 | tiled silu | 1 | cold | 1 | 1.1180 | 1 | 0 | 1.1180 |
| tiled | RTX 3090 | tile128 | 64 | tiled silu | 0 | cold | 2 | 1.0182 | 0 | 0 | 1.0153 |
| tiled | RTX 3090 | tile128 | 64 | tiled silu | 1 | warm | 1 | 1.1664 | 1 | 0 | 1.1664 |
| tiled | RTX 3090 | tile128 | 64 | tiled silu | 0 | warm | 2 | 1.0267 | 0 | 0 | 1.0202 |
| tiled | RTX 3090 | tile128 | 64 | tiled silu | 1 | fresh | 1 | 1.0754 | 1 | 0 | 1.0754 |
| tiled | RTX 3090 | tile128 | 64 | tiled silu | 0 | fresh | 2 | 1.0390 | 0 | 0 | 1.0301 |
| tiled | RTX 3090 | tile256 | 64 | tiled silu | 1 | cold | 1 | 1.0590 | 1 | 0 | 1.0590 |
| tiled | RTX 3090 | tile256 | 64 | tiled silu | 0 | cold | 2 | 1.0201 | 0 | 0 | 1.0172 |
| tiled | RTX 3090 | tile256 | 64 | tiled silu | 1 | warm | 1 | 1.2633 | 1 | 0 | 1.2633 |
| tiled | RTX 3090 | tile256 | 64 | tiled silu | 0 | warm | 2 | 1.0293 | 0 | 0 | 1.0213 |
| tiled | RTX 3090 | tile256 | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 3090 | tile256 | 64 | tiled silu | 0 | fresh | 2 | 1.0471 | 1 | 0 | 1.0301 |
| tiled | RTX 3090 | tile512 | 64 | tiled silu | 1 | cold | 1 | 1.0590 | 1 | 0 | 1.0590 |
| tiled | RTX 3090 | tile512 | 64 | tiled silu | 0 | cold | 2 | 1.0308 | 0 | 0 | 1.0150 |
| tiled | RTX 3090 | tile512 | 64 | tiled silu | 1 | warm | 1 | 1.2773 | 1 | 0 | 1.2773 |
| tiled | RTX 3090 | tile512 | 64 | tiled silu | 0 | warm | 2 | 1.0342 | 0 | 0 | 1.0229 |
| tiled | RTX 3090 | tile512 | 64 | tiled silu | 1 | fresh | 1 | 1.1180 | 1 | 0 | 1.1180 |
| tiled | RTX 3090 | tile512 | 64 | tiled silu | 0 | fresh | 2 | 1.0474 | 1 | 0 | 1.0301 |
| tiled | RTX 3090 | early | 64 | tiled silu | 1 | cold | 1 | 1.1180 | 1 | 0 | 1.1180 |
| tiled | RTX 3090 | early | 64 | tiled silu | 0 | cold | 2 | 1.0190 | 0 | 0 | 1.0151 |
| tiled | RTX 3090 | early | 64 | tiled silu | 1 | warm | 1 | 1.1716 | 1 | 0 | 1.1716 |
| tiled | RTX 3090 | early | 64 | tiled silu | 0 | warm | 2 | 1.0291 | 0 | 0 | 1.0157 |
| tiled | RTX 3090 | early | 64 | tiled silu | 1 | fresh | 1 | 1.0590 | 1 | 0 | 1.0590 |
| tiled | RTX 3090 | early | 64 | tiled silu | 0 | fresh | 2 | 1.0390 | 0 | 0 | 1.0302 |
| tiled | RTX 4080S | fixed | 32 | tiled sigmoid | 1 | cold | 1 | 1.0626 | 1 | 0 | 1.0626 |
| tiled | RTX 4080S | fixed | 32 | tiled sigmoid | 0 | cold | 2 | 1.0170 | 1 | 1 | 0.9753 |
| tiled | RTX 4080S | fixed | 32 | tiled sigmoid | 1 | warm | 1 | 1.1568 | 1 | 0 | 1.1568 |
| tiled | RTX 4080S | fixed | 32 | tiled sigmoid | 0 | warm | 2 | 1.2282 | 2 | 0 | 1.2100 |
| tiled | RTX 4080S | fixed | 32 | tiled sigmoid | 1 | fresh | 1 | 0.9894 | 0 | 1 | 0.9894 |
| tiled | RTX 4080S | fixed | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0345 | 0 | 0 | 1.0303 |
| tiled | RTX 4080S | br | 32 | tiled sigmoid | 1 | cold | 1 | 1.0902 | 1 | 0 | 1.0902 |
| tiled | RTX 4080S | br | 32 | tiled sigmoid | 0 | cold | 2 | 1.0260 | 0 | 0 | 1.0074 |
| tiled | RTX 4080S | br | 32 | tiled sigmoid | 1 | warm | 1 | 1.1564 | 1 | 0 | 1.1564 |
| tiled | RTX 4080S | br | 32 | tiled sigmoid | 0 | warm | 2 | 1.1721 | 2 | 0 | 1.1674 |
| tiled | RTX 4080S | br | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0992 | 1 | 0 | 1.0992 |
| tiled | RTX 4080S | br | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0554 | 1 | 0 | 1.0440 |
| tiled | RTX 4080S | uint | 32 | tiled sigmoid | 1 | cold | 1 | 1.1072 | 1 | 0 | 1.1072 |
| tiled | RTX 4080S | uint | 32 | tiled sigmoid | 0 | cold | 2 | 1.0245 | 1 | 1 | 0.9886 |
| tiled | RTX 4080S | uint | 32 | tiled sigmoid | 1 | warm | 1 | 1.3280 | 1 | 0 | 1.3280 |
| tiled | RTX 4080S | uint | 32 | tiled sigmoid | 0 | warm | 2 | 1.3920 | 2 | 0 | 1.3631 |
| tiled | RTX 4080S | uint | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0164 | 0 | 0 | 1.0164 |
| tiled | RTX 4080S | uint | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0547 | 1 | 0 | 1.0244 |
| tiled | RTX 4080S | row | 32 | tiled sigmoid | 1 | cold | 1 | 1.0052 | 0 | 0 | 1.0052 |
| tiled | RTX 4080S | row | 32 | tiled sigmoid | 0 | cold | 2 | 1.0363 | 1 | 1 | 0.9879 |
| tiled | RTX 4080S | row | 32 | tiled sigmoid | 1 | warm | 1 | 1.3269 | 1 | 0 | 1.3269 |
| tiled | RTX 4080S | row | 32 | tiled sigmoid | 0 | warm | 2 | 1.5130 | 2 | 0 | 1.4658 |
| tiled | RTX 4080S | row | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0297 | 0 | 0 | 1.0297 |
| tiled | RTX 4080S | row | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0455 | 1 | 0 | 1.0138 |
| tiled | RTX 4080S | grid | 32 | tiled sigmoid | 1 | cold | 1 | 1.1488 | 1 | 0 | 1.1488 |
| tiled | RTX 4080S | grid | 32 | tiled sigmoid | 0 | cold | 2 | 0.9613 | 0 | 2 | 0.9547 |
| tiled | RTX 4080S | grid | 32 | tiled sigmoid | 1 | warm | 1 | 1.3042 | 1 | 0 | 1.3042 |
| tiled | RTX 4080S | grid | 32 | tiled sigmoid | 0 | warm | 2 | 1.7228 | 2 | 0 | 1.6462 |
| tiled | RTX 4080S | grid | 32 | tiled sigmoid | 1 | fresh | 1 | 0.9792 | 0 | 1 | 0.9792 |
| tiled | RTX 4080S | grid | 32 | tiled sigmoid | 0 | fresh | 2 | 0.9957 | 0 | 1 | 0.9625 |
| tiled | RTX 4080S | tile128 | 32 | tiled sigmoid | 1 | cold | 1 | 1.0626 | 1 | 0 | 1.0626 |
| tiled | RTX 4080S | tile128 | 32 | tiled sigmoid | 0 | cold | 2 | 1.0157 | 1 | 1 | 0.9798 |
| tiled | RTX 4080S | tile128 | 32 | tiled sigmoid | 1 | warm | 1 | 1.3269 | 1 | 0 | 1.3269 |
| tiled | RTX 4080S | tile128 | 32 | tiled sigmoid | 0 | warm | 2 | 1.7658 | 2 | 0 | 1.6851 |
| tiled | RTX 4080S | tile128 | 32 | tiled sigmoid | 1 | fresh | 1 | 0.9890 | 0 | 1 | 0.9890 |
| tiled | RTX 4080S | tile128 | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0411 | 1 | 0 | 1.0199 |
| tiled | RTX 4080S | tile256 | 32 | tiled sigmoid | 1 | cold | 1 | 1.0280 | 0 | 0 | 1.0280 |
| tiled | RTX 4080S | tile256 | 32 | tiled sigmoid | 0 | cold | 2 | 1.0183 | 1 | 1 | 0.9820 |
| tiled | RTX 4080S | tile256 | 32 | tiled sigmoid | 1 | warm | 1 | 1.3388 | 1 | 0 | 1.3388 |
| tiled | RTX 4080S | tile256 | 32 | tiled sigmoid | 0 | warm | 2 | 1.7545 | 2 | 0 | 1.6719 |
| tiled | RTX 4080S | tile256 | 32 | tiled sigmoid | 1 | fresh | 1 | 1.1348 | 1 | 0 | 1.1348 |
| tiled | RTX 4080S | tile256 | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0589 | 1 | 0 | 1.0456 |
| tiled | RTX 4080S | tile512 | 32 | tiled sigmoid | 1 | cold | 1 | 1.0825 | 1 | 0 | 1.0825 |
| tiled | RTX 4080S | tile512 | 32 | tiled sigmoid | 0 | cold | 2 | 1.0444 | 1 | 1 | 0.9950 |
| tiled | RTX 4080S | tile512 | 32 | tiled sigmoid | 1 | warm | 1 | 1.2937 | 1 | 0 | 1.2937 |
| tiled | RTX 4080S | tile512 | 32 | tiled sigmoid | 0 | warm | 2 | 1.6467 | 2 | 0 | 1.5970 |
| tiled | RTX 4080S | tile512 | 32 | tiled sigmoid | 1 | fresh | 1 | 1.1126 | 1 | 0 | 1.1126 |
| tiled | RTX 4080S | tile512 | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0923 | 2 | 0 | 1.0896 |
| tiled | RTX 4080S | early | 32 | tiled sigmoid | 1 | cold | 1 | 1.0052 | 0 | 0 | 1.0052 |
| tiled | RTX 4080S | early | 32 | tiled sigmoid | 0 | cold | 2 | 1.0469 | 1 | 0 | 1.0096 |
| tiled | RTX 4080S | early | 32 | tiled sigmoid | 1 | warm | 1 | 1.3309 | 1 | 0 | 1.3309 |
| tiled | RTX 4080S | early | 32 | tiled sigmoid | 0 | warm | 2 | 1.8146 | 2 | 0 | 1.7258 |
| tiled | RTX 4080S | early | 32 | tiled sigmoid | 1 | fresh | 1 | 0.9374 | 0 | 1 | 0.9374 |
| tiled | RTX 4080S | early | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1049 | 2 | 0 | 1.0750 |
| tiled | RTX 4080S | fixed | 32 | tiled silu | 1 | cold | 8 | 1.0320 | 4 | 2 | 0.9351 |
| tiled | RTX 4080S | fixed | 32 | tiled silu | 0 | cold | 7 | 1.0519 | 3 | 0 | 1.0052 |
| tiled | RTX 4080S | fixed | 32 | tiled silu | 1 | warm | 8 | 1.1730 | 8 | 0 | 1.0699 |
| tiled | RTX 4080S | fixed | 32 | tiled silu | 0 | warm | 7 | 1.2043 | 6 | 1 | 0.9954 |
| tiled | RTX 4080S | fixed | 32 | tiled silu | 1 | fresh | 8 | 1.0182 | 3 | 2 | 0.9363 |
| tiled | RTX 4080S | fixed | 32 | tiled silu | 0 | fresh | 7 | 1.0907 | 4 | 0 | 1.0322 |
| tiled | RTX 4080S | br | 32 | tiled silu | 1 | cold | 8 | 1.0548 | 5 | 2 | 0.9249 |
| tiled | RTX 4080S | br | 32 | tiled silu | 0 | cold | 7 | 1.0425 | 3 | 0 | 1.0057 |
| tiled | RTX 4080S | br | 32 | tiled silu | 1 | warm | 8 | 1.1138 | 8 | 0 | 1.0769 |
| tiled | RTX 4080S | br | 32 | tiled silu | 0 | warm | 7 | 1.1289 | 6 | 0 | 1.0021 |
| tiled | RTX 4080S | br | 32 | tiled silu | 1 | fresh | 8 | 1.0573 | 3 | 0 | 1.0066 |
| tiled | RTX 4080S | br | 32 | tiled silu | 0 | fresh | 7 | 1.0699 | 6 | 0 | 1.0221 |
| tiled | RTX 4080S | uint | 32 | tiled silu | 1 | cold | 8 | 1.1340 | 5 | 1 | 0.9965 |
| tiled | RTX 4080S | uint | 32 | tiled silu | 0 | cold | 7 | 1.0390 | 2 | 1 | 0.9968 |
| tiled | RTX 4080S | uint | 32 | tiled silu | 1 | warm | 8 | 1.3232 | 8 | 0 | 1.2132 |
| tiled | RTX 4080S | uint | 32 | tiled silu | 0 | warm | 7 | 1.3184 | 6 | 1 | 0.9962 |
| tiled | RTX 4080S | uint | 32 | tiled silu | 1 | fresh | 8 | 1.0719 | 6 | 1 | 0.9971 |
| tiled | RTX 4080S | uint | 32 | tiled silu | 0 | fresh | 7 | 1.1000 | 5 | 0 | 1.0129 |
| tiled | RTX 4080S | row | 32 | tiled silu | 1 | cold | 8 | 1.0785 | 5 | 1 | 0.9924 |
| tiled | RTX 4080S | row | 32 | tiled silu | 0 | cold | 7 | 1.0680 | 5 | 0 | 1.0089 |
| tiled | RTX 4080S | row | 32 | tiled silu | 1 | warm | 8 | 1.3297 | 8 | 0 | 1.2244 |
| tiled | RTX 4080S | row | 32 | tiled silu | 0 | warm | 7 | 1.3811 | 6 | 1 | 0.9988 |
| tiled | RTX 4080S | row | 32 | tiled silu | 1 | fresh | 8 | 1.1069 | 6 | 0 | 1.0190 |
| tiled | RTX 4080S | row | 32 | tiled silu | 0 | fresh | 7 | 1.1228 | 6 | 0 | 1.0431 |
| tiled | RTX 4080S | grid | 32 | tiled silu | 1 | cold | 8 | 1.1070 | 6 | 1 | 0.9795 |
| tiled | RTX 4080S | grid | 32 | tiled silu | 0 | cold | 7 | 1.0241 | 2 | 4 | 0.9282 |
| tiled | RTX 4080S | grid | 32 | tiled silu | 1 | warm | 8 | 1.3453 | 8 | 0 | 1.2391 |
| tiled | RTX 4080S | grid | 32 | tiled silu | 0 | warm | 7 | 1.5403 | 6 | 0 | 1.0269 |
| tiled | RTX 4080S | grid | 32 | tiled silu | 1 | fresh | 8 | 1.0635 | 5 | 1 | 0.9924 |
| tiled | RTX 4080S | grid | 32 | tiled silu | 0 | fresh | 7 | 1.0969 | 6 | 1 | 0.9885 |
| tiled | RTX 4080S | tile128 | 32 | tiled silu | 1 | cold | 8 | 1.0604 | 4 | 2 | 0.8944 |
| tiled | RTX 4080S | tile128 | 32 | tiled silu | 0 | cold | 7 | 1.0491 | 3 | 0 | 1.0019 |
| tiled | RTX 4080S | tile128 | 32 | tiled silu | 1 | warm | 8 | 1.3521 | 8 | 0 | 1.2128 |
| tiled | RTX 4080S | tile128 | 32 | tiled silu | 0 | warm | 7 | 1.5506 | 6 | 1 | 0.9954 |
| tiled | RTX 4080S | tile128 | 32 | tiled silu | 1 | fresh | 8 | 1.0984 | 6 | 0 | 1.0076 |
| tiled | RTX 4080S | tile128 | 32 | tiled silu | 0 | fresh | 7 | 1.1022 | 4 | 0 | 1.0129 |
| tiled | RTX 4080S | tile256 | 32 | tiled silu | 1 | cold | 8 | 1.0774 | 3 | 1 | 0.9366 |
| tiled | RTX 4080S | tile256 | 32 | tiled silu | 0 | cold | 7 | 1.0598 | 5 | 0 | 1.0168 |
| tiled | RTX 4080S | tile256 | 32 | tiled silu | 1 | warm | 8 | 1.3474 | 8 | 0 | 1.2373 |
| tiled | RTX 4080S | tile256 | 32 | tiled silu | 0 | warm | 7 | 1.5427 | 6 | 1 | 0.9975 |
| tiled | RTX 4080S | tile256 | 32 | tiled silu | 1 | fresh | 8 | 1.0362 | 2 | 1 | 0.9507 |
| tiled | RTX 4080S | tile256 | 32 | tiled silu | 0 | fresh | 7 | 1.1152 | 6 | 0 | 1.0430 |
| tiled | RTX 4080S | tile512 | 32 | tiled silu | 1 | cold | 8 | 1.0686 | 4 | 0 | 1.0116 |
| tiled | RTX 4080S | tile512 | 32 | tiled silu | 0 | cold | 7 | 1.0592 | 4 | 0 | 1.0151 |
| tiled | RTX 4080S | tile512 | 32 | tiled silu | 1 | warm | 8 | 1.2732 | 8 | 0 | 1.2109 |
| tiled | RTX 4080S | tile512 | 32 | tiled silu | 0 | warm | 7 | 1.4721 | 6 | 1 | 0.9988 |
| tiled | RTX 4080S | tile512 | 32 | tiled silu | 1 | fresh | 8 | 1.0807 | 6 | 0 | 1.0000 |
| tiled | RTX 4080S | tile512 | 32 | tiled silu | 0 | fresh | 7 | 1.0950 | 5 | 0 | 1.0129 |
| tiled | RTX 4080S | early | 32 | tiled silu | 1 | cold | 8 | 1.0955 | 6 | 1 | 0.9969 |
| tiled | RTX 4080S | early | 32 | tiled silu | 0 | cold | 7 | 1.0805 | 3 | 0 | 1.0186 |
| tiled | RTX 4080S | early | 32 | tiled silu | 1 | warm | 8 | 1.3577 | 8 | 0 | 1.2203 |
| tiled | RTX 4080S | early | 32 | tiled silu | 0 | warm | 7 | 1.5767 | 6 | 1 | 0.9975 |
| tiled | RTX 4080S | early | 32 | tiled silu | 1 | fresh | 8 | 1.0671 | 4 | 1 | 0.9330 |
| tiled | RTX 4080S | early | 32 | tiled silu | 0 | fresh | 7 | 1.1586 | 6 | 0 | 1.0451 |
| tiled | RTX 4080S | fixed | 48 | tiled silu | 1 | cold | 6 | 1.0098 | 1 | 3 | 0.9472 |
| tiled | RTX 4080S | fixed | 48 | tiled silu | 0 | cold | 9 | 1.0484 | 4 | 0 | 1.0088 |
| tiled | RTX 4080S | fixed | 48 | tiled silu | 1 | warm | 6 | 1.1938 | 6 | 0 | 1.0860 |
| tiled | RTX 4080S | fixed | 48 | tiled silu | 0 | warm | 9 | 1.1808 | 7 | 0 | 1.0054 |
| tiled | RTX 4080S | fixed | 48 | tiled silu | 1 | fresh | 6 | 1.0058 | 1 | 3 | 0.9264 |
| tiled | RTX 4080S | fixed | 48 | tiled silu | 0 | fresh | 9 | 1.0813 | 6 | 1 | 0.9855 |
| tiled | RTX 4080S | br | 48 | tiled silu | 1 | cold | 6 | 1.0679 | 5 | 1 | 0.9949 |
| tiled | RTX 4080S | br | 48 | tiled silu | 0 | cold | 9 | 1.0219 | 1 | 1 | 0.9889 |
| tiled | RTX 4080S | br | 48 | tiled silu | 1 | warm | 6 | 1.1253 | 6 | 0 | 1.0830 |
| tiled | RTX 4080S | br | 48 | tiled silu | 0 | warm | 9 | 1.1181 | 7 | 1 | 0.9935 |
| tiled | RTX 4080S | br | 48 | tiled silu | 1 | fresh | 6 | 1.0543 | 3 | 2 | 0.9747 |
| tiled | RTX 4080S | br | 48 | tiled silu | 0 | fresh | 9 | 1.0715 | 7 | 0 | 1.0140 |
| tiled | RTX 4080S | uint | 48 | tiled silu | 1 | cold | 6 | 1.0572 | 3 | 0 | 1.0000 |
| tiled | RTX 4080S | uint | 48 | tiled silu | 0 | cold | 9 | 1.0791 | 5 | 0 | 1.0116 |
| tiled | RTX 4080S | uint | 48 | tiled silu | 1 | warm | 6 | 1.3557 | 6 | 0 | 1.2365 |
| tiled | RTX 4080S | uint | 48 | tiled silu | 0 | warm | 9 | 1.2841 | 7 | 0 | 1.0047 |
| tiled | RTX 4080S | uint | 48 | tiled silu | 1 | fresh | 6 | 1.0595 | 4 | 1 | 0.9246 |
| tiled | RTX 4080S | uint | 48 | tiled silu | 0 | fresh | 9 | 1.1358 | 8 | 0 | 1.0202 |
| tiled | RTX 4080S | row | 48 | tiled silu | 1 | cold | 6 | 1.0664 | 4 | 0 | 1.0094 |
| tiled | RTX 4080S | row | 48 | tiled silu | 0 | cold | 9 | 1.0632 | 4 | 0 | 1.0074 |
| tiled | RTX 4080S | row | 48 | tiled silu | 1 | warm | 6 | 1.3652 | 6 | 0 | 1.2500 |
| tiled | RTX 4080S | row | 48 | tiled silu | 0 | warm | 9 | 1.3304 | 7 | 1 | 0.9989 |
| tiled | RTX 4080S | row | 48 | tiled silu | 1 | fresh | 6 | 1.0680 | 4 | 1 | 0.9632 |
| tiled | RTX 4080S | row | 48 | tiled silu | 0 | fresh | 9 | 1.1085 | 7 | 1 | 0.9974 |
| tiled | RTX 4080S | grid | 48 | tiled silu | 1 | cold | 6 | 1.0471 | 1 | 2 | 0.9796 |
| tiled | RTX 4080S | grid | 48 | tiled silu | 0 | cold | 9 | 0.9865 | 4 | 4 | 0.8017 |
| tiled | RTX 4080S | grid | 48 | tiled silu | 1 | warm | 6 | 1.3798 | 6 | 0 | 1.2430 |
| tiled | RTX 4080S | grid | 48 | tiled silu | 0 | warm | 9 | 1.4589 | 7 | 1 | 0.9464 |
| tiled | RTX 4080S | grid | 48 | tiled silu | 1 | fresh | 6 | 1.0301 | 3 | 1 | 0.9476 |
| tiled | RTX 4080S | grid | 48 | tiled silu | 0 | fresh | 9 | 1.0453 | 5 | 4 | 0.9190 |
| tiled | RTX 4080S | tile128 | 48 | tiled silu | 1 | cold | 6 | 1.0593 | 3 | 0 | 1.0000 |
| tiled | RTX 4080S | tile128 | 48 | tiled silu | 0 | cold | 9 | 1.0501 | 4 | 0 | 1.0049 |
| tiled | RTX 4080S | tile128 | 48 | tiled silu | 1 | warm | 6 | 1.3917 | 6 | 0 | 1.2549 |
| tiled | RTX 4080S | tile128 | 48 | tiled silu | 0 | warm | 9 | 1.4768 | 7 | 0 | 1.0028 |
| tiled | RTX 4080S | tile128 | 48 | tiled silu | 1 | fresh | 6 | 1.0818 | 4 | 0 | 1.0210 |
| tiled | RTX 4080S | tile128 | 48 | tiled silu | 0 | fresh | 9 | 1.1033 | 7 | 0 | 1.0000 |
| tiled | RTX 4080S | tile256 | 48 | tiled silu | 1 | cold | 6 | 1.0540 | 2 | 1 | 0.9899 |
| tiled | RTX 4080S | tile256 | 48 | tiled silu | 0 | cold | 9 | 1.0424 | 3 | 1 | 0.9991 |
| tiled | RTX 4080S | tile256 | 48 | tiled silu | 1 | warm | 6 | 1.3785 | 6 | 0 | 1.2694 |
| tiled | RTX 4080S | tile256 | 48 | tiled silu | 0 | warm | 9 | 1.4659 | 7 | 0 | 1.0018 |
| tiled | RTX 4080S | tile256 | 48 | tiled silu | 1 | fresh | 6 | 1.0631 | 4 | 2 | 0.9660 |
| tiled | RTX 4080S | tile256 | 48 | tiled silu | 0 | fresh | 9 | 1.1310 | 8 | 0 | 1.0205 |
| tiled | RTX 4080S | tile512 | 48 | tiled silu | 1 | cold | 6 | 1.0320 | 3 | 1 | 0.9692 |
| tiled | RTX 4080S | tile512 | 48 | tiled silu | 0 | cold | 9 | 1.0562 | 3 | 1 | 0.9962 |
| tiled | RTX 4080S | tile512 | 48 | tiled silu | 1 | warm | 6 | 1.3250 | 6 | 0 | 1.2445 |
| tiled | RTX 4080S | tile512 | 48 | tiled silu | 0 | warm | 9 | 1.4140 | 7 | 0 | 1.0015 |
| tiled | RTX 4080S | tile512 | 48 | tiled silu | 1 | fresh | 6 | 1.0805 | 4 | 0 | 1.0000 |
| tiled | RTX 4080S | tile512 | 48 | tiled silu | 0 | fresh | 9 | 1.1061 | 7 | 0 | 1.0165 |
| tiled | RTX 4080S | early | 48 | tiled silu | 1 | cold | 6 | 1.0714 | 4 | 0 | 1.0000 |
| tiled | RTX 4080S | early | 48 | tiled silu | 0 | cold | 9 | 1.0982 | 5 | 0 | 1.0086 |
| tiled | RTX 4080S | early | 48 | tiled silu | 1 | warm | 6 | 1.3936 | 6 | 0 | 1.2610 |
| tiled | RTX 4080S | early | 48 | tiled silu | 0 | warm | 9 | 1.4991 | 7 | 0 | 1.0003 |
| tiled | RTX 4080S | early | 48 | tiled silu | 1 | fresh | 6 | 1.1109 | 3 | 0 | 1.0170 |
| tiled | RTX 4080S | early | 48 | tiled silu | 0 | fresh | 9 | 1.1824 | 8 | 0 | 1.0121 |
| tiled | RTX 4080S | fixed | 64 | tiled silu | 1 | cold | 1 | 1.0863 | 1 | 0 | 1.0863 |
| tiled | RTX 4080S | fixed | 64 | tiled silu | 0 | cold | 2 | 1.0163 | 0 | 0 | 1.0119 |
| tiled | RTX 4080S | fixed | 64 | tiled silu | 1 | warm | 1 | 1.1203 | 1 | 0 | 1.1203 |
| tiled | RTX 4080S | fixed | 64 | tiled silu | 0 | warm | 2 | 1.1150 | 1 | 1 | 0.9912 |
| tiled | RTX 4080S | fixed | 64 | tiled silu | 1 | fresh | 1 | 1.1162 | 1 | 0 | 1.1162 |
| tiled | RTX 4080S | fixed | 64 | tiled silu | 0 | fresh | 2 | 1.0678 | 1 | 0 | 1.0410 |
| tiled | RTX 4080S | br | 64 | tiled silu | 1 | cold | 1 | 1.1637 | 1 | 0 | 1.1637 |
| tiled | RTX 4080S | br | 64 | tiled silu | 0 | cold | 2 | 1.0193 | 0 | 0 | 1.0114 |
| tiled | RTX 4080S | br | 64 | tiled silu | 1 | warm | 1 | 1.1201 | 1 | 0 | 1.1201 |
| tiled | RTX 4080S | br | 64 | tiled silu | 0 | warm | 2 | 1.0765 | 1 | 0 | 1.0004 |
| tiled | RTX 4080S | br | 64 | tiled silu | 1 | fresh | 1 | 1.0444 | 0 | 0 | 1.0444 |
| tiled | RTX 4080S | br | 64 | tiled silu | 0 | fresh | 2 | 1.0325 | 0 | 0 | 1.0265 |
| tiled | RTX 4080S | uint | 64 | tiled silu | 1 | cold | 1 | 1.1156 | 1 | 0 | 1.1156 |
| tiled | RTX 4080S | uint | 64 | tiled silu | 0 | cold | 2 | 1.0204 | 0 | 0 | 1.0095 |
| tiled | RTX 4080S | uint | 64 | tiled silu | 1 | warm | 1 | 1.2821 | 1 | 0 | 1.2821 |
| tiled | RTX 4080S | uint | 64 | tiled silu | 0 | warm | 2 | 1.1855 | 1 | 1 | 0.9891 |
| tiled | RTX 4080S | uint | 64 | tiled silu | 1 | fresh | 1 | 1.2552 | 1 | 0 | 1.2552 |
| tiled | RTX 4080S | uint | 64 | tiled silu | 0 | fresh | 2 | 1.0797 | 1 | 0 | 1.0371 |
| tiled | RTX 4080S | row | 64 | tiled silu | 1 | cold | 1 | 0.9986 | 0 | 1 | 0.9986 |
| tiled | RTX 4080S | row | 64 | tiled silu | 0 | cold | 2 | 1.0151 | 0 | 0 | 1.0052 |
| tiled | RTX 4080S | row | 64 | tiled silu | 1 | warm | 1 | 1.2833 | 1 | 0 | 1.2833 |
| tiled | RTX 4080S | row | 64 | tiled silu | 0 | warm | 2 | 1.2225 | 1 | 1 | 0.9912 |
| tiled | RTX 4080S | row | 64 | tiled silu | 1 | fresh | 1 | 1.1167 | 1 | 0 | 1.1167 |
| tiled | RTX 4080S | row | 64 | tiled silu | 0 | fresh | 2 | 1.0791 | 1 | 0 | 1.0329 |
| tiled | RTX 4080S | grid | 64 | tiled silu | 1 | cold | 1 | 1.0078 | 0 | 0 | 1.0078 |
| tiled | RTX 4080S | grid | 64 | tiled silu | 0 | cold | 2 | 0.9087 | 0 | 2 | 0.8683 |
| tiled | RTX 4080S | grid | 64 | tiled silu | 1 | warm | 1 | 1.2870 | 1 | 0 | 1.2870 |
| tiled | RTX 4080S | grid | 64 | tiled silu | 0 | warm | 2 | 1.3323 | 1 | 1 | 0.9937 |
| tiled | RTX 4080S | grid | 64 | tiled silu | 1 | fresh | 1 | 1.0774 | 1 | 0 | 1.0774 |
| tiled | RTX 4080S | grid | 64 | tiled silu | 0 | fresh | 2 | 0.9647 | 0 | 2 | 0.9505 |
| tiled | RTX 4080S | tile128 | 64 | tiled silu | 1 | cold | 1 | 1.0703 | 1 | 0 | 1.0703 |
| tiled | RTX 4080S | tile128 | 64 | tiled silu | 0 | cold | 2 | 1.0107 | 0 | 0 | 1.0092 |
| tiled | RTX 4080S | tile128 | 64 | tiled silu | 1 | warm | 1 | 1.2826 | 1 | 0 | 1.2826 |
| tiled | RTX 4080S | tile128 | 64 | tiled silu | 0 | warm | 2 | 1.3435 | 1 | 1 | 0.9908 |
| tiled | RTX 4080S | tile128 | 64 | tiled silu | 1 | fresh | 1 | 1.1667 | 1 | 0 | 1.1667 |
| tiled | RTX 4080S | tile128 | 64 | tiled silu | 0 | fresh | 2 | 1.0676 | 1 | 0 | 1.0286 |
| tiled | RTX 4080S | tile256 | 64 | tiled silu | 1 | cold | 1 | 1.1437 | 1 | 0 | 1.1437 |
| tiled | RTX 4080S | tile256 | 64 | tiled silu | 0 | cold | 2 | 1.0216 | 0 | 0 | 1.0076 |
| tiled | RTX 4080S | tile256 | 64 | tiled silu | 1 | warm | 1 | 1.3164 | 1 | 0 | 1.3164 |
| tiled | RTX 4080S | tile256 | 64 | tiled silu | 0 | warm | 2 | 1.3372 | 1 | 1 | 0.9924 |
| tiled | RTX 4080S | tile256 | 64 | tiled silu | 1 | fresh | 1 | 1.1547 | 1 | 0 | 1.1547 |
| tiled | RTX 4080S | tile256 | 64 | tiled silu | 0 | fresh | 2 | 1.0806 | 1 | 0 | 1.0435 |
| tiled | RTX 4080S | tile512 | 64 | tiled silu | 1 | cold | 1 | 0.9963 | 0 | 1 | 0.9963 |
| tiled | RTX 4080S | tile512 | 64 | tiled silu | 0 | cold | 2 | 1.0211 | 0 | 0 | 1.0179 |
| tiled | RTX 4080S | tile512 | 64 | tiled silu | 1 | warm | 1 | 1.2596 | 1 | 0 | 1.2596 |
| tiled | RTX 4080S | tile512 | 64 | tiled silu | 0 | warm | 2 | 1.2937 | 1 | 1 | 0.9949 |
| tiled | RTX 4080S | tile512 | 64 | tiled silu | 1 | fresh | 1 | 1.1671 | 1 | 0 | 1.1671 |
| tiled | RTX 4080S | tile512 | 64 | tiled silu | 0 | fresh | 2 | 1.0715 | 1 | 0 | 1.0380 |
| tiled | RTX 4080S | early | 64 | tiled silu | 1 | cold | 1 | 1.1434 | 1 | 0 | 1.1434 |
| tiled | RTX 4080S | early | 64 | tiled silu | 0 | cold | 2 | 1.0156 | 0 | 0 | 1.0114 |
| tiled | RTX 4080S | early | 64 | tiled silu | 1 | warm | 1 | 1.2765 | 1 | 0 | 1.2765 |
| tiled | RTX 4080S | early | 64 | tiled silu | 0 | warm | 2 | 1.3474 | 1 | 1 | 0.9879 |
| tiled | RTX 4080S | early | 64 | tiled silu | 1 | fresh | 1 | 1.1493 | 1 | 0 | 1.1493 |
| tiled | RTX 4080S | early | 64 | tiled silu | 0 | fresh | 2 | 1.0740 | 1 | 0 | 1.0286 |
| tiled | RTX 5080 | fixed | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | fixed | 32 | tiled sigmoid | 0 | cold | 2 | 1.0883 | 2 | 0 | 1.0528 |
| tiled | RTX 5080 | fixed | 32 | tiled sigmoid | 1 | warm | 1 | 1.2654 | 1 | 0 | 1.2654 |
| tiled | RTX 5080 | fixed | 32 | tiled sigmoid | 0 | warm | 2 | 1.3307 | 2 | 0 | 1.3194 |
| tiled | RTX 5080 | fixed | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | fixed | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1562 | 2 | 0 | 1.1247 |
| tiled | RTX 5080 | br | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | br | 32 | tiled sigmoid | 0 | cold | 2 | 1.0172 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | br | 32 | tiled sigmoid | 1 | warm | 1 | 1.1910 | 1 | 0 | 1.1910 |
| tiled | RTX 5080 | br | 32 | tiled sigmoid | 0 | warm | 2 | 1.1378 | 2 | 0 | 1.1374 |
| tiled | RTX 5080 | br | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | br | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1064 | 2 | 0 | 1.0712 |
| tiled | RTX 5080 | uint | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | uint | 32 | tiled sigmoid | 0 | cold | 2 | 1.0884 | 2 | 0 | 1.0530 |
| tiled | RTX 5080 | uint | 32 | tiled sigmoid | 1 | warm | 1 | 1.5575 | 1 | 0 | 1.5575 |
| tiled | RTX 5080 | uint | 32 | tiled sigmoid | 0 | warm | 2 | 1.5713 | 2 | 0 | 1.5669 |
| tiled | RTX 5080 | uint | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | uint | 32 | tiled sigmoid | 0 | fresh | 2 | 1.2484 | 2 | 0 | 1.1689 |
| tiled | RTX 5080 | row | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 32 | tiled sigmoid | 0 | cold | 2 | 1.0680 | 1 | 0 | 1.0436 |
| tiled | RTX 5080 | row | 32 | tiled sigmoid | 1 | warm | 1 | 1.5575 | 1 | 0 | 1.5575 |
| tiled | RTX 5080 | row | 32 | tiled sigmoid | 0 | warm | 2 | 1.6731 | 2 | 0 | 1.6689 |
| tiled | RTX 5080 | row | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 32 | tiled sigmoid | 0 | fresh | 2 | 1.2447 | 2 | 0 | 1.1619 |
| tiled | RTX 5080 | grid | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 32 | tiled sigmoid | 0 | cold | 2 | 1.0299 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 32 | tiled sigmoid | 1 | warm | 1 | 1.5475 | 1 | 0 | 1.5475 |
| tiled | RTX 5080 | grid | 32 | tiled sigmoid | 0 | warm | 2 | 1.7061 | 2 | 0 | 1.6969 |
| tiled | RTX 5080 | grid | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 32 | tiled sigmoid | 0 | fresh | 2 | 1.2246 | 2 | 0 | 1.1247 |
| tiled | RTX 5080 | tile128 | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile128 | 32 | tiled sigmoid | 0 | cold | 2 | 1.0931 | 2 | 0 | 1.0621 |
| tiled | RTX 5080 | tile128 | 32 | tiled sigmoid | 1 | warm | 1 | 1.5575 | 1 | 0 | 1.5575 |
| tiled | RTX 5080 | tile128 | 32 | tiled sigmoid | 0 | warm | 2 | 1.7262 | 2 | 0 | 1.7250 |
| tiled | RTX 5080 | tile128 | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile128 | 32 | tiled sigmoid | 0 | fresh | 2 | 1.2161 | 2 | 0 | 1.1520 |
| tiled | RTX 5080 | tile256 | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 32 | tiled sigmoid | 0 | cold | 2 | 1.0796 | 1 | 0 | 1.0351 |
| tiled | RTX 5080 | tile256 | 32 | tiled sigmoid | 1 | warm | 1 | 1.4466 | 1 | 0 | 1.4466 |
| tiled | RTX 5080 | tile256 | 32 | tiled sigmoid | 0 | warm | 2 | 1.8071 | 2 | 0 | 1.7787 |
| tiled | RTX 5080 | tile256 | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 32 | tiled sigmoid | 0 | fresh | 2 | 1.2325 | 2 | 0 | 1.1393 |
| tiled | RTX 5080 | tile512 | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile512 | 32 | tiled sigmoid | 0 | cold | 2 | 1.0616 | 2 | 0 | 1.0611 |
| tiled | RTX 5080 | tile512 | 32 | tiled sigmoid | 1 | warm | 1 | 1.4462 | 1 | 0 | 1.4462 |
| tiled | RTX 5080 | tile512 | 32 | tiled sigmoid | 0 | warm | 2 | 1.6789 | 2 | 0 | 1.6774 |
| tiled | RTX 5080 | tile512 | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile512 | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1783 | 2 | 0 | 1.1247 |
| tiled | RTX 5080 | early | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | early | 32 | tiled sigmoid | 0 | cold | 2 | 1.0984 | 2 | 0 | 1.0714 |
| tiled | RTX 5080 | early | 32 | tiled sigmoid | 1 | warm | 1 | 1.5575 | 1 | 0 | 1.5575 |
| tiled | RTX 5080 | early | 32 | tiled sigmoid | 0 | warm | 2 | 1.8038 | 2 | 0 | 1.7521 |
| tiled | RTX 5080 | early | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | early | 32 | tiled sigmoid | 0 | fresh | 2 | 1.2806 | 2 | 0 | 1.2300 |
| tiled | RTX 5080 | fixed | 32 | tiled silu | 1 | cold | 8 | 1.0002 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | fixed | 32 | tiled silu | 0 | cold | 7 | 1.0846 | 5 | 0 | 1.0044 |
| tiled | RTX 5080 | fixed | 32 | tiled silu | 1 | warm | 8 | 1.2584 | 8 | 0 | 1.1200 |
| tiled | RTX 5080 | fixed | 32 | tiled silu | 0 | warm | 7 | 1.2973 | 7 | 0 | 1.0885 |
| tiled | RTX 5080 | fixed | 32 | tiled silu | 1 | fresh | 8 | 1.0147 | 2 | 1 | 0.9082 |
| tiled | RTX 5080 | fixed | 32 | tiled silu | 0 | fresh | 7 | 1.1697 | 6 | 0 | 1.0000 |
| tiled | RTX 5080 | br | 32 | tiled silu | 1 | cold | 8 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | br | 32 | tiled silu | 0 | cold | 7 | 1.0639 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | br | 32 | tiled silu | 1 | warm | 8 | 1.1628 | 8 | 0 | 1.0769 |
| tiled | RTX 5080 | br | 32 | tiled silu | 0 | warm | 7 | 1.1267 | 7 | 0 | 1.0785 |
| tiled | RTX 5080 | br | 32 | tiled silu | 1 | fresh | 8 | 1.0303 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | br | 32 | tiled silu | 0 | fresh | 7 | 1.0539 | 5 | 0 | 1.0000 |
| tiled | RTX 5080 | uint | 32 | tiled silu | 1 | cold | 8 | 1.0257 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | uint | 32 | tiled silu | 0 | cold | 7 | 1.1202 | 5 | 0 | 1.0087 |
| tiled | RTX 5080 | uint | 32 | tiled silu | 1 | warm | 8 | 1.4681 | 8 | 0 | 1.2174 |
| tiled | RTX 5080 | uint | 32 | tiled silu | 0 | warm | 7 | 1.4436 | 7 | 0 | 1.1132 |
| tiled | RTX 5080 | uint | 32 | tiled silu | 1 | fresh | 8 | 1.1095 | 4 | 0 | 1.0000 |
| tiled | RTX 5080 | uint | 32 | tiled silu | 0 | fresh | 7 | 1.1837 | 6 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 32 | tiled silu | 1 | cold | 8 | 1.0270 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 32 | tiled silu | 0 | cold | 7 | 1.1181 | 5 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 32 | tiled silu | 1 | warm | 8 | 1.5213 | 8 | 0 | 1.2727 |
| tiled | RTX 5080 | row | 32 | tiled silu | 0 | warm | 7 | 1.5230 | 7 | 0 | 1.1043 |
| tiled | RTX 5080 | row | 32 | tiled silu | 1 | fresh | 8 | 1.0932 | 4 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 32 | tiled silu | 0 | fresh | 7 | 1.1892 | 6 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 32 | tiled silu | 1 | cold | 8 | 1.0257 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 32 | tiled silu | 0 | cold | 7 | 1.1045 | 5 | 1 | 0.9705 |
| tiled | RTX 5080 | grid | 32 | tiled silu | 1 | warm | 8 | 1.5007 | 8 | 0 | 1.2174 |
| tiled | RTX 5080 | grid | 32 | tiled silu | 0 | warm | 7 | 1.5890 | 6 | 0 | 1.0357 |
| tiled | RTX 5080 | grid | 32 | tiled silu | 1 | fresh | 8 | 1.0394 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 32 | tiled silu | 0 | fresh | 7 | 1.1710 | 6 | 0 | 1.0000 |
| tiled | RTX 5080 | tile128 | 32 | tiled silu | 1 | cold | 8 | 1.0394 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | tile128 | 32 | tiled silu | 0 | cold | 7 | 1.1122 | 6 | 0 | 1.0087 |
| tiled | RTX 5080 | tile128 | 32 | tiled silu | 1 | warm | 8 | 1.5397 | 8 | 0 | 1.2879 |
| tiled | RTX 5080 | tile128 | 32 | tiled silu | 0 | warm | 7 | 1.6088 | 7 | 0 | 1.0870 |
| tiled | RTX 5080 | tile128 | 32 | tiled silu | 1 | fresh | 8 | 1.0934 | 3 | 0 | 1.0000 |
| tiled | RTX 5080 | tile128 | 32 | tiled silu | 0 | fresh | 7 | 1.1832 | 6 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 32 | tiled silu | 1 | cold | 8 | 1.0394 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 32 | tiled silu | 0 | cold | 7 | 1.1096 | 6 | 0 | 1.0132 |
| tiled | RTX 5080 | tile256 | 32 | tiled silu | 1 | warm | 8 | 1.4843 | 8 | 0 | 1.2727 |
| tiled | RTX 5080 | tile256 | 32 | tiled silu | 0 | warm | 7 | 1.6194 | 7 | 0 | 1.1277 |
| tiled | RTX 5080 | tile256 | 32 | tiled silu | 1 | fresh | 8 | 1.0547 | 4 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 32 | tiled silu | 0 | fresh | 7 | 1.1645 | 6 | 0 | 1.0000 |
| tiled | RTX 5080 | tile512 | 32 | tiled silu | 1 | cold | 8 | 1.0257 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | tile512 | 32 | tiled silu | 0 | cold | 7 | 1.1042 | 5 | 0 | 1.0177 |
| tiled | RTX 5080 | tile512 | 32 | tiled silu | 1 | warm | 8 | 1.4498 | 8 | 0 | 1.2877 |
| tiled | RTX 5080 | tile512 | 32 | tiled silu | 0 | warm | 7 | 1.5129 | 7 | 0 | 1.0801 |
| tiled | RTX 5080 | tile512 | 32 | tiled silu | 1 | fresh | 8 | 1.0675 | 3 | 0 | 1.0000 |
| tiled | RTX 5080 | tile512 | 32 | tiled silu | 0 | fresh | 7 | 1.1629 | 6 | 0 | 1.0000 |
| tiled | RTX 5080 | early | 32 | tiled silu | 1 | cold | 8 | 1.0134 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | early | 32 | tiled silu | 0 | cold | 7 | 1.1530 | 6 | 0 | 1.0132 |
| tiled | RTX 5080 | early | 32 | tiled silu | 1 | warm | 8 | 1.5369 | 8 | 0 | 1.2879 |
| tiled | RTX 5080 | early | 32 | tiled silu | 0 | warm | 7 | 1.6701 | 7 | 0 | 1.1114 |
| tiled | RTX 5080 | early | 32 | tiled silu | 1 | fresh | 8 | 1.0839 | 3 | 0 | 1.0000 |
| tiled | RTX 5080 | early | 32 | tiled silu | 0 | fresh | 7 | 1.3162 | 7 | 0 | 1.1278 |
| tiled | RTX 5080 | fixed | 48 | tiled silu | 1 | cold | 6 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | fixed | 48 | tiled silu | 0 | cold | 9 | 1.0961 | 7 | 0 | 1.0088 |
| tiled | RTX 5080 | fixed | 48 | tiled silu | 1 | warm | 6 | 1.2405 | 5 | 1 | 0.9192 |
| tiled | RTX 5080 | fixed | 48 | tiled silu | 0 | warm | 9 | 1.2754 | 8 | 0 | 1.0146 |
| tiled | RTX 5080 | fixed | 48 | tiled silu | 1 | fresh | 6 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | fixed | 48 | tiled silu | 0 | fresh | 9 | 1.1369 | 7 | 0 | 1.0000 |
| tiled | RTX 5080 | br | 48 | tiled silu | 1 | cold | 6 | 1.0179 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | br | 48 | tiled silu | 0 | cold | 9 | 1.0542 | 4 | 1 | 0.9971 |
| tiled | RTX 5080 | br | 48 | tiled silu | 1 | warm | 6 | 1.1772 | 6 | 0 | 1.0554 |
| tiled | RTX 5080 | br | 48 | tiled silu | 0 | warm | 9 | 1.1191 | 8 | 0 | 1.0029 |
| tiled | RTX 5080 | br | 48 | tiled silu | 1 | fresh | 6 | 0.9844 | 0 | 1 | 0.9098 |
| tiled | RTX 5080 | br | 48 | tiled silu | 0 | fresh | 9 | 1.0441 | 4 | 0 | 1.0000 |
| tiled | RTX 5080 | uint | 48 | tiled silu | 1 | cold | 6 | 1.0909 | 3 | 0 | 1.0000 |
| tiled | RTX 5080 | uint | 48 | tiled silu | 0 | cold | 9 | 1.0976 | 7 | 0 | 1.0030 |
| tiled | RTX 5080 | uint | 48 | tiled silu | 1 | warm | 6 | 1.4851 | 6 | 0 | 1.0554 |
| tiled | RTX 5080 | uint | 48 | tiled silu | 0 | warm | 9 | 1.4064 | 8 | 0 | 1.0161 |
| tiled | RTX 5080 | uint | 48 | tiled silu | 1 | fresh | 6 | 1.0361 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | uint | 48 | tiled silu | 0 | fresh | 9 | 1.1875 | 8 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 48 | tiled silu | 1 | cold | 6 | 1.0361 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 48 | tiled silu | 0 | cold | 9 | 1.0943 | 7 | 0 | 1.0088 |
| tiled | RTX 5080 | row | 48 | tiled silu | 1 | warm | 6 | 1.5379 | 6 | 0 | 1.0960 |
| tiled | RTX 5080 | row | 48 | tiled silu | 0 | warm | 9 | 1.4633 | 8 | 0 | 1.0146 |
| tiled | RTX 5080 | row | 48 | tiled silu | 1 | fresh | 6 | 1.0423 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 48 | tiled silu | 0 | fresh | 9 | 1.1882 | 8 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 48 | tiled silu | 1 | cold | 6 | 1.0529 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 48 | tiled silu | 0 | cold | 9 | 1.0478 | 5 | 3 | 0.9248 |
| tiled | RTX 5080 | grid | 48 | tiled silu | 1 | warm | 6 | 1.5167 | 6 | 0 | 1.1398 |
| tiled | RTX 5080 | grid | 48 | tiled silu | 0 | warm | 9 | 1.5180 | 8 | 1 | 0.9823 |
| tiled | RTX 5080 | grid | 48 | tiled silu | 1 | fresh | 6 | 1.0179 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 48 | tiled silu | 0 | fresh | 9 | 1.1218 | 5 | 1 | 0.9424 |
| tiled | RTX 5080 | tile128 | 48 | tiled silu | 1 | cold | 6 | 1.0529 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | tile128 | 48 | tiled silu | 0 | cold | 9 | 1.0972 | 7 | 0 | 1.0060 |
| tiled | RTX 5080 | tile128 | 48 | tiled silu | 1 | warm | 6 | 1.5388 | 6 | 0 | 1.1617 |
| tiled | RTX 5080 | tile128 | 48 | tiled silu | 0 | warm | 9 | 1.5336 | 8 | 0 | 1.0139 |
| tiled | RTX 5080 | tile128 | 48 | tiled silu | 1 | fresh | 6 | 1.0532 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | tile128 | 48 | tiled silu | 0 | fresh | 9 | 1.1575 | 7 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 48 | tiled silu | 1 | cold | 6 | 1.0717 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 48 | tiled silu | 0 | cold | 9 | 1.0964 | 7 | 0 | 1.0088 |
| tiled | RTX 5080 | tile256 | 48 | tiled silu | 1 | warm | 6 | 1.5024 | 6 | 0 | 1.1873 |
| tiled | RTX 5080 | tile256 | 48 | tiled silu | 0 | warm | 9 | 1.5375 | 8 | 0 | 1.0109 |
| tiled | RTX 5080 | tile256 | 48 | tiled silu | 1 | fresh | 6 | 1.0179 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 48 | tiled silu | 0 | fresh | 9 | 1.1709 | 7 | 0 | 1.0000 |
| tiled | RTX 5080 | tile512 | 48 | tiled silu | 1 | cold | 6 | 1.1082 | 3 | 0 | 1.0000 |
| tiled | RTX 5080 | tile512 | 48 | tiled silu | 0 | cold | 9 | 1.0881 | 7 | 0 | 1.0029 |
| tiled | RTX 5080 | tile512 | 48 | tiled silu | 1 | warm | 6 | 1.4372 | 6 | 0 | 1.1978 |
| tiled | RTX 5080 | tile512 | 48 | tiled silu | 0 | warm | 9 | 1.4568 | 8 | 0 | 1.0087 |
| tiled | RTX 5080 | tile512 | 48 | tiled silu | 1 | fresh | 6 | 1.0364 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | tile512 | 48 | tiled silu | 0 | fresh | 9 | 1.1517 | 6 | 0 | 1.0000 |
| tiled | RTX 5080 | early | 48 | tiled silu | 1 | cold | 6 | 1.0529 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | early | 48 | tiled silu | 0 | cold | 9 | 1.1689 | 7 | 0 | 1.0088 |
| tiled | RTX 5080 | early | 48 | tiled silu | 1 | warm | 6 | 1.5006 | 6 | 0 | 1.1856 |
| tiled | RTX 5080 | early | 48 | tiled silu | 0 | warm | 9 | 1.6060 | 8 | 0 | 1.0206 |
| tiled | RTX 5080 | early | 48 | tiled silu | 1 | fresh | 6 | 1.0364 | 2 | 0 | 1.0000 |
| tiled | RTX 5080 | early | 48 | tiled silu | 0 | fresh | 9 | 1.3076 | 9 | 0 | 1.0541 |
| tiled | RTX 5080 | fixed | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | fixed | 64 | tiled silu | 0 | cold | 2 | 1.0544 | 1 | 0 | 1.0044 |
| tiled | RTX 5080 | fixed | 64 | tiled silu | 1 | warm | 1 | 1.1667 | 1 | 0 | 1.1667 |
| tiled | RTX 5080 | fixed | 64 | tiled silu | 0 | warm | 2 | 1.1884 | 2 | 0 | 1.0990 |
| tiled | RTX 5080 | fixed | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | fixed | 64 | tiled silu | 0 | fresh | 2 | 1.1508 | 2 | 0 | 1.1163 |
| tiled | RTX 5080 | br | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | br | 64 | tiled silu | 0 | cold | 2 | 1.0291 | 0 | 0 | 1.0088 |
| tiled | RTX 5080 | br | 64 | tiled silu | 1 | warm | 1 | 1.2353 | 1 | 0 | 1.2353 |
| tiled | RTX 5080 | br | 64 | tiled silu | 0 | warm | 2 | 1.1009 | 2 | 0 | 1.0733 |
| tiled | RTX 5080 | br | 64 | tiled silu | 1 | fresh | 1 | 1.0365 | 0 | 0 | 1.0365 |
| tiled | RTX 5080 | br | 64 | tiled silu | 0 | fresh | 2 | 1.0646 | 1 | 0 | 1.0435 |
| tiled | RTX 5080 | uint | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | uint | 64 | tiled silu | 0 | cold | 2 | 1.0583 | 1 | 1 | 0.9957 |
| tiled | RTX 5080 | uint | 64 | tiled silu | 1 | warm | 1 | 1.4746 | 1 | 0 | 1.4746 |
| tiled | RTX 5080 | uint | 64 | tiled silu | 0 | warm | 2 | 1.2808 | 2 | 0 | 1.1046 |
| tiled | RTX 5080 | uint | 64 | tiled silu | 1 | fresh | 1 | 1.0020 | 0 | 0 | 1.0020 |
| tiled | RTX 5080 | uint | 64 | tiled silu | 0 | fresh | 2 | 1.1928 | 2 | 0 | 1.1163 |
| tiled | RTX 5080 | row | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 64 | tiled silu | 0 | cold | 2 | 1.0583 | 1 | 1 | 0.9957 |
| tiled | RTX 5080 | row | 64 | tiled silu | 1 | warm | 1 | 1.5000 | 1 | 0 | 1.5000 |
| tiled | RTX 5080 | row | 64 | tiled silu | 0 | warm | 2 | 1.3250 | 2 | 0 | 1.1120 |
| tiled | RTX 5080 | row | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | row | 64 | tiled silu | 0 | fresh | 2 | 1.1928 | 2 | 0 | 1.1163 |
| tiled | RTX 5080 | grid | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 64 | tiled silu | 0 | cold | 2 | 0.9926 | 0 | 1 | 0.9386 |
| tiled | RTX 5080 | grid | 64 | tiled silu | 1 | warm | 1 | 1.4000 | 1 | 0 | 1.4000 |
| tiled | RTX 5080 | grid | 64 | tiled silu | 0 | warm | 2 | 1.3371 | 1 | 0 | 1.0220 |
| tiled | RTX 5080 | grid | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | grid | 64 | tiled silu | 0 | fresh | 2 | 1.1289 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | tile128 | 64 | tiled silu | 1 | cold | 1 | 1.0020 | 0 | 0 | 1.0020 |
| tiled | RTX 5080 | tile128 | 64 | tiled silu | 0 | cold | 2 | 1.0675 | 1 | 0 | 1.0132 |
| tiled | RTX 5080 | tile128 | 64 | tiled silu | 1 | warm | 1 | 1.4000 | 1 | 0 | 1.4000 |
| tiled | RTX 5080 | tile128 | 64 | tiled silu | 0 | warm | 2 | 1.4017 | 2 | 0 | 1.1046 |
| tiled | RTX 5080 | tile128 | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile128 | 64 | tiled silu | 0 | fresh | 2 | 1.1928 | 2 | 0 | 1.1163 |
| tiled | RTX 5080 | tile256 | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 64 | tiled silu | 0 | cold | 2 | 1.0605 | 1 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 64 | tiled silu | 1 | warm | 1 | 1.4746 | 1 | 0 | 1.4746 |
| tiled | RTX 5080 | tile256 | 64 | tiled silu | 0 | warm | 2 | 1.4150 | 2 | 0 | 1.1108 |
| tiled | RTX 5080 | tile256 | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile256 | 64 | tiled silu | 0 | fresh | 2 | 1.1859 | 2 | 0 | 1.1035 |
| tiled | RTX 5080 | tile512 | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile512 | 64 | tiled silu | 0 | cold | 2 | 1.0652 | 1 | 0 | 1.0088 |
| tiled | RTX 5080 | tile512 | 64 | tiled silu | 1 | warm | 1 | 1.3778 | 1 | 0 | 1.3778 |
| tiled | RTX 5080 | tile512 | 64 | tiled silu | 0 | warm | 2 | 1.3529 | 2 | 0 | 1.1047 |
| tiled | RTX 5080 | tile512 | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | tile512 | 64 | tiled silu | 0 | fresh | 2 | 1.1422 | 2 | 0 | 1.1035 |
| tiled | RTX 5080 | early | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | early | 64 | tiled silu | 0 | cold | 2 | 1.0675 | 1 | 0 | 1.0132 |
| tiled | RTX 5080 | early | 64 | tiled silu | 1 | warm | 1 | 1.4000 | 1 | 0 | 1.4000 |
| tiled | RTX 5080 | early | 64 | tiled silu | 0 | warm | 2 | 1.4279 | 2 | 0 | 1.1136 |
| tiled | RTX 5080 | early | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| tiled | RTX 5080 | early | 64 | tiled silu | 0 | fresh | 2 | 1.2411 | 2 | 0 | 1.1099 |
| final | RTX 3090 | fixed | 16 | tiled silu | 1 | cold | 1 | 1.1714 | 1 | 0 | 1.1714 |
| final | RTX 3090 | fixed | 16 | tiled silu | 0 | cold | 2 | 1.0598 | 1 | 0 | 1.0472 |
| final | RTX 3090 | fixed | 16 | tiled silu | 1 | warm | 1 | 1.2411 | 1 | 0 | 1.2411 |
| final | RTX 3090 | fixed | 16 | tiled silu | 0 | warm | 2 | 1.1368 | 2 | 0 | 1.0539 |
| final | RTX 3090 | fixed | 16 | tiled silu | 1 | fresh | 1 | 1.1809 | 1 | 0 | 1.1809 |
| final | RTX 3090 | fixed | 16 | tiled silu | 0 | fresh | 2 | 1.1356 | 2 | 0 | 1.0930 |
| final | RTX 3090 | uint | 16 | tiled silu | 1 | cold | 1 | 1.2374 | 1 | 0 | 1.2374 |
| final | RTX 3090 | uint | 16 | tiled silu | 0 | cold | 2 | 1.0823 | 2 | 0 | 1.0677 |
| final | RTX 3090 | uint | 16 | tiled silu | 1 | warm | 1 | 1.4505 | 1 | 0 | 1.4505 |
| final | RTX 3090 | uint | 16 | tiled silu | 0 | warm | 2 | 1.2128 | 2 | 0 | 1.0736 |
| final | RTX 3090 | uint | 16 | tiled silu | 1 | fresh | 1 | 1.2500 | 1 | 0 | 1.2500 |
| final | RTX 3090 | uint | 16 | tiled silu | 0 | fresh | 2 | 1.1846 | 2 | 0 | 1.0764 |
| final | RTX 3090 | row | 16 | tiled silu | 1 | cold | 1 | 1.2374 | 1 | 0 | 1.2374 |
| final | RTX 3090 | row | 16 | tiled silu | 0 | cold | 2 | 1.0942 | 2 | 0 | 1.0930 |
| final | RTX 3090 | row | 16 | tiled silu | 1 | warm | 1 | 1.4583 | 1 | 0 | 1.4583 |
| final | RTX 3090 | row | 16 | tiled silu | 0 | warm | 2 | 1.2388 | 2 | 0 | 1.0790 |
| final | RTX 3090 | row | 16 | tiled silu | 1 | fresh | 1 | 1.3486 | 1 | 0 | 1.3486 |
| final | RTX 3090 | row | 16 | tiled silu | 0 | fresh | 2 | 1.1862 | 2 | 0 | 1.0938 |
| final | RTX 3090 | grid | 16 | tiled silu | 1 | cold | 1 | 1.2247 | 1 | 0 | 1.2247 |
| final | RTX 3090 | grid | 16 | tiled silu | 0 | cold | 2 | 1.0710 | 1 | 0 | 1.0479 |
| final | RTX 3090 | grid | 16 | tiled silu | 1 | warm | 1 | 1.4768 | 1 | 0 | 1.4768 |
| final | RTX 3090 | grid | 16 | tiled silu | 0 | warm | 2 | 1.2747 | 2 | 0 | 1.0833 |
| final | RTX 3090 | grid | 16 | tiled silu | 1 | fresh | 1 | 1.1381 | 1 | 0 | 1.1381 |
| final | RTX 3090 | grid | 16 | tiled silu | 0 | fresh | 2 | 1.1690 | 2 | 0 | 1.0938 |
| final | RTX 3090 | early | 16 | tiled silu | 1 | cold | 1 | 1.2500 | 1 | 0 | 1.2500 |
| final | RTX 3090 | early | 16 | tiled silu | 0 | cold | 2 | 1.1042 | 2 | 0 | 1.0973 |
| final | RTX 3090 | early | 16 | tiled silu | 1 | warm | 1 | 1.5218 | 1 | 0 | 1.5218 |
| final | RTX 3090 | early | 16 | tiled silu | 0 | warm | 2 | 1.3190 | 2 | 0 | 1.0874 |
| final | RTX 3090 | early | 16 | tiled silu | 1 | fresh | 1 | 1.2378 | 1 | 0 | 1.2378 |
| final | RTX 3090 | early | 16 | tiled silu | 0 | fresh | 2 | 1.2216 | 2 | 0 | 1.0938 |
| final | RTX 3090 | ship | 16 | tiled silu | 1 | cold | 1 | 1.2374 | 1 | 0 | 1.2374 |
| final | RTX 3090 | ship | 16 | tiled silu | 0 | cold | 2 | 1.0983 | 2 | 0 | 1.0937 |
| final | RTX 3090 | ship | 16 | tiled silu | 1 | warm | 1 | 1.5234 | 1 | 0 | 1.5234 |
| final | RTX 3090 | ship | 16 | tiled silu | 0 | warm | 2 | 1.3179 | 2 | 0 | 1.0856 |
| final | RTX 3090 | ship | 16 | tiled silu | 1 | fresh | 1 | 1.2336 | 1 | 0 | 1.2336 |
| final | RTX 3090 | ship | 16 | tiled silu | 0 | fresh | 2 | 1.2121 | 2 | 0 | 1.1025 |
| final | RTX 3090 | fixed | 32 | tiled sigmoid | 1 | cold | 1 | 1.0598 | 1 | 0 | 1.0598 |
| final | RTX 3090 | fixed | 32 | tiled sigmoid | 0 | cold | 2 | 1.0779 | 2 | 0 | 1.0633 |
| final | RTX 3090 | fixed | 32 | tiled sigmoid | 1 | warm | 1 | 1.1364 | 1 | 0 | 1.1364 |
| final | RTX 3090 | fixed | 32 | tiled sigmoid | 0 | warm | 2 | 1.0692 | 1 | 0 | 1.0326 |
| final | RTX 3090 | fixed | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0590 | 1 | 0 | 1.0590 |
| final | RTX 3090 | fixed | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0998 | 1 | 0 | 1.0482 |
| final | RTX 3090 | uint | 32 | tiled sigmoid | 1 | cold | 1 | 1.1370 | 1 | 0 | 1.1370 |
| final | RTX 3090 | uint | 32 | tiled sigmoid | 0 | cold | 2 | 1.0897 | 2 | 0 | 1.0729 |
| final | RTX 3090 | uint | 32 | tiled sigmoid | 1 | warm | 1 | 1.3269 | 1 | 0 | 1.3269 |
| final | RTX 3090 | uint | 32 | tiled sigmoid | 0 | warm | 2 | 1.0890 | 1 | 0 | 1.0400 |
| final | RTX 3090 | uint | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 3090 | uint | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1216 | 2 | 0 | 1.0566 |
| final | RTX 3090 | row | 32 | tiled sigmoid | 1 | cold | 1 | 1.2705 | 1 | 0 | 1.2705 |
| final | RTX 3090 | row | 32 | tiled sigmoid | 0 | cold | 2 | 1.0858 | 2 | 0 | 1.0758 |
| final | RTX 3090 | row | 32 | tiled sigmoid | 1 | warm | 1 | 1.3110 | 1 | 0 | 1.3110 |
| final | RTX 3090 | row | 32 | tiled sigmoid | 0 | warm | 2 | 1.0846 | 1 | 0 | 1.0369 |
| final | RTX 3090 | row | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0035 | 0 | 0 | 1.0035 |
| final | RTX 3090 | row | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1392 | 2 | 0 | 1.0603 |
| final | RTX 3090 | grid | 32 | tiled sigmoid | 1 | cold | 1 | 1.1191 | 1 | 0 | 1.1191 |
| final | RTX 3090 | grid | 32 | tiled sigmoid | 0 | cold | 2 | 1.0694 | 2 | 0 | 1.0674 |
| final | RTX 3090 | grid | 32 | tiled sigmoid | 1 | warm | 1 | 1.3221 | 1 | 0 | 1.3221 |
| final | RTX 3090 | grid | 32 | tiled sigmoid | 0 | warm | 2 | 1.0875 | 1 | 0 | 1.0466 |
| final | RTX 3090 | grid | 32 | tiled sigmoid | 1 | fresh | 1 | 1.1191 | 1 | 0 | 1.1191 |
| final | RTX 3090 | grid | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1202 | 2 | 0 | 1.0566 |
| final | RTX 3090 | early | 32 | tiled sigmoid | 1 | cold | 1 | 1.2340 | 1 | 0 | 1.2340 |
| final | RTX 3090 | early | 32 | tiled sigmoid | 0 | cold | 2 | 1.0836 | 2 | 0 | 1.0714 |
| final | RTX 3090 | early | 32 | tiled sigmoid | 1 | warm | 1 | 1.3206 | 1 | 0 | 1.3206 |
| final | RTX 3090 | early | 32 | tiled sigmoid | 0 | warm | 2 | 1.1066 | 1 | 0 | 1.0485 |
| final | RTX 3090 | early | 32 | tiled sigmoid | 1 | fresh | 1 | 1.2228 | 1 | 0 | 1.2228 |
| final | RTX 3090 | early | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1489 | 2 | 0 | 1.0565 |
| final | RTX 3090 | ship | 32 | tiled sigmoid | 1 | cold | 1 | 1.0725 | 1 | 0 | 1.0725 |
| final | RTX 3090 | ship | 32 | tiled sigmoid | 0 | cold | 2 | 1.0887 | 2 | 0 | 1.0717 |
| final | RTX 3090 | ship | 32 | tiled sigmoid | 1 | warm | 1 | 1.3285 | 1 | 0 | 1.3285 |
| final | RTX 3090 | ship | 32 | tiled sigmoid | 0 | warm | 2 | 1.1051 | 1 | 0 | 1.0444 |
| final | RTX 3090 | ship | 32 | tiled sigmoid | 1 | fresh | 1 | 1.1191 | 1 | 0 | 1.1191 |
| final | RTX 3090 | ship | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1355 | 2 | 0 | 1.0556 |
| final | RTX 3090 | fixed | 32 | tiled silu | 1 | cold | 8 | 1.0506 | 5 | 0 | 1.0000 |
| final | RTX 3090 | fixed | 32 | tiled silu | 0 | cold | 7 | 1.0572 | 4 | 0 | 1.0052 |
| final | RTX 3090 | fixed | 32 | tiled silu | 1 | warm | 8 | 1.1665 | 7 | 0 | 1.0418 |
| final | RTX 3090 | fixed | 32 | tiled silu | 0 | warm | 7 | 1.1332 | 5 | 0 | 1.0369 |
| final | RTX 3090 | fixed | 32 | tiled silu | 1 | fresh | 8 | 0.9960 | 0 | 2 | 0.9515 |
| final | RTX 3090 | fixed | 32 | tiled silu | 0 | fresh | 7 | 1.1059 | 7 | 0 | 1.0505 |
| final | RTX 3090 | uint | 32 | tiled silu | 1 | cold | 8 | 1.0940 | 6 | 0 | 1.0136 |
| final | RTX 3090 | uint | 32 | tiled silu | 0 | cold | 7 | 1.0848 | 7 | 0 | 1.0522 |
| final | RTX 3090 | uint | 32 | tiled silu | 1 | warm | 8 | 1.3246 | 8 | 0 | 1.2097 |
| final | RTX 3090 | uint | 32 | tiled silu | 0 | warm | 7 | 1.2000 | 6 | 0 | 1.0433 |
| final | RTX 3090 | uint | 32 | tiled silu | 1 | fresh | 8 | 1.0966 | 6 | 0 | 1.0154 |
| final | RTX 3090 | uint | 32 | tiled silu | 0 | fresh | 7 | 1.1514 | 7 | 0 | 1.0710 |
| final | RTX 3090 | row | 32 | tiled silu | 1 | cold | 8 | 1.1449 | 8 | 0 | 1.0954 |
| final | RTX 3090 | row | 32 | tiled silu | 0 | cold | 7 | 1.0923 | 7 | 0 | 1.0534 |
| final | RTX 3090 | row | 32 | tiled silu | 1 | warm | 8 | 1.3262 | 8 | 0 | 1.2097 |
| final | RTX 3090 | row | 32 | tiled silu | 0 | warm | 7 | 1.2192 | 6 | 0 | 1.0443 |
| final | RTX 3090 | row | 32 | tiled silu | 1 | fresh | 8 | 1.1030 | 7 | 0 | 1.0062 |
| final | RTX 3090 | row | 32 | tiled silu | 0 | fresh | 7 | 1.1796 | 7 | 0 | 1.0788 |
| final | RTX 3090 | grid | 32 | tiled silu | 1 | cold | 8 | 1.1050 | 8 | 0 | 1.0548 |
| final | RTX 3090 | grid | 32 | tiled silu | 0 | cold | 7 | 1.0795 | 7 | 0 | 1.0511 |
| final | RTX 3090 | grid | 32 | tiled silu | 1 | warm | 8 | 1.3443 | 8 | 0 | 1.2106 |
| final | RTX 3090 | grid | 32 | tiled silu | 0 | warm | 7 | 1.2582 | 6 | 0 | 1.0433 |
| final | RTX 3090 | grid | 32 | tiled silu | 1 | fresh | 8 | 1.0948 | 7 | 0 | 1.0154 |
| final | RTX 3090 | grid | 32 | tiled silu | 0 | fresh | 7 | 1.1476 | 7 | 0 | 1.0788 |
| final | RTX 3090 | early | 32 | tiled silu | 1 | cold | 8 | 1.0984 | 6 | 0 | 1.0332 |
| final | RTX 3090 | early | 32 | tiled silu | 0 | cold | 7 | 1.0766 | 7 | 0 | 1.0542 |
| final | RTX 3090 | early | 32 | tiled silu | 1 | warm | 8 | 1.3431 | 8 | 0 | 1.2196 |
| final | RTX 3090 | early | 32 | tiled silu | 0 | warm | 7 | 1.2797 | 6 | 0 | 1.0476 |
| final | RTX 3090 | early | 32 | tiled silu | 1 | fresh | 8 | 1.1015 | 7 | 0 | 1.0015 |
| final | RTX 3090 | early | 32 | tiled silu | 0 | fresh | 7 | 1.1799 | 7 | 0 | 1.0766 |
| final | RTX 3090 | ship | 32 | tiled silu | 1 | cold | 8 | 1.0977 | 7 | 0 | 1.0000 |
| final | RTX 3090 | ship | 32 | tiled silu | 0 | cold | 7 | 1.0835 | 7 | 0 | 1.0539 |
| final | RTX 3090 | ship | 32 | tiled silu | 1 | warm | 8 | 1.3511 | 8 | 0 | 1.2305 |
| final | RTX 3090 | ship | 32 | tiled silu | 0 | warm | 7 | 1.2826 | 6 | 0 | 1.0476 |
| final | RTX 3090 | ship | 32 | tiled silu | 1 | fresh | 8 | 1.1319 | 8 | 0 | 1.0954 |
| final | RTX 3090 | ship | 32 | tiled silu | 0 | fresh | 7 | 1.1728 | 7 | 0 | 1.0703 |
| final | RTX 3090 | fixed | 48 | tiled silu | 1 | cold | 6 | 1.0813 | 4 | 0 | 1.0000 |
| final | RTX 3090 | fixed | 48 | tiled silu | 0 | cold | 9 | 1.0633 | 6 | 0 | 1.0265 |
| final | RTX 3090 | fixed | 48 | tiled silu | 1 | warm | 6 | 1.1529 | 4 | 0 | 1.0313 |
| final | RTX 3090 | fixed | 48 | tiled silu | 0 | warm | 9 | 1.1490 | 8 | 0 | 1.0468 |
| final | RTX 3090 | fixed | 48 | tiled silu | 1 | fresh | 6 | 1.0557 | 4 | 0 | 1.0000 |
| final | RTX 3090 | fixed | 48 | tiled silu | 0 | fresh | 9 | 1.1279 | 9 | 0 | 1.0690 |
| final | RTX 3090 | uint | 48 | tiled silu | 1 | cold | 6 | 1.1502 | 6 | 0 | 1.0954 |
| final | RTX 3090 | uint | 48 | tiled silu | 0 | cold | 9 | 1.1029 | 8 | 0 | 1.0467 |
| final | RTX 3090 | uint | 48 | tiled silu | 1 | warm | 6 | 1.3130 | 6 | 0 | 1.1774 |
| final | RTX 3090 | uint | 48 | tiled silu | 0 | warm | 9 | 1.2134 | 8 | 0 | 1.0496 |
| final | RTX 3090 | uint | 48 | tiled silu | 1 | fresh | 6 | 1.0991 | 4 | 0 | 1.0000 |
| final | RTX 3090 | uint | 48 | tiled silu | 0 | fresh | 9 | 1.1752 | 9 | 0 | 1.0765 |
| final | RTX 3090 | row | 48 | tiled silu | 1 | cold | 6 | 1.1556 | 6 | 0 | 1.0524 |
| final | RTX 3090 | row | 48 | tiled silu | 0 | cold | 9 | 1.0967 | 9 | 0 | 1.0523 |
| final | RTX 3090 | row | 48 | tiled silu | 1 | warm | 6 | 1.3136 | 6 | 0 | 1.1674 |
| final | RTX 3090 | row | 48 | tiled silu | 0 | warm | 9 | 1.2326 | 8 | 0 | 1.0483 |
| final | RTX 3090 | row | 48 | tiled silu | 1 | fresh | 6 | 1.1559 | 6 | 0 | 1.0526 |
| final | RTX 3090 | row | 48 | tiled silu | 0 | fresh | 9 | 1.1706 | 9 | 0 | 1.0802 |
| final | RTX 3090 | grid | 48 | tiled silu | 1 | cold | 6 | 1.1495 | 5 | 0 | 1.0477 |
| final | RTX 3090 | grid | 48 | tiled silu | 0 | cold | 9 | 1.0903 | 7 | 0 | 1.0378 |
| final | RTX 3090 | grid | 48 | tiled silu | 1 | warm | 6 | 1.3318 | 6 | 0 | 1.1670 |
| final | RTX 3090 | grid | 48 | tiled silu | 0 | warm | 9 | 1.2698 | 9 | 0 | 1.0504 |
| final | RTX 3090 | grid | 48 | tiled silu | 1 | fresh | 6 | 1.1332 | 5 | 1 | 0.9480 |
| final | RTX 3090 | grid | 48 | tiled silu | 0 | fresh | 9 | 1.1595 | 9 | 0 | 1.0538 |
| final | RTX 3090 | early | 48 | tiled silu | 1 | cold | 6 | 1.1294 | 5 | 0 | 1.0477 |
| final | RTX 3090 | early | 48 | tiled silu | 0 | cold | 9 | 1.1034 | 8 | 0 | 1.0494 |
| final | RTX 3090 | early | 48 | tiled silu | 1 | warm | 6 | 1.3344 | 6 | 0 | 1.1774 |
| final | RTX 3090 | early | 48 | tiled silu | 0 | warm | 9 | 1.2957 | 9 | 0 | 1.0592 |
| final | RTX 3090 | early | 48 | tiled silu | 1 | fresh | 6 | 1.0801 | 4 | 0 | 1.0000 |
| final | RTX 3090 | early | 48 | tiled silu | 0 | fresh | 9 | 1.2069 | 9 | 0 | 1.0650 |
| final | RTX 3090 | ship | 48 | tiled silu | 1 | cold | 6 | 1.1323 | 5 | 0 | 1.0047 |
| final | RTX 3090 | ship | 48 | tiled silu | 0 | cold | 9 | 1.1063 | 8 | 0 | 1.0494 |
| final | RTX 3090 | ship | 48 | tiled silu | 1 | warm | 6 | 1.3443 | 6 | 0 | 1.1866 |
| final | RTX 3090 | ship | 48 | tiled silu | 0 | warm | 9 | 1.2997 | 9 | 0 | 1.0599 |
| final | RTX 3090 | ship | 48 | tiled silu | 1 | fresh | 6 | 1.1694 | 6 | 0 | 1.0668 |
| final | RTX 3090 | ship | 48 | tiled silu | 0 | fresh | 9 | 1.2097 | 9 | 0 | 1.0707 |
| final | RTX 3090 | fixed | 60 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 3090 | fixed | 60 | tiled sigmoid | 0 | cold | 2 | 1.0338 | 0 | 0 | 1.0251 |
| final | RTX 3090 | fixed | 60 | tiled sigmoid | 1 | warm | 1 | 1.0075 | 0 | 0 | 1.0075 |
| final | RTX 3090 | fixed | 60 | tiled sigmoid | 0 | warm | 2 | 1.0393 | 1 | 0 | 1.0244 |
| final | RTX 3090 | fixed | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0093 | 0 | 0 | 1.0093 |
| final | RTX 3090 | fixed | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0811 | 2 | 0 | 1.0733 |
| final | RTX 3090 | uint | 60 | tiled sigmoid | 1 | cold | 1 | 1.1180 | 1 | 0 | 1.1180 |
| final | RTX 3090 | uint | 60 | tiled sigmoid | 0 | cold | 2 | 1.0445 | 0 | 0 | 1.0435 |
| final | RTX 3090 | uint | 60 | tiled sigmoid | 1 | warm | 1 | 1.1580 | 1 | 0 | 1.1580 |
| final | RTX 3090 | uint | 60 | tiled sigmoid | 0 | warm | 2 | 1.0574 | 2 | 0 | 1.0544 |
| final | RTX 3090 | uint | 60 | tiled sigmoid | 1 | fresh | 1 | 1.1284 | 1 | 0 | 1.1284 |
| final | RTX 3090 | uint | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0946 | 2 | 0 | 1.0893 |
| final | RTX 3090 | row | 60 | tiled sigmoid | 1 | cold | 1 | 1.1331 | 1 | 0 | 1.1331 |
| final | RTX 3090 | row | 60 | tiled sigmoid | 0 | cold | 2 | 1.0419 | 0 | 0 | 1.0413 |
| final | RTX 3090 | row | 60 | tiled sigmoid | 1 | warm | 1 | 1.1630 | 1 | 0 | 1.1630 |
| final | RTX 3090 | row | 60 | tiled sigmoid | 0 | warm | 2 | 1.0568 | 2 | 0 | 1.0552 |
| final | RTX 3090 | row | 60 | tiled sigmoid | 1 | fresh | 1 | 1.1306 | 1 | 0 | 1.1306 |
| final | RTX 3090 | row | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0946 | 2 | 0 | 1.0893 |
| final | RTX 3090 | grid | 60 | tiled sigmoid | 1 | cold | 1 | 1.0725 | 1 | 0 | 1.0725 |
| final | RTX 3090 | grid | 60 | tiled sigmoid | 0 | cold | 2 | 1.0288 | 0 | 0 | 1.0263 |
| final | RTX 3090 | grid | 60 | tiled sigmoid | 1 | warm | 1 | 1.2033 | 1 | 0 | 1.2033 |
| final | RTX 3090 | grid | 60 | tiled sigmoid | 0 | warm | 2 | 1.0462 | 0 | 0 | 1.0440 |
| final | RTX 3090 | grid | 60 | tiled sigmoid | 1 | fresh | 1 | 1.1288 | 1 | 0 | 1.1288 |
| final | RTX 3090 | grid | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0892 | 2 | 0 | 1.0793 |
| final | RTX 3090 | early | 60 | tiled sigmoid | 1 | cold | 1 | 1.1180 | 1 | 0 | 1.1180 |
| final | RTX 3090 | early | 60 | tiled sigmoid | 0 | cold | 2 | 1.0459 | 0 | 0 | 1.0445 |
| final | RTX 3090 | early | 60 | tiled sigmoid | 1 | warm | 1 | 1.1574 | 1 | 0 | 1.1574 |
| final | RTX 3090 | early | 60 | tiled sigmoid | 0 | warm | 2 | 1.0582 | 2 | 0 | 1.0567 |
| final | RTX 3090 | early | 60 | tiled sigmoid | 1 | fresh | 1 | 1.1267 | 1 | 0 | 1.1267 |
| final | RTX 3090 | early | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0989 | 2 | 0 | 1.0889 |
| final | RTX 3090 | ship | 60 | tiled sigmoid | 1 | cold | 1 | 1.1180 | 1 | 0 | 1.1180 |
| final | RTX 3090 | ship | 60 | tiled sigmoid | 0 | cold | 2 | 1.0458 | 0 | 0 | 1.0421 |
| final | RTX 3090 | ship | 60 | tiled sigmoid | 1 | warm | 1 | 1.1747 | 1 | 0 | 1.1747 |
| final | RTX 3090 | ship | 60 | tiled sigmoid | 0 | warm | 2 | 1.0575 | 2 | 0 | 1.0567 |
| final | RTX 3090 | ship | 60 | tiled sigmoid | 1 | fresh | 1 | 1.1375 | 1 | 0 | 1.1375 |
| final | RTX 3090 | ship | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0944 | 2 | 0 | 1.0889 |
| final | RTX 3090 | fixed | 64 | tiled silu | 1 | cold | 1 | 1.0093 | 0 | 0 | 1.0093 |
| final | RTX 3090 | fixed | 64 | tiled silu | 0 | cold | 2 | 1.0459 | 0 | 0 | 1.0440 |
| final | RTX 3090 | fixed | 64 | tiled silu | 1 | warm | 1 | 1.0529 | 1 | 0 | 1.0529 |
| final | RTX 3090 | fixed | 64 | tiled silu | 0 | warm | 2 | 1.0517 | 1 | 0 | 1.0362 |
| final | RTX 3090 | fixed | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 3090 | fixed | 64 | tiled silu | 0 | fresh | 2 | 1.1653 | 2 | 0 | 1.1222 |
| final | RTX 3090 | uint | 64 | tiled silu | 1 | cold | 1 | 1.0597 | 1 | 0 | 1.0597 |
| final | RTX 3090 | uint | 64 | tiled silu | 0 | cold | 2 | 1.0529 | 1 | 0 | 1.0464 |
| final | RTX 3090 | uint | 64 | tiled silu | 1 | warm | 1 | 1.2156 | 1 | 0 | 1.2156 |
| final | RTX 3090 | uint | 64 | tiled silu | 0 | warm | 2 | 1.0651 | 2 | 0 | 1.0617 |
| final | RTX 3090 | uint | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 3090 | uint | 64 | tiled silu | 0 | fresh | 2 | 1.1695 | 2 | 0 | 1.1397 |
| final | RTX 3090 | row | 64 | tiled silu | 1 | cold | 1 | 1.1095 | 1 | 0 | 1.1095 |
| final | RTX 3090 | row | 64 | tiled silu | 0 | cold | 2 | 1.0565 | 1 | 0 | 1.0458 |
| final | RTX 3090 | row | 64 | tiled silu | 1 | warm | 1 | 1.2090 | 1 | 0 | 1.2090 |
| final | RTX 3090 | row | 64 | tiled silu | 0 | warm | 2 | 1.0651 | 2 | 0 | 1.0596 |
| final | RTX 3090 | row | 64 | tiled silu | 1 | fresh | 1 | 1.0590 | 1 | 0 | 1.0590 |
| final | RTX 3090 | row | 64 | tiled silu | 0 | fresh | 2 | 1.1668 | 2 | 0 | 1.1396 |
| final | RTX 3090 | grid | 64 | tiled silu | 1 | cold | 1 | 1.0744 | 1 | 0 | 1.0744 |
| final | RTX 3090 | grid | 64 | tiled silu | 0 | cold | 2 | 1.0470 | 1 | 0 | 1.0349 |
| final | RTX 3090 | grid | 64 | tiled silu | 1 | warm | 1 | 1.2105 | 1 | 0 | 1.2105 |
| final | RTX 3090 | grid | 64 | tiled silu | 0 | warm | 2 | 1.0601 | 2 | 0 | 1.0595 |
| final | RTX 3090 | grid | 64 | tiled silu | 1 | fresh | 1 | 1.0590 | 1 | 0 | 1.0590 |
| final | RTX 3090 | grid | 64 | tiled silu | 0 | fresh | 2 | 1.1639 | 2 | 0 | 1.1386 |
| final | RTX 3090 | early | 64 | tiled silu | 1 | cold | 1 | 1.1364 | 1 | 0 | 1.1364 |
| final | RTX 3090 | early | 64 | tiled silu | 0 | cold | 2 | 1.0555 | 1 | 0 | 1.0458 |
| final | RTX 3090 | early | 64 | tiled silu | 1 | warm | 1 | 1.2100 | 1 | 0 | 1.2100 |
| final | RTX 3090 | early | 64 | tiled silu | 0 | warm | 2 | 1.0746 | 2 | 0 | 1.0690 |
| final | RTX 3090 | early | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 3090 | early | 64 | tiled silu | 0 | fresh | 2 | 1.1687 | 2 | 0 | 1.1405 |
| final | RTX 3090 | ship | 64 | tiled silu | 1 | cold | 1 | 1.1745 | 1 | 0 | 1.1745 |
| final | RTX 3090 | ship | 64 | tiled silu | 0 | cold | 2 | 1.0615 | 1 | 0 | 1.0480 |
| final | RTX 3090 | ship | 64 | tiled silu | 1 | warm | 1 | 1.2086 | 1 | 0 | 1.2086 |
| final | RTX 3090 | ship | 64 | tiled silu | 0 | warm | 2 | 1.0773 | 2 | 0 | 1.0708 |
| final | RTX 3090 | ship | 64 | tiled silu | 1 | fresh | 1 | 1.0590 | 1 | 0 | 1.0590 |
| final | RTX 3090 | ship | 64 | tiled silu | 0 | fresh | 2 | 1.1698 | 2 | 0 | 1.1408 |
| final | RTX 4060 Ti | fixed | 16 | tiled silu | 1 | cold | 1 | 1.0714 | 1 | 0 | 1.0714 |
| final | RTX 4060 Ti | fixed | 16 | tiled silu | 0 | cold | 2 | 1.0306 | 0 | 0 | 1.0135 |
| final | RTX 4060 Ti | fixed | 16 | tiled silu | 1 | warm | 1 | 1.1716 | 1 | 0 | 1.1716 |
| final | RTX 4060 Ti | fixed | 16 | tiled silu | 0 | warm | 2 | 1.2692 | 2 | 0 | 1.2652 |
| final | RTX 4060 Ti | fixed | 16 | tiled silu | 1 | fresh | 1 | 1.1371 | 1 | 0 | 1.1371 |
| final | RTX 4060 Ti | fixed | 16 | tiled silu | 0 | fresh | 2 | 1.1667 | 2 | 0 | 1.1611 |
| final | RTX 4060 Ti | uint | 16 | tiled silu | 1 | cold | 1 | 1.1547 | 1 | 0 | 1.1547 |
| final | RTX 4060 Ti | uint | 16 | tiled silu | 0 | cold | 2 | 1.0392 | 1 | 0 | 1.0193 |
| final | RTX 4060 Ti | uint | 16 | tiled silu | 1 | warm | 1 | 1.3601 | 1 | 0 | 1.3601 |
| final | RTX 4060 Ti | uint | 16 | tiled silu | 0 | warm | 2 | 1.4420 | 2 | 0 | 1.4382 |
| final | RTX 4060 Ti | uint | 16 | tiled silu | 1 | fresh | 1 | 1.1371 | 1 | 0 | 1.1371 |
| final | RTX 4060 Ti | uint | 16 | tiled silu | 0 | fresh | 2 | 1.2113 | 2 | 0 | 1.1901 |
| final | RTX 4060 Ti | row | 16 | tiled silu | 1 | cold | 1 | 1.1459 | 1 | 0 | 1.1459 |
| final | RTX 4060 Ti | row | 16 | tiled silu | 0 | cold | 2 | 1.0328 | 0 | 0 | 1.0167 |
| final | RTX 4060 Ti | row | 16 | tiled silu | 1 | warm | 1 | 1.3618 | 1 | 0 | 1.3618 |
| final | RTX 4060 Ti | row | 16 | tiled silu | 0 | warm | 2 | 1.5339 | 2 | 0 | 1.5294 |
| final | RTX 4060 Ti | row | 16 | tiled silu | 1 | fresh | 1 | 1.0774 | 1 | 0 | 1.0774 |
| final | RTX 4060 Ti | row | 16 | tiled silu | 0 | fresh | 2 | 1.2091 | 2 | 0 | 1.1738 |
| final | RTX 4060 Ti | grid | 16 | tiled silu | 1 | cold | 1 | 1.1547 | 1 | 0 | 1.1547 |
| final | RTX 4060 Ti | grid | 16 | tiled silu | 0 | cold | 2 | 1.0317 | 1 | 0 | 1.0055 |
| final | RTX 4060 Ti | grid | 16 | tiled silu | 1 | warm | 1 | 1.3348 | 1 | 0 | 1.3348 |
| final | RTX 4060 Ti | grid | 16 | tiled silu | 0 | warm | 2 | 1.8147 | 2 | 0 | 1.7910 |
| final | RTX 4060 Ti | grid | 16 | tiled silu | 1 | fresh | 1 | 1.0039 | 0 | 0 | 1.0039 |
| final | RTX 4060 Ti | grid | 16 | tiled silu | 0 | fresh | 2 | 1.1648 | 2 | 0 | 1.1005 |
| final | RTX 4060 Ti | early | 16 | tiled silu | 1 | cold | 1 | 1.0937 | 1 | 0 | 1.0937 |
| final | RTX 4060 Ti | early | 16 | tiled silu | 0 | cold | 2 | 1.0290 | 0 | 0 | 1.0193 |
| final | RTX 4060 Ti | early | 16 | tiled silu | 1 | warm | 1 | 1.3497 | 1 | 0 | 1.3497 |
| final | RTX 4060 Ti | early | 16 | tiled silu | 0 | warm | 2 | 1.8699 | 2 | 0 | 1.8321 |
| final | RTX 4060 Ti | early | 16 | tiled silu | 1 | fresh | 1 | 1.1637 | 1 | 0 | 1.1637 |
| final | RTX 4060 Ti | early | 16 | tiled silu | 0 | fresh | 2 | 1.2179 | 2 | 0 | 1.2030 |
| final | RTX 4060 Ti | ship | 16 | tiled silu | 1 | cold | 1 | 1.0774 | 1 | 0 | 1.0774 |
| final | RTX 4060 Ti | ship | 16 | tiled silu | 0 | cold | 2 | 1.0421 | 1 | 0 | 1.0166 |
| final | RTX 4060 Ti | ship | 16 | tiled silu | 1 | warm | 1 | 1.3522 | 1 | 0 | 1.3522 |
| final | RTX 4060 Ti | ship | 16 | tiled silu | 0 | warm | 2 | 1.8768 | 2 | 0 | 1.8462 |
| final | RTX 4060 Ti | ship | 16 | tiled silu | 1 | fresh | 1 | 1.1592 | 1 | 0 | 1.1592 |
| final | RTX 4060 Ti | ship | 16 | tiled silu | 0 | fresh | 2 | 1.2188 | 2 | 0 | 1.2088 |
| final | RTX 4060 Ti | fixed | 32 | tiled sigmoid | 1 | cold | 1 | 0.8962 | 0 | 1 | 0.8962 |
| final | RTX 4060 Ti | fixed | 32 | tiled sigmoid | 0 | cold | 2 | 1.0166 | 0 | 0 | 1.0106 |
| final | RTX 4060 Ti | fixed | 32 | tiled sigmoid | 1 | warm | 1 | 1.1295 | 1 | 0 | 1.1295 |
| final | RTX 4060 Ti | fixed | 32 | tiled sigmoid | 0 | warm | 2 | 1.1164 | 1 | 1 | 0.9917 |
| final | RTX 4060 Ti | fixed | 32 | tiled sigmoid | 1 | fresh | 1 | 0.9961 | 0 | 1 | 0.9961 |
| final | RTX 4060 Ti | fixed | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0915 | 2 | 0 | 1.0508 |
| final | RTX 4060 Ti | uint | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4060 Ti | uint | 32 | tiled sigmoid | 0 | cold | 2 | 1.0234 | 0 | 0 | 1.0214 |
| final | RTX 4060 Ti | uint | 32 | tiled sigmoid | 1 | warm | 1 | 1.3130 | 1 | 0 | 1.3130 |
| final | RTX 4060 Ti | uint | 32 | tiled sigmoid | 0 | warm | 2 | 1.1884 | 1 | 1 | 0.9851 |
| final | RTX 4060 Ti | uint | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4060 Ti | uint | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0923 | 2 | 0 | 1.0524 |
| final | RTX 4060 Ti | row | 32 | tiled sigmoid | 1 | cold | 1 | 0.8944 | 0 | 1 | 0.8944 |
| final | RTX 4060 Ti | row | 32 | tiled sigmoid | 0 | cold | 2 | 1.0261 | 0 | 0 | 1.0213 |
| final | RTX 4060 Ti | row | 32 | tiled sigmoid | 1 | warm | 1 | 1.3152 | 1 | 0 | 1.3152 |
| final | RTX 4060 Ti | row | 32 | tiled sigmoid | 0 | warm | 2 | 1.2456 | 1 | 1 | 0.9874 |
| final | RTX 4060 Ti | row | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4060 Ti | row | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0960 | 2 | 0 | 1.0596 |
| final | RTX 4060 Ti | grid | 32 | tiled sigmoid | 1 | cold | 1 | 0.9981 | 0 | 1 | 0.9981 |
| final | RTX 4060 Ti | grid | 32 | tiled sigmoid | 0 | cold | 2 | 0.9955 | 0 | 1 | 0.9743 |
| final | RTX 4060 Ti | grid | 32 | tiled sigmoid | 1 | warm | 1 | 1.3036 | 1 | 0 | 1.3036 |
| final | RTX 4060 Ti | grid | 32 | tiled sigmoid | 0 | warm | 2 | 1.3488 | 1 | 1 | 0.9940 |
| final | RTX 4060 Ti | grid | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4060 Ti | grid | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0934 | 1 | 0 | 1.0472 |
| final | RTX 4060 Ti | early | 32 | tiled sigmoid | 1 | cold | 1 | 1.0019 | 0 | 0 | 1.0019 |
| final | RTX 4060 Ti | early | 32 | tiled sigmoid | 0 | cold | 2 | 1.0113 | 0 | 1 | 0.9948 |
| final | RTX 4060 Ti | early | 32 | tiled sigmoid | 1 | warm | 1 | 1.3073 | 1 | 0 | 1.3073 |
| final | RTX 4060 Ti | early | 32 | tiled sigmoid | 0 | warm | 2 | 1.3868 | 1 | 1 | 0.9970 |
| final | RTX 4060 Ti | early | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0613 | 1 | 0 | 1.0613 |
| final | RTX 4060 Ti | early | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1066 | 2 | 0 | 1.0547 |
| final | RTX 4060 Ti | ship | 32 | tiled sigmoid | 1 | cold | 1 | 1.0019 | 0 | 0 | 1.0019 |
| final | RTX 4060 Ti | ship | 32 | tiled sigmoid | 0 | cold | 2 | 1.0112 | 0 | 1 | 0.9948 |
| final | RTX 4060 Ti | ship | 32 | tiled sigmoid | 1 | warm | 1 | 1.3220 | 1 | 0 | 1.3220 |
| final | RTX 4060 Ti | ship | 32 | tiled sigmoid | 0 | warm | 2 | 1.3825 | 1 | 1 | 0.9920 |
| final | RTX 4060 Ti | ship | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0590 | 1 | 0 | 1.0590 |
| final | RTX 4060 Ti | ship | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1082 | 2 | 0 | 1.0567 |
| final | RTX 4060 Ti | fixed | 32 | tiled silu | 1 | cold | 8 | 1.0103 | 2 | 4 | 0.9472 |
| final | RTX 4060 Ti | fixed | 32 | tiled silu | 0 | cold | 7 | 1.0217 | 0 | 0 | 1.0000 |
| final | RTX 4060 Ti | fixed | 32 | tiled silu | 1 | warm | 8 | 1.1620 | 8 | 0 | 1.0543 |
| final | RTX 4060 Ti | fixed | 32 | tiled silu | 0 | warm | 7 | 1.1908 | 5 | 1 | 0.9893 |
| final | RTX 4060 Ti | fixed | 32 | tiled silu | 1 | fresh | 8 | 1.0003 | 0 | 2 | 0.9698 |
| final | RTX 4060 Ti | fixed | 32 | tiled silu | 0 | fresh | 7 | 1.0984 | 6 | 0 | 1.0281 |
| final | RTX 4060 Ti | uint | 32 | tiled silu | 1 | cold | 8 | 1.0535 | 3 | 0 | 1.0000 |
| final | RTX 4060 Ti | uint | 32 | tiled silu | 0 | cold | 7 | 1.0292 | 2 | 0 | 1.0014 |
| final | RTX 4060 Ti | uint | 32 | tiled silu | 1 | warm | 8 | 1.3027 | 8 | 0 | 1.1587 |
| final | RTX 4060 Ti | uint | 32 | tiled silu | 0 | warm | 7 | 1.3020 | 5 | 1 | 0.9886 |
| final | RTX 4060 Ti | uint | 32 | tiled silu | 1 | fresh | 8 | 1.0718 | 5 | 0 | 1.0058 |
| final | RTX 4060 Ti | uint | 32 | tiled silu | 0 | fresh | 7 | 1.1373 | 6 | 0 | 1.0252 |
| final | RTX 4060 Ti | row | 32 | tiled silu | 1 | cold | 8 | 1.0573 | 4 | 0 | 1.0000 |
| final | RTX 4060 Ti | row | 32 | tiled silu | 0 | cold | 7 | 1.0287 | 1 | 0 | 1.0000 |
| final | RTX 4060 Ti | row | 32 | tiled silu | 1 | warm | 8 | 1.3273 | 8 | 0 | 1.1829 |
| final | RTX 4060 Ti | row | 32 | tiled silu | 0 | warm | 7 | 1.3560 | 5 | 1 | 0.9853 |
| final | RTX 4060 Ti | row | 32 | tiled silu | 1 | fresh | 8 | 1.0654 | 4 | 0 | 1.0058 |
| final | RTX 4060 Ti | row | 32 | tiled silu | 0 | fresh | 7 | 1.1395 | 6 | 0 | 1.0296 |
| final | RTX 4060 Ti | grid | 32 | tiled silu | 1 | cold | 8 | 1.0453 | 4 | 0 | 1.0000 |
| final | RTX 4060 Ti | grid | 32 | tiled silu | 0 | cold | 7 | 1.0212 | 2 | 0 | 1.0000 |
| final | RTX 4060 Ti | grid | 32 | tiled silu | 1 | warm | 8 | 1.3877 | 8 | 0 | 1.2124 |
| final | RTX 4060 Ti | grid | 32 | tiled silu | 0 | warm | 7 | 1.5035 | 5 | 1 | 0.9902 |
| final | RTX 4060 Ti | grid | 32 | tiled silu | 1 | fresh | 8 | 1.0608 | 4 | 2 | 0.9143 |
| final | RTX 4060 Ti | grid | 32 | tiled silu | 0 | fresh | 7 | 1.1170 | 5 | 0 | 1.0358 |
| final | RTX 4060 Ti | early | 32 | tiled silu | 1 | cold | 8 | 1.0495 | 4 | 1 | 0.9743 |
| final | RTX 4060 Ti | early | 32 | tiled silu | 0 | cold | 7 | 1.0234 | 2 | 1 | 0.9801 |
| final | RTX 4060 Ti | early | 32 | tiled silu | 1 | warm | 8 | 1.4037 | 8 | 0 | 1.2279 |
| final | RTX 4060 Ti | early | 32 | tiled silu | 0 | warm | 7 | 1.5386 | 5 | 1 | 0.9856 |
| final | RTX 4060 Ti | early | 32 | tiled silu | 1 | fresh | 8 | 1.0561 | 4 | 0 | 1.0011 |
| final | RTX 4060 Ti | early | 32 | tiled silu | 0 | fresh | 7 | 1.1514 | 6 | 0 | 1.0230 |
| final | RTX 4060 Ti | ship | 32 | tiled silu | 1 | cold | 8 | 1.0125 | 1 | 1 | 0.9743 |
| final | RTX 4060 Ti | ship | 32 | tiled silu | 0 | cold | 7 | 1.0192 | 2 | 1 | 0.9588 |
| final | RTX 4060 Ti | ship | 32 | tiled silu | 1 | warm | 8 | 1.4133 | 8 | 0 | 1.2440 |
| final | RTX 4060 Ti | ship | 32 | tiled silu | 0 | warm | 7 | 1.5443 | 5 | 1 | 0.9953 |
| final | RTX 4060 Ti | ship | 32 | tiled silu | 1 | fresh | 8 | 1.0304 | 3 | 2 | 0.9580 |
| final | RTX 4060 Ti | ship | 32 | tiled silu | 0 | fresh | 7 | 1.1557 | 6 | 0 | 1.0244 |
| final | RTX 4060 Ti | fixed | 48 | tiled silu | 1 | cold | 6 | 1.0350 | 2 | 0 | 1.0000 |
| final | RTX 4060 Ti | fixed | 48 | tiled silu | 0 | cold | 9 | 1.0208 | 0 | 1 | 0.9787 |
| final | RTX 4060 Ti | fixed | 48 | tiled silu | 1 | warm | 6 | 1.1698 | 6 | 0 | 1.0787 |
| final | RTX 4060 Ti | fixed | 48 | tiled silu | 0 | warm | 9 | 1.1770 | 6 | 0 | 1.0023 |
| final | RTX 4060 Ti | fixed | 48 | tiled silu | 1 | fresh | 6 | 1.0161 | 1 | 1 | 0.9994 |
| final | RTX 4060 Ti | fixed | 48 | tiled silu | 0 | fresh | 9 | 1.0981 | 7 | 0 | 1.0152 |
| final | RTX 4060 Ti | uint | 48 | tiled silu | 1 | cold | 6 | 1.0662 | 3 | 0 | 1.0000 |
| final | RTX 4060 Ti | uint | 48 | tiled silu | 0 | cold | 9 | 1.0351 | 2 | 0 | 1.0126 |
| final | RTX 4060 Ti | uint | 48 | tiled silu | 1 | warm | 6 | 1.3211 | 6 | 0 | 1.2308 |
| final | RTX 4060 Ti | uint | 48 | tiled silu | 0 | warm | 9 | 1.2780 | 6 | 1 | 0.9982 |
| final | RTX 4060 Ti | uint | 48 | tiled silu | 1 | fresh | 6 | 1.0671 | 3 | 0 | 1.0000 |
| final | RTX 4060 Ti | uint | 48 | tiled silu | 0 | fresh | 9 | 1.1273 | 7 | 0 | 1.0184 |
| final | RTX 4060 Ti | row | 48 | tiled silu | 1 | cold | 6 | 1.0758 | 3 | 0 | 1.0000 |
| final | RTX 4060 Ti | row | 48 | tiled silu | 0 | cold | 9 | 1.0280 | 1 | 0 | 1.0000 |
| final | RTX 4060 Ti | row | 48 | tiled silu | 1 | warm | 6 | 1.3409 | 6 | 0 | 1.2469 |
| final | RTX 4060 Ti | row | 48 | tiled silu | 0 | warm | 9 | 1.3261 | 6 | 0 | 1.0004 |
| final | RTX 4060 Ti | row | 48 | tiled silu | 1 | fresh | 6 | 1.0645 | 5 | 0 | 1.0000 |
| final | RTX 4060 Ti | row | 48 | tiled silu | 0 | fresh | 9 | 1.1248 | 7 | 0 | 1.0183 |
| final | RTX 4060 Ti | grid | 48 | tiled silu | 1 | cold | 6 | 1.0380 | 3 | 0 | 1.0000 |
| final | RTX 4060 Ti | grid | 48 | tiled silu | 0 | cold | 9 | 0.9847 | 0 | 5 | 0.9034 |
| final | RTX 4060 Ti | grid | 48 | tiled silu | 1 | warm | 6 | 1.3964 | 6 | 0 | 1.2632 |
| final | RTX 4060 Ti | grid | 48 | tiled silu | 0 | warm | 9 | 1.4588 | 6 | 0 | 1.0031 |
| final | RTX 4060 Ti | grid | 48 | tiled silu | 1 | fresh | 6 | 1.0302 | 2 | 0 | 1.0000 |
| final | RTX 4060 Ti | grid | 48 | tiled silu | 0 | fresh | 9 | 1.0518 | 4 | 2 | 0.9637 |
| final | RTX 4060 Ti | early | 48 | tiled silu | 1 | cold | 6 | 1.0653 | 4 | 1 | 0.9969 |
| final | RTX 4060 Ti | early | 48 | tiled silu | 0 | cold | 9 | 1.0293 | 2 | 1 | 0.9983 |
| final | RTX 4060 Ti | early | 48 | tiled silu | 1 | warm | 6 | 1.4081 | 6 | 0 | 1.2632 |
| final | RTX 4060 Ti | early | 48 | tiled silu | 0 | warm | 9 | 1.4898 | 6 | 0 | 1.0102 |
| final | RTX 4060 Ti | early | 48 | tiled silu | 1 | fresh | 6 | 1.0807 | 4 | 1 | 0.9981 |
| final | RTX 4060 Ti | early | 48 | tiled silu | 0 | fresh | 9 | 1.1678 | 7 | 0 | 1.0188 |
| final | RTX 4060 Ti | ship | 48 | tiled silu | 1 | cold | 6 | 1.0682 | 3 | 1 | 0.9930 |
| final | RTX 4060 Ti | ship | 48 | tiled silu | 0 | cold | 9 | 1.0226 | 1 | 1 | 0.9787 |
| final | RTX 4060 Ti | ship | 48 | tiled silu | 1 | warm | 6 | 1.4090 | 6 | 0 | 1.2637 |
| final | RTX 4060 Ti | ship | 48 | tiled silu | 0 | warm | 9 | 1.4930 | 6 | 0 | 1.0093 |
| final | RTX 4060 Ti | ship | 48 | tiled silu | 1 | fresh | 6 | 1.0462 | 3 | 0 | 1.0000 |
| final | RTX 4060 Ti | ship | 48 | tiled silu | 0 | fresh | 9 | 1.1563 | 7 | 0 | 1.0152 |
| final | RTX 4060 Ti | fixed | 60 | tiled sigmoid | 1 | cold | 1 | 1.0477 | 0 | 0 | 1.0477 |
| final | RTX 4060 Ti | fixed | 60 | tiled sigmoid | 0 | cold | 2 | 1.0173 | 0 | 0 | 1.0121 |
| final | RTX 4060 Ti | fixed | 60 | tiled sigmoid | 1 | warm | 1 | 1.0706 | 1 | 0 | 1.0706 |
| final | RTX 4060 Ti | fixed | 60 | tiled sigmoid | 0 | warm | 2 | 1.1305 | 1 | 0 | 1.0205 |
| final | RTX 4060 Ti | fixed | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0155 | 0 | 0 | 1.0155 |
| final | RTX 4060 Ti | fixed | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0459 | 1 | 0 | 1.0228 |
| final | RTX 4060 Ti | uint | 60 | tiled sigmoid | 1 | cold | 1 | 1.0954 | 1 | 0 | 1.0954 |
| final | RTX 4060 Ti | uint | 60 | tiled sigmoid | 0 | cold | 2 | 1.0241 | 0 | 0 | 1.0235 |
| final | RTX 4060 Ti | uint | 60 | tiled sigmoid | 1 | warm | 1 | 1.2161 | 1 | 0 | 1.2161 |
| final | RTX 4060 Ti | uint | 60 | tiled sigmoid | 0 | warm | 2 | 1.2050 | 1 | 0 | 1.0145 |
| final | RTX 4060 Ti | uint | 60 | tiled sigmoid | 1 | fresh | 1 | 1.1138 | 1 | 0 | 1.1138 |
| final | RTX 4060 Ti | uint | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0534 | 1 | 0 | 1.0242 |
| final | RTX 4060 Ti | row | 60 | tiled sigmoid | 1 | cold | 1 | 1.0954 | 1 | 0 | 1.0954 |
| final | RTX 4060 Ti | row | 60 | tiled sigmoid | 0 | cold | 2 | 1.0258 | 0 | 0 | 1.0242 |
| final | RTX 4060 Ti | row | 60 | tiled sigmoid | 1 | warm | 1 | 1.2250 | 1 | 0 | 1.2250 |
| final | RTX 4060 Ti | row | 60 | tiled sigmoid | 0 | warm | 2 | 1.2656 | 1 | 0 | 1.0197 |
| final | RTX 4060 Ti | row | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0058 | 0 | 0 | 1.0058 |
| final | RTX 4060 Ti | row | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0576 | 1 | 0 | 1.0280 |
| final | RTX 4060 Ti | grid | 60 | tiled sigmoid | 1 | cold | 1 | 1.0477 | 0 | 0 | 1.0477 |
| final | RTX 4060 Ti | grid | 60 | tiled sigmoid | 0 | cold | 2 | 0.9533 | 0 | 2 | 0.9250 |
| final | RTX 4060 Ti | grid | 60 | tiled sigmoid | 1 | warm | 1 | 1.2175 | 1 | 0 | 1.2175 |
| final | RTX 4060 Ti | grid | 60 | tiled sigmoid | 0 | warm | 2 | 1.3559 | 1 | 1 | 0.9972 |
| final | RTX 4060 Ti | grid | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0082 | 0 | 0 | 1.0082 |
| final | RTX 4060 Ti | grid | 60 | tiled sigmoid | 0 | fresh | 2 | 0.9785 | 0 | 2 | 0.9760 |
| final | RTX 4060 Ti | early | 60 | tiled sigmoid | 1 | cold | 1 | 1.0477 | 0 | 0 | 1.0477 |
| final | RTX 4060 Ti | early | 60 | tiled sigmoid | 0 | cold | 2 | 1.0253 | 0 | 0 | 1.0210 |
| final | RTX 4060 Ti | early | 60 | tiled sigmoid | 1 | warm | 1 | 1.2564 | 1 | 0 | 1.2564 |
| final | RTX 4060 Ti | early | 60 | tiled sigmoid | 0 | warm | 2 | 1.4037 | 1 | 0 | 1.0188 |
| final | RTX 4060 Ti | early | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0058 | 0 | 0 | 1.0058 |
| final | RTX 4060 Ti | early | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0530 | 1 | 0 | 1.0182 |
| final | RTX 4060 Ti | ship | 60 | tiled sigmoid | 1 | cold | 1 | 1.0954 | 1 | 0 | 1.0954 |
| final | RTX 4060 Ti | ship | 60 | tiled sigmoid | 0 | cold | 2 | 1.0243 | 0 | 0 | 1.0189 |
| final | RTX 4060 Ti | ship | 60 | tiled sigmoid | 1 | warm | 1 | 1.2564 | 1 | 0 | 1.2564 |
| final | RTX 4060 Ti | ship | 60 | tiled sigmoid | 0 | warm | 2 | 1.4063 | 1 | 0 | 1.0205 |
| final | RTX 4060 Ti | ship | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0610 | 1 | 0 | 1.0610 |
| final | RTX 4060 Ti | ship | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0513 | 1 | 0 | 1.0153 |
| final | RTX 4060 Ti | fixed | 64 | tiled silu | 1 | cold | 1 | 0.9564 | 0 | 1 | 0.9564 |
| final | RTX 4060 Ti | fixed | 64 | tiled silu | 0 | cold | 2 | 1.0114 | 0 | 0 | 1.0111 |
| final | RTX 4060 Ti | fixed | 64 | tiled silu | 1 | warm | 1 | 1.0587 | 1 | 0 | 1.0587 |
| final | RTX 4060 Ti | fixed | 64 | tiled silu | 0 | warm | 2 | 1.1338 | 1 | 0 | 1.0178 |
| final | RTX 4060 Ti | fixed | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4060 Ti | fixed | 64 | tiled silu | 0 | fresh | 2 | 1.0484 | 1 | 0 | 1.0190 |
| final | RTX 4060 Ti | uint | 64 | tiled silu | 1 | cold | 1 | 1.0954 | 1 | 0 | 1.0954 |
| final | RTX 4060 Ti | uint | 64 | tiled silu | 0 | cold | 2 | 1.0155 | 0 | 0 | 1.0118 |
| final | RTX 4060 Ti | uint | 64 | tiled silu | 1 | warm | 1 | 1.1783 | 1 | 0 | 1.1783 |
| final | RTX 4060 Ti | uint | 64 | tiled silu | 0 | warm | 2 | 1.2065 | 1 | 0 | 1.0152 |
| final | RTX 4060 Ti | uint | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4060 Ti | uint | 64 | tiled silu | 0 | fresh | 2 | 1.0545 | 1 | 0 | 1.0176 |
| final | RTX 4060 Ti | row | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4060 Ti | row | 64 | tiled silu | 0 | cold | 2 | 1.0186 | 0 | 0 | 1.0150 |
| final | RTX 4060 Ti | row | 64 | tiled silu | 1 | warm | 1 | 1.1866 | 1 | 0 | 1.1866 |
| final | RTX 4060 Ti | row | 64 | tiled silu | 0 | warm | 2 | 1.2421 | 1 | 0 | 1.0142 |
| final | RTX 4060 Ti | row | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4060 Ti | row | 64 | tiled silu | 0 | fresh | 2 | 1.0557 | 1 | 0 | 1.0196 |
| final | RTX 4060 Ti | grid | 64 | tiled silu | 1 | cold | 1 | 1.0477 | 0 | 0 | 1.0477 |
| final | RTX 4060 Ti | grid | 64 | tiled silu | 0 | cold | 2 | 0.9861 | 0 | 1 | 0.9611 |
| final | RTX 4060 Ti | grid | 64 | tiled silu | 1 | warm | 1 | 1.2372 | 1 | 0 | 1.2372 |
| final | RTX 4060 Ti | grid | 64 | tiled silu | 0 | warm | 2 | 1.3497 | 1 | 1 | 0.9998 |
| final | RTX 4060 Ti | grid | 64 | tiled silu | 1 | fresh | 1 | 1.0505 | 1 | 0 | 1.0505 |
| final | RTX 4060 Ti | grid | 64 | tiled silu | 0 | fresh | 2 | 1.0204 | 0 | 0 | 1.0116 |
| final | RTX 4060 Ti | early | 64 | tiled silu | 1 | cold | 1 | 1.0477 | 0 | 0 | 1.0477 |
| final | RTX 4060 Ti | early | 64 | tiled silu | 0 | cold | 2 | 1.0134 | 0 | 0 | 1.0130 |
| final | RTX 4060 Ti | early | 64 | tiled silu | 1 | warm | 1 | 1.2453 | 1 | 0 | 1.2453 |
| final | RTX 4060 Ti | early | 64 | tiled silu | 0 | warm | 2 | 1.3845 | 1 | 0 | 1.0177 |
| final | RTX 4060 Ti | early | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4060 Ti | early | 64 | tiled silu | 0 | fresh | 2 | 1.0556 | 1 | 0 | 1.0169 |
| final | RTX 4060 Ti | ship | 64 | tiled silu | 1 | cold | 1 | 1.0954 | 1 | 0 | 1.0954 |
| final | RTX 4060 Ti | ship | 64 | tiled silu | 0 | cold | 2 | 1.0166 | 0 | 0 | 1.0137 |
| final | RTX 4060 Ti | ship | 64 | tiled silu | 1 | warm | 1 | 1.2469 | 1 | 0 | 1.2469 |
| final | RTX 4060 Ti | ship | 64 | tiled silu | 0 | warm | 2 | 1.3842 | 1 | 0 | 1.0183 |
| final | RTX 4060 Ti | ship | 64 | tiled silu | 1 | fresh | 1 | 1.0590 | 1 | 0 | 1.0590 |
| final | RTX 4060 Ti | ship | 64 | tiled silu | 0 | fresh | 2 | 1.0518 | 1 | 0 | 1.0121 |
| final | RTX 4080S | fixed | 16 | tiled silu | 1 | cold | 1 | 1.0267 | 0 | 0 | 1.0267 |
| final | RTX 4080S | fixed | 16 | tiled silu | 0 | cold | 2 | 1.0288 | 1 | 1 | 0.9913 |
| final | RTX 4080S | fixed | 16 | tiled silu | 1 | warm | 1 | 1.1649 | 1 | 0 | 1.1649 |
| final | RTX 4080S | fixed | 16 | tiled silu | 0 | warm | 2 | 1.2399 | 2 | 0 | 1.2377 |
| final | RTX 4080S | fixed | 16 | tiled silu | 1 | fresh | 1 | 0.9692 | 0 | 1 | 0.9692 |
| final | RTX 4080S | fixed | 16 | tiled silu | 0 | fresh | 2 | 1.0573 | 2 | 0 | 1.0527 |
| final | RTX 4080S | uint | 16 | tiled silu | 1 | cold | 1 | 1.0557 | 1 | 0 | 1.0557 |
| final | RTX 4080S | uint | 16 | tiled silu | 0 | cold | 2 | 1.0371 | 1 | 1 | 0.9990 |
| final | RTX 4080S | uint | 16 | tiled silu | 1 | warm | 1 | 1.3552 | 1 | 0 | 1.3552 |
| final | RTX 4080S | uint | 16 | tiled silu | 0 | warm | 2 | 1.3954 | 2 | 0 | 1.3793 |
| final | RTX 4080S | uint | 16 | tiled silu | 1 | fresh | 1 | 1.0376 | 0 | 0 | 1.0376 |
| final | RTX 4080S | uint | 16 | tiled silu | 0 | fresh | 2 | 1.0927 | 2 | 0 | 1.0785 |
| final | RTX 4080S | row | 16 | tiled silu | 1 | cold | 1 | 1.0078 | 0 | 0 | 1.0078 |
| final | RTX 4080S | row | 16 | tiled silu | 0 | cold | 2 | 1.0449 | 1 | 0 | 1.0001 |
| final | RTX 4080S | row | 16 | tiled silu | 1 | warm | 1 | 1.3483 | 1 | 0 | 1.3483 |
| final | RTX 4080S | row | 16 | tiled silu | 0 | warm | 2 | 1.4641 | 2 | 0 | 1.4463 |
| final | RTX 4080S | row | 16 | tiled silu | 1 | fresh | 1 | 1.1177 | 1 | 0 | 1.1177 |
| final | RTX 4080S | row | 16 | tiled silu | 0 | fresh | 2 | 1.1140 | 2 | 0 | 1.0838 |
| final | RTX 4080S | grid | 16 | tiled silu | 1 | cold | 1 | 0.9953 | 0 | 1 | 0.9953 |
| final | RTX 4080S | grid | 16 | tiled silu | 0 | cold | 2 | 1.0367 | 1 | 0 | 1.0030 |
| final | RTX 4080S | grid | 16 | tiled silu | 1 | warm | 1 | 1.4135 | 1 | 0 | 1.4135 |
| final | RTX 4080S | grid | 16 | tiled silu | 0 | warm | 2 | 1.6758 | 2 | 0 | 1.6128 |
| final | RTX 4080S | grid | 16 | tiled silu | 1 | fresh | 1 | 1.1372 | 1 | 0 | 1.1372 |
| final | RTX 4080S | grid | 16 | tiled silu | 0 | fresh | 2 | 1.1214 | 2 | 0 | 1.0996 |
| final | RTX 4080S | early | 16 | tiled silu | 1 | cold | 1 | 1.0143 | 0 | 0 | 1.0143 |
| final | RTX 4080S | early | 16 | tiled silu | 0 | cold | 2 | 1.0588 | 1 | 0 | 1.0159 |
| final | RTX 4080S | early | 16 | tiled silu | 1 | warm | 1 | 1.3488 | 1 | 0 | 1.3488 |
| final | RTX 4080S | early | 16 | tiled silu | 0 | warm | 2 | 1.7246 | 2 | 0 | 1.6602 |
| final | RTX 4080S | early | 16 | tiled silu | 1 | fresh | 1 | 1.0763 | 1 | 0 | 1.0763 |
| final | RTX 4080S | early | 16 | tiled silu | 0 | fresh | 2 | 1.1463 | 2 | 0 | 1.1024 |
| final | RTX 4080S | ship | 16 | tiled silu | 1 | cold | 1 | 1.0692 | 1 | 0 | 1.0692 |
| final | RTX 4080S | ship | 16 | tiled silu | 0 | cold | 2 | 1.0602 | 1 | 0 | 1.0179 |
| final | RTX 4080S | ship | 16 | tiled silu | 1 | warm | 1 | 1.3432 | 1 | 0 | 1.3432 |
| final | RTX 4080S | ship | 16 | tiled silu | 0 | warm | 2 | 1.7351 | 2 | 0 | 1.6770 |
| final | RTX 4080S | ship | 16 | tiled silu | 1 | fresh | 1 | 1.0191 | 0 | 0 | 1.0191 |
| final | RTX 4080S | ship | 16 | tiled silu | 0 | fresh | 2 | 1.1869 | 2 | 0 | 1.1018 |
| final | RTX 4080S | fixed | 32 | tiled sigmoid | 1 | cold | 1 | 1.0747 | 1 | 0 | 1.0747 |
| final | RTX 4080S | fixed | 32 | tiled sigmoid | 0 | cold | 2 | 1.0240 | 1 | 1 | 0.9928 |
| final | RTX 4080S | fixed | 32 | tiled sigmoid | 1 | warm | 1 | 1.1593 | 1 | 0 | 1.1593 |
| final | RTX 4080S | fixed | 32 | tiled sigmoid | 0 | warm | 2 | 1.2300 | 2 | 0 | 1.2101 |
| final | RTX 4080S | fixed | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0303 | 0 | 0 | 1.0303 |
| final | RTX 4080S | fixed | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1226 | 2 | 0 | 1.0743 |
| final | RTX 4080S | uint | 32 | tiled sigmoid | 1 | cold | 1 | 1.1672 | 1 | 0 | 1.1672 |
| final | RTX 4080S | uint | 32 | tiled sigmoid | 0 | cold | 2 | 1.0483 | 1 | 0 | 1.0054 |
| final | RTX 4080S | uint | 32 | tiled sigmoid | 1 | warm | 1 | 1.3347 | 1 | 0 | 1.3347 |
| final | RTX 4080S | uint | 32 | tiled sigmoid | 0 | warm | 2 | 1.3892 | 2 | 0 | 1.3572 |
| final | RTX 4080S | uint | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0680 | 1 | 0 | 1.0680 |
| final | RTX 4080S | uint | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1377 | 2 | 0 | 1.0770 |
| final | RTX 4080S | row | 32 | tiled sigmoid | 1 | cold | 1 | 1.1387 | 1 | 0 | 1.1387 |
| final | RTX 4080S | row | 32 | tiled sigmoid | 0 | cold | 2 | 1.0366 | 1 | 0 | 1.0062 |
| final | RTX 4080S | row | 32 | tiled sigmoid | 1 | warm | 1 | 1.3333 | 1 | 0 | 1.3333 |
| final | RTX 4080S | row | 32 | tiled sigmoid | 0 | warm | 2 | 1.5104 | 2 | 0 | 1.4674 |
| final | RTX 4080S | row | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0736 | 1 | 0 | 1.0736 |
| final | RTX 4080S | row | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1237 | 2 | 0 | 1.0673 |
| final | RTX 4080S | grid | 32 | tiled sigmoid | 1 | cold | 1 | 1.1465 | 1 | 0 | 1.1465 |
| final | RTX 4080S | grid | 32 | tiled sigmoid | 0 | cold | 2 | 0.9857 | 0 | 1 | 0.9635 |
| final | RTX 4080S | grid | 32 | tiled sigmoid | 1 | warm | 1 | 1.3028 | 1 | 0 | 1.3028 |
| final | RTX 4080S | grid | 32 | tiled sigmoid | 0 | warm | 2 | 1.7315 | 2 | 0 | 1.6532 |
| final | RTX 4080S | grid | 32 | tiled sigmoid | 1 | fresh | 1 | 1.1150 | 1 | 0 | 1.1150 |
| final | RTX 4080S | grid | 32 | tiled sigmoid | 0 | fresh | 2 | 1.0852 | 1 | 0 | 1.0188 |
| final | RTX 4080S | early | 32 | tiled sigmoid | 1 | cold | 1 | 1.1672 | 1 | 0 | 1.1672 |
| final | RTX 4080S | early | 32 | tiled sigmoid | 0 | cold | 2 | 1.0484 | 1 | 0 | 1.0240 |
| final | RTX 4080S | early | 32 | tiled sigmoid | 1 | warm | 1 | 1.3495 | 1 | 0 | 1.3495 |
| final | RTX 4080S | early | 32 | tiled sigmoid | 0 | warm | 2 | 1.8155 | 2 | 0 | 1.7302 |
| final | RTX 4080S | early | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0376 | 0 | 0 | 1.0376 |
| final | RTX 4080S | early | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1525 | 2 | 0 | 1.0792 |
| final | RTX 4080S | ship | 32 | tiled sigmoid | 1 | cold | 1 | 1.1672 | 1 | 0 | 1.1672 |
| final | RTX 4080S | ship | 32 | tiled sigmoid | 0 | cold | 2 | 1.0633 | 1 | 0 | 1.0223 |
| final | RTX 4080S | ship | 32 | tiled sigmoid | 1 | warm | 1 | 1.3521 | 1 | 0 | 1.3521 |
| final | RTX 4080S | ship | 32 | tiled sigmoid | 0 | warm | 2 | 1.8115 | 2 | 0 | 1.7186 |
| final | RTX 4080S | ship | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0423 | 0 | 0 | 1.0423 |
| final | RTX 4080S | ship | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1444 | 2 | 0 | 1.0779 |
| final | RTX 4080S | fixed | 32 | tiled silu | 1 | cold | 8 | 1.0194 | 1 | 2 | 0.9974 |
| final | RTX 4080S | fixed | 32 | tiled silu | 0 | cold | 7 | 1.0357 | 3 | 2 | 0.9837 |
| final | RTX 4080S | fixed | 32 | tiled silu | 1 | warm | 8 | 1.1768 | 8 | 0 | 1.0811 |
| final | RTX 4080S | fixed | 32 | tiled silu | 0 | warm | 7 | 1.2025 | 6 | 1 | 0.9884 |
| final | RTX 4080S | fixed | 32 | tiled silu | 1 | fresh | 8 | 1.0440 | 3 | 1 | 0.9866 |
| final | RTX 4080S | fixed | 32 | tiled silu | 0 | fresh | 7 | 1.0856 | 5 | 0 | 1.0431 |
| final | RTX 4080S | uint | 32 | tiled silu | 1 | cold | 8 | 1.0553 | 4 | 0 | 1.0000 |
| final | RTX 4080S | uint | 32 | tiled silu | 0 | cold | 7 | 1.0470 | 3 | 0 | 1.0054 |
| final | RTX 4080S | uint | 32 | tiled silu | 1 | warm | 8 | 1.3246 | 8 | 0 | 1.2128 |
| final | RTX 4080S | uint | 32 | tiled silu | 0 | warm | 7 | 1.3208 | 6 | 1 | 0.9881 |
| final | RTX 4080S | uint | 32 | tiled silu | 1 | fresh | 8 | 1.0887 | 6 | 1 | 0.9899 |
| final | RTX 4080S | uint | 32 | tiled silu | 0 | fresh | 7 | 1.1174 | 6 | 0 | 1.0488 |
| final | RTX 4080S | row | 32 | tiled silu | 1 | cold | 8 | 1.0937 | 6 | 1 | 0.9668 |
| final | RTX 4080S | row | 32 | tiled silu | 0 | cold | 7 | 1.0380 | 2 | 0 | 1.0089 |
| final | RTX 4080S | row | 32 | tiled silu | 1 | warm | 8 | 1.3314 | 8 | 0 | 1.2172 |
| final | RTX 4080S | row | 32 | tiled silu | 0 | warm | 7 | 1.3758 | 6 | 1 | 0.9883 |
| final | RTX 4080S | row | 32 | tiled silu | 1 | fresh | 8 | 1.0785 | 5 | 1 | 0.9744 |
| final | RTX 4080S | row | 32 | tiled silu | 0 | fresh | 7 | 1.1351 | 6 | 0 | 1.0394 |
| final | RTX 4080S | grid | 32 | tiled silu | 1 | cold | 8 | 1.0884 | 6 | 0 | 1.0051 |
| final | RTX 4080S | grid | 32 | tiled silu | 0 | cold | 7 | 1.0274 | 3 | 4 | 0.9451 |
| final | RTX 4080S | grid | 32 | tiled silu | 1 | warm | 8 | 1.3634 | 8 | 0 | 1.2600 |
| final | RTX 4080S | grid | 32 | tiled silu | 0 | warm | 7 | 1.5366 | 6 | 1 | 0.9913 |
| final | RTX 4080S | grid | 32 | tiled silu | 1 | fresh | 8 | 1.0890 | 6 | 1 | 0.9473 |
| final | RTX 4080S | grid | 32 | tiled silu | 0 | fresh | 7 | 1.0964 | 5 | 0 | 1.0038 |
| final | RTX 4080S | early | 32 | tiled silu | 1 | cold | 8 | 1.0690 | 5 | 0 | 1.0025 |
| final | RTX 4080S | early | 32 | tiled silu | 0 | cold | 7 | 1.0849 | 4 | 0 | 1.0174 |
| final | RTX 4080S | early | 32 | tiled silu | 1 | warm | 8 | 1.3685 | 8 | 0 | 1.2597 |
| final | RTX 4080S | early | 32 | tiled silu | 0 | warm | 7 | 1.5780 | 6 | 1 | 0.9831 |
| final | RTX 4080S | early | 32 | tiled silu | 1 | fresh | 8 | 1.0740 | 5 | 0 | 1.0000 |
| final | RTX 4080S | early | 32 | tiled silu | 0 | fresh | 7 | 1.1740 | 6 | 0 | 1.0394 |
| final | RTX 4080S | ship | 32 | tiled silu | 1 | cold | 8 | 1.0672 | 4 | 0 | 1.0000 |
| final | RTX 4080S | ship | 32 | tiled silu | 0 | cold | 7 | 1.0891 | 3 | 0 | 1.0150 |
| final | RTX 4080S | ship | 32 | tiled silu | 1 | warm | 8 | 1.3685 | 8 | 0 | 1.2473 |
| final | RTX 4080S | ship | 32 | tiled silu | 0 | warm | 7 | 1.5820 | 6 | 1 | 0.9831 |
| final | RTX 4080S | ship | 32 | tiled silu | 1 | fresh | 8 | 1.0906 | 6 | 1 | 0.9804 |
| final | RTX 4080S | ship | 32 | tiled silu | 0 | fresh | 7 | 1.1721 | 6 | 0 | 1.0351 |
| final | RTX 4080S | fixed | 48 | tiled silu | 1 | cold | 6 | 1.0302 | 1 | 1 | 0.9924 |
| final | RTX 4080S | fixed | 48 | tiled silu | 0 | cold | 9 | 1.0398 | 3 | 1 | 0.9981 |
| final | RTX 4080S | fixed | 48 | tiled silu | 1 | warm | 6 | 1.1894 | 6 | 0 | 1.1033 |
| final | RTX 4080S | fixed | 48 | tiled silu | 0 | warm | 9 | 1.1808 | 7 | 2 | 0.9955 |
| final | RTX 4080S | fixed | 48 | tiled silu | 1 | fresh | 6 | 1.0398 | 2 | 1 | 0.9789 |
| final | RTX 4080S | fixed | 48 | tiled silu | 0 | fresh | 9 | 1.0656 | 7 | 0 | 1.0026 |
| final | RTX 4080S | uint | 48 | tiled silu | 1 | cold | 6 | 1.1021 | 4 | 0 | 1.0000 |
| final | RTX 4080S | uint | 48 | tiled silu | 0 | cold | 9 | 1.0539 | 4 | 0 | 1.0015 |
| final | RTX 4080S | uint | 48 | tiled silu | 1 | warm | 6 | 1.3471 | 6 | 0 | 1.2676 |
| final | RTX 4080S | uint | 48 | tiled silu | 0 | warm | 9 | 1.2833 | 7 | 2 | 0.9920 |
| final | RTX 4080S | uint | 48 | tiled silu | 1 | fresh | 6 | 1.1046 | 6 | 0 | 1.0547 |
| final | RTX 4080S | uint | 48 | tiled silu | 0 | fresh | 9 | 1.0878 | 8 | 0 | 1.0268 |
| final | RTX 4080S | row | 48 | tiled silu | 1 | cold | 6 | 1.0730 | 4 | 0 | 1.0026 |
| final | RTX 4080S | row | 48 | tiled silu | 0 | cold | 9 | 1.0497 | 4 | 0 | 1.0022 |
| final | RTX 4080S | row | 48 | tiled silu | 1 | warm | 6 | 1.3530 | 6 | 0 | 1.2673 |
| final | RTX 4080S | row | 48 | tiled silu | 0 | warm | 9 | 1.3325 | 7 | 1 | 0.9915 |
| final | RTX 4080S | row | 48 | tiled silu | 1 | fresh | 6 | 1.0961 | 5 | 0 | 1.0376 |
| final | RTX 4080S | row | 48 | tiled silu | 0 | fresh | 9 | 1.1014 | 8 | 0 | 1.0308 |
| final | RTX 4080S | grid | 48 | tiled silu | 1 | cold | 6 | 1.1128 | 6 | 0 | 1.0521 |
| final | RTX 4080S | grid | 48 | tiled silu | 0 | cold | 9 | 0.9920 | 4 | 4 | 0.8223 |
| final | RTX 4080S | grid | 48 | tiled silu | 1 | warm | 6 | 1.3806 | 6 | 0 | 1.2963 |
| final | RTX 4080S | grid | 48 | tiled silu | 0 | warm | 9 | 1.4582 | 7 | 1 | 0.9371 |
| final | RTX 4080S | grid | 48 | tiled silu | 1 | fresh | 6 | 1.1027 | 4 | 0 | 1.0201 |
| final | RTX 4080S | grid | 48 | tiled silu | 0 | fresh | 9 | 1.0130 | 3 | 4 | 0.8913 |
| final | RTX 4080S | early | 48 | tiled silu | 1 | cold | 6 | 1.0734 | 4 | 0 | 1.0409 |
| final | RTX 4080S | early | 48 | tiled silu | 0 | cold | 9 | 1.0667 | 3 | 1 | 0.9967 |
| final | RTX 4080S | early | 48 | tiled silu | 1 | warm | 6 | 1.3825 | 6 | 0 | 1.2697 |
| final | RTX 4080S | early | 48 | tiled silu | 0 | warm | 9 | 1.5007 | 7 | 0 | 1.0075 |
| final | RTX 4080S | early | 48 | tiled silu | 1 | fresh | 6 | 1.0677 | 3 | 1 | 0.9904 |
| final | RTX 4080S | early | 48 | tiled silu | 0 | fresh | 9 | 1.1450 | 8 | 0 | 1.0183 |
| final | RTX 4080S | ship | 48 | tiled silu | 1 | cold | 6 | 1.0867 | 3 | 0 | 1.0246 |
| final | RTX 4080S | ship | 48 | tiled silu | 0 | cold | 9 | 1.0700 | 3 | 2 | 0.9916 |
| final | RTX 4080S | ship | 48 | tiled silu | 1 | warm | 6 | 1.3973 | 6 | 0 | 1.2824 |
| final | RTX 4080S | ship | 48 | tiled silu | 0 | warm | 9 | 1.5030 | 7 | 1 | 0.9995 |
| final | RTX 4080S | ship | 48 | tiled silu | 1 | fresh | 6 | 1.0815 | 4 | 0 | 1.0231 |
| final | RTX 4080S | ship | 48 | tiled silu | 0 | fresh | 9 | 1.1625 | 8 | 0 | 1.0204 |
| final | RTX 4080S | fixed | 60 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4080S | fixed | 60 | tiled sigmoid | 0 | cold | 2 | 1.0085 | 0 | 0 | 1.0003 |
| final | RTX 4080S | fixed | 60 | tiled sigmoid | 1 | warm | 1 | 1.1024 | 1 | 0 | 1.1024 |
| final | RTX 4080S | fixed | 60 | tiled sigmoid | 0 | warm | 2 | 1.1126 | 1 | 1 | 0.9916 |
| final | RTX 4080S | fixed | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4080S | fixed | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0859 | 2 | 0 | 1.0601 |
| final | RTX 4080S | uint | 60 | tiled sigmoid | 1 | cold | 1 | 1.1547 | 1 | 0 | 1.1547 |
| final | RTX 4080S | uint | 60 | tiled sigmoid | 0 | cold | 2 | 1.0132 | 0 | 0 | 1.0053 |
| final | RTX 4080S | uint | 60 | tiled sigmoid | 1 | warm | 1 | 1.2782 | 1 | 0 | 1.2782 |
| final | RTX 4080S | uint | 60 | tiled sigmoid | 0 | warm | 2 | 1.1854 | 1 | 1 | 0.9924 |
| final | RTX 4080S | uint | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0167 | 0 | 0 | 1.0167 |
| final | RTX 4080S | uint | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0813 | 1 | 0 | 1.0480 |
| final | RTX 4080S | row | 60 | tiled sigmoid | 1 | cold | 1 | 1.1547 | 1 | 0 | 1.1547 |
| final | RTX 4080S | row | 60 | tiled sigmoid | 0 | cold | 2 | 1.0090 | 0 | 1 | 0.9993 |
| final | RTX 4080S | row | 60 | tiled sigmoid | 1 | warm | 1 | 1.2723 | 1 | 0 | 1.2723 |
| final | RTX 4080S | row | 60 | tiled sigmoid | 0 | warm | 2 | 1.2334 | 1 | 1 | 0.9898 |
| final | RTX 4080S | row | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0048 | 0 | 0 | 1.0048 |
| final | RTX 4080S | row | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0977 | 2 | 0 | 1.0573 |
| final | RTX 4080S | grid | 60 | tiled sigmoid | 1 | cold | 1 | 1.1472 | 1 | 0 | 1.1472 |
| final | RTX 4080S | grid | 60 | tiled sigmoid | 0 | cold | 2 | 0.8808 | 0 | 2 | 0.8489 |
| final | RTX 4080S | grid | 60 | tiled sigmoid | 1 | warm | 1 | 1.2619 | 1 | 0 | 1.2619 |
| final | RTX 4080S | grid | 60 | tiled sigmoid | 0 | warm | 2 | 1.3236 | 1 | 1 | 0.9933 |
| final | RTX 4080S | grid | 60 | tiled sigmoid | 1 | fresh | 1 | 0.9908 | 0 | 1 | 0.9908 |
| final | RTX 4080S | grid | 60 | tiled sigmoid | 0 | fresh | 2 | 0.9433 | 0 | 2 | 0.9392 |
| final | RTX 4080S | early | 60 | tiled sigmoid | 1 | cold | 1 | 1.1107 | 1 | 0 | 1.1107 |
| final | RTX 4080S | early | 60 | tiled sigmoid | 0 | cold | 2 | 0.9991 | 0 | 1 | 0.9938 |
| final | RTX 4080S | early | 60 | tiled sigmoid | 1 | warm | 1 | 1.2856 | 1 | 0 | 1.2856 |
| final | RTX 4080S | early | 60 | tiled sigmoid | 0 | warm | 2 | 1.3602 | 1 | 1 | 0.9947 |
| final | RTX 4080S | early | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0774 | 1 | 0 | 1.0774 |
| final | RTX 4080S | early | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0988 | 2 | 0 | 1.0661 |
| final | RTX 4080S | ship | 60 | tiled sigmoid | 1 | cold | 1 | 1.0738 | 1 | 0 | 1.0738 |
| final | RTX 4080S | ship | 60 | tiled sigmoid | 0 | cold | 2 | 1.0119 | 0 | 0 | 1.0071 |
| final | RTX 4080S | ship | 60 | tiled sigmoid | 1 | warm | 1 | 1.2927 | 1 | 0 | 1.2927 |
| final | RTX 4080S | ship | 60 | tiled sigmoid | 0 | warm | 2 | 1.3603 | 1 | 1 | 0.9955 |
| final | RTX 4080S | ship | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0085 | 0 | 0 | 1.0085 |
| final | RTX 4080S | ship | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0924 | 2 | 0 | 1.0633 |
| final | RTX 4080S | fixed | 64 | tiled silu | 1 | cold | 1 | 0.8660 | 0 | 1 | 0.8660 |
| final | RTX 4080S | fixed | 64 | tiled silu | 0 | cold | 2 | 1.0120 | 0 | 0 | 1.0062 |
| final | RTX 4080S | fixed | 64 | tiled silu | 1 | warm | 1 | 1.1117 | 1 | 0 | 1.1117 |
| final | RTX 4080S | fixed | 64 | tiled silu | 0 | warm | 2 | 1.1123 | 1 | 1 | 0.9863 |
| final | RTX 4080S | fixed | 64 | tiled silu | 1 | fresh | 1 | 1.0154 | 0 | 0 | 1.0154 |
| final | RTX 4080S | fixed | 64 | tiled silu | 0 | fresh | 2 | 1.0612 | 1 | 0 | 1.0492 |
| final | RTX 4080S | uint | 64 | tiled silu | 1 | cold | 1 | 1.0574 | 1 | 0 | 1.0574 |
| final | RTX 4080S | uint | 64 | tiled silu | 0 | cold | 2 | 1.0153 | 0 | 0 | 1.0136 |
| final | RTX 4080S | uint | 64 | tiled silu | 1 | warm | 1 | 1.2703 | 1 | 0 | 1.2703 |
| final | RTX 4080S | uint | 64 | tiled silu | 0 | warm | 2 | 1.1801 | 1 | 1 | 0.9817 |
| final | RTX 4080S | uint | 64 | tiled silu | 1 | fresh | 1 | 1.1294 | 1 | 0 | 1.1294 |
| final | RTX 4080S | uint | 64 | tiled silu | 0 | fresh | 2 | 1.0780 | 1 | 0 | 1.0451 |
| final | RTX 4080S | row | 64 | tiled silu | 1 | cold | 1 | 1.0475 | 0 | 0 | 1.0475 |
| final | RTX 4080S | row | 64 | tiled silu | 0 | cold | 2 | 1.0007 | 0 | 1 | 0.9883 |
| final | RTX 4080S | row | 64 | tiled silu | 1 | warm | 1 | 1.2654 | 1 | 0 | 1.2654 |
| final | RTX 4080S | row | 64 | tiled silu | 0 | warm | 2 | 1.2172 | 1 | 1 | 0.9830 |
| final | RTX 4080S | row | 64 | tiled silu | 1 | fresh | 1 | 1.0506 | 1 | 0 | 1.0506 |
| final | RTX 4080S | row | 64 | tiled silu | 0 | fresh | 2 | 1.0691 | 1 | 0 | 1.0459 |
| final | RTX 4080S | grid | 64 | tiled silu | 1 | cold | 1 | 0.9955 | 0 | 1 | 0.9955 |
| final | RTX 4080S | grid | 64 | tiled silu | 0 | cold | 2 | 0.9291 | 0 | 2 | 0.9119 |
| final | RTX 4080S | grid | 64 | tiled silu | 1 | warm | 1 | 1.2720 | 1 | 0 | 1.2720 |
| final | RTX 4080S | grid | 64 | tiled silu | 0 | warm | 2 | 1.3331 | 1 | 0 | 1.0021 |
| final | RTX 4080S | grid | 64 | tiled silu | 1 | fresh | 1 | 1.0704 | 1 | 0 | 1.0704 |
| final | RTX 4080S | grid | 64 | tiled silu | 0 | fresh | 2 | 0.9919 | 0 | 2 | 0.9873 |
| final | RTX 4080S | early | 64 | tiled silu | 1 | cold | 1 | 1.0574 | 1 | 0 | 1.0574 |
| final | RTX 4080S | early | 64 | tiled silu | 0 | cold | 2 | 1.0286 | 1 | 0 | 1.0007 |
| final | RTX 4080S | early | 64 | tiled silu | 1 | warm | 1 | 1.2613 | 1 | 0 | 1.2613 |
| final | RTX 4080S | early | 64 | tiled silu | 0 | warm | 2 | 1.3432 | 1 | 1 | 0.9813 |
| final | RTX 4080S | early | 64 | tiled silu | 1 | fresh | 1 | 1.1143 | 1 | 0 | 1.1143 |
| final | RTX 4080S | early | 64 | tiled silu | 0 | fresh | 2 | 1.0858 | 1 | 0 | 1.0375 |
| final | RTX 4080S | ship | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 4080S | ship | 64 | tiled silu | 0 | cold | 2 | 1.0329 | 1 | 0 | 1.0026 |
| final | RTX 4080S | ship | 64 | tiled silu | 1 | warm | 1 | 1.2818 | 1 | 0 | 1.2818 |
| final | RTX 4080S | ship | 64 | tiled silu | 0 | warm | 2 | 1.3467 | 1 | 1 | 0.9826 |
| final | RTX 4080S | ship | 64 | tiled silu | 1 | fresh | 1 | 1.1547 | 1 | 0 | 1.1547 |
| final | RTX 4080S | ship | 64 | tiled silu | 0 | fresh | 2 | 1.0974 | 1 | 0 | 1.0468 |
| final | RTX 5080 | fixed | 16 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | fixed | 16 | tiled silu | 0 | cold | 2 | 1.0709 | 1 | 0 | 1.0469 |
| final | RTX 5080 | fixed | 16 | tiled silu | 1 | warm | 1 | 1.3135 | 1 | 0 | 1.3135 |
| final | RTX 5080 | fixed | 16 | tiled silu | 0 | warm | 2 | 1.3192 | 2 | 0 | 1.2842 |
| final | RTX 5080 | fixed | 16 | tiled silu | 1 | fresh | 1 | 1.0275 | 0 | 0 | 1.0275 |
| final | RTX 5080 | fixed | 16 | tiled silu | 0 | fresh | 2 | 1.1382 | 2 | 0 | 1.1180 |
| final | RTX 5080 | uint | 16 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | uint | 16 | tiled silu | 0 | cold | 2 | 1.1283 | 2 | 0 | 1.0609 |
| final | RTX 5080 | uint | 16 | tiled silu | 1 | warm | 1 | 1.6154 | 1 | 0 | 1.6154 |
| final | RTX 5080 | uint | 16 | tiled silu | 0 | warm | 2 | 1.5018 | 2 | 0 | 1.4545 |
| final | RTX 5080 | uint | 16 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | uint | 16 | tiled silu | 0 | fresh | 2 | 1.2154 | 2 | 0 | 1.1818 |
| final | RTX 5080 | row | 16 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | row | 16 | tiled silu | 0 | cold | 2 | 1.1668 | 2 | 0 | 1.0609 |
| final | RTX 5080 | row | 16 | tiled silu | 1 | warm | 1 | 1.6154 | 1 | 0 | 1.6154 |
| final | RTX 5080 | row | 16 | tiled silu | 0 | warm | 2 | 1.6173 | 2 | 0 | 1.6041 |
| final | RTX 5080 | row | 16 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | row | 16 | tiled silu | 0 | fresh | 2 | 1.2154 | 2 | 0 | 1.1818 |
| final | RTX 5080 | grid | 16 | tiled silu | 1 | cold | 1 | 1.0254 | 0 | 0 | 1.0254 |
| final | RTX 5080 | grid | 16 | tiled silu | 0 | cold | 2 | 1.0780 | 2 | 0 | 1.0609 |
| final | RTX 5080 | grid | 16 | tiled silu | 1 | warm | 1 | 1.6154 | 1 | 0 | 1.6154 |
| final | RTX 5080 | grid | 16 | tiled silu | 0 | warm | 2 | 1.7263 | 2 | 0 | 1.7222 |
| final | RTX 5080 | grid | 16 | tiled silu | 1 | fresh | 1 | 1.0112 | 0 | 0 | 1.0112 |
| final | RTX 5080 | grid | 16 | tiled silu | 0 | fresh | 2 | 1.2447 | 2 | 0 | 1.2395 |
| final | RTX 5080 | early | 16 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | early | 16 | tiled silu | 0 | cold | 2 | 1.2146 | 2 | 0 | 1.0609 |
| final | RTX 5080 | early | 16 | tiled silu | 1 | warm | 1 | 1.6154 | 1 | 0 | 1.6154 |
| final | RTX 5080 | early | 16 | tiled silu | 0 | warm | 2 | 1.8000 | 2 | 0 | 1.7778 |
| final | RTX 5080 | early | 16 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | early | 16 | tiled silu | 0 | fresh | 2 | 1.3231 | 2 | 0 | 1.3000 |
| final | RTX 5080 | ship | 16 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | ship | 16 | tiled silu | 0 | cold | 2 | 1.2069 | 2 | 0 | 1.0638 |
| final | RTX 5080 | ship | 16 | tiled silu | 1 | warm | 1 | 1.6154 | 1 | 0 | 1.6154 |
| final | RTX 5080 | ship | 16 | tiled silu | 0 | warm | 2 | 1.8002 | 2 | 0 | 1.7778 |
| final | RTX 5080 | ship | 16 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | ship | 16 | tiled silu | 0 | fresh | 2 | 1.2748 | 2 | 0 | 1.2500 |
| final | RTX 5080 | fixed | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | fixed | 32 | tiled sigmoid | 0 | cold | 2 | 1.0656 | 2 | 0 | 1.0541 |
| final | RTX 5080 | fixed | 32 | tiled sigmoid | 1 | warm | 1 | 1.2551 | 1 | 0 | 1.2551 |
| final | RTX 5080 | fixed | 32 | tiled sigmoid | 0 | warm | 2 | 1.3364 | 2 | 0 | 1.3324 |
| final | RTX 5080 | fixed | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | fixed | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1212 | 2 | 0 | 1.1000 |
| final | RTX 5080 | uint | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | uint | 32 | tiled sigmoid | 0 | cold | 2 | 1.0837 | 2 | 0 | 1.0795 |
| final | RTX 5080 | uint | 32 | tiled sigmoid | 1 | warm | 1 | 1.5385 | 1 | 0 | 1.5385 |
| final | RTX 5080 | uint | 32 | tiled sigmoid | 0 | warm | 2 | 1.5822 | 2 | 0 | 1.5661 |
| final | RTX 5080 | uint | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0275 | 0 | 0 | 1.0275 |
| final | RTX 5080 | uint | 32 | tiled sigmoid | 0 | fresh | 2 | 1.2193 | 2 | 0 | 1.1579 |
| final | RTX 5080 | row | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | row | 32 | tiled sigmoid | 0 | cold | 2 | 1.0703 | 2 | 0 | 1.0541 |
| final | RTX 5080 | row | 32 | tiled sigmoid | 1 | warm | 1 | 1.5519 | 1 | 0 | 1.5519 |
| final | RTX 5080 | row | 32 | tiled sigmoid | 0 | warm | 2 | 1.6917 | 2 | 0 | 1.6709 |
| final | RTX 5080 | row | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0297 | 0 | 0 | 1.0297 |
| final | RTX 5080 | row | 32 | tiled sigmoid | 0 | fresh | 2 | 1.2425 | 2 | 0 | 1.1579 |
| final | RTX 5080 | grid | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | grid | 32 | tiled sigmoid | 0 | cold | 2 | 1.0241 | 1 | 1 | 0.9950 |
| final | RTX 5080 | grid | 32 | tiled sigmoid | 1 | warm | 1 | 1.5385 | 1 | 0 | 1.5385 |
| final | RTX 5080 | grid | 32 | tiled sigmoid | 0 | warm | 2 | 1.7602 | 2 | 0 | 1.7305 |
| final | RTX 5080 | grid | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | grid | 32 | tiled sigmoid | 0 | fresh | 2 | 1.1212 | 2 | 0 | 1.1000 |
| final | RTX 5080 | early | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | early | 32 | tiled sigmoid | 0 | cold | 2 | 1.1037 | 2 | 0 | 1.0862 |
| final | RTX 5080 | early | 32 | tiled sigmoid | 1 | warm | 1 | 1.5385 | 1 | 0 | 1.5385 |
| final | RTX 5080 | early | 32 | tiled sigmoid | 0 | warm | 2 | 1.8337 | 2 | 0 | 1.8100 |
| final | RTX 5080 | early | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0386 | 0 | 0 | 1.0386 |
| final | RTX 5080 | early | 32 | tiled sigmoid | 0 | fresh | 2 | 1.3676 | 2 | 0 | 1.2222 |
| final | RTX 5080 | ship | 32 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | ship | 32 | tiled sigmoid | 0 | cold | 2 | 1.1361 | 2 | 0 | 1.0885 |
| final | RTX 5080 | ship | 32 | tiled sigmoid | 1 | warm | 1 | 1.6667 | 1 | 0 | 1.6667 |
| final | RTX 5080 | ship | 32 | tiled sigmoid | 0 | warm | 2 | 1.8326 | 2 | 0 | 1.8031 |
| final | RTX 5080 | ship | 32 | tiled sigmoid | 1 | fresh | 1 | 1.0022 | 0 | 0 | 1.0022 |
| final | RTX 5080 | ship | 32 | tiled sigmoid | 0 | fresh | 2 | 1.3984 | 2 | 0 | 1.2222 |
| final | RTX 5080 | fixed | 32 | tiled silu | 1 | cold | 8 | 1.0480 | 2 | 1 | 0.9987 |
| final | RTX 5080 | fixed | 32 | tiled silu | 0 | cold | 7 | 1.0925 | 5 | 0 | 1.0000 |
| final | RTX 5080 | fixed | 32 | tiled silu | 1 | warm | 8 | 1.2652 | 8 | 0 | 1.1247 |
| final | RTX 5080 | fixed | 32 | tiled silu | 0 | warm | 7 | 1.2957 | 7 | 0 | 1.0640 |
| final | RTX 5080 | fixed | 32 | tiled silu | 1 | fresh | 8 | 1.0109 | 1 | 1 | 0.9801 |
| final | RTX 5080 | fixed | 32 | tiled silu | 0 | fresh | 7 | 1.1093 | 6 | 0 | 1.0000 |
| final | RTX 5080 | uint | 32 | tiled silu | 1 | cold | 8 | 1.1030 | 3 | 0 | 1.0000 |
| final | RTX 5080 | uint | 32 | tiled silu | 0 | cold | 7 | 1.1051 | 5 | 0 | 1.0000 |
| final | RTX 5080 | uint | 32 | tiled silu | 1 | warm | 8 | 1.4785 | 8 | 0 | 1.1955 |
| final | RTX 5080 | uint | 32 | tiled silu | 0 | warm | 7 | 1.4502 | 7 | 0 | 1.0568 |
| final | RTX 5080 | uint | 32 | tiled silu | 1 | fresh | 8 | 1.0282 | 1 | 1 | 0.9801 |
| final | RTX 5080 | uint | 32 | tiled silu | 0 | fresh | 7 | 1.1743 | 6 | 0 | 1.0000 |
| final | RTX 5080 | row | 32 | tiled silu | 1 | cold | 8 | 1.1166 | 4 | 0 | 1.0000 |
| final | RTX 5080 | row | 32 | tiled silu | 0 | cold | 7 | 1.1100 | 5 | 0 | 1.0000 |
| final | RTX 5080 | row | 32 | tiled silu | 1 | warm | 8 | 1.5418 | 8 | 0 | 1.2718 |
| final | RTX 5080 | row | 32 | tiled silu | 0 | warm | 7 | 1.5147 | 7 | 0 | 1.0602 |
| final | RTX 5080 | row | 32 | tiled silu | 1 | fresh | 8 | 1.0278 | 1 | 1 | 0.9972 |
| final | RTX 5080 | row | 32 | tiled silu | 0 | fresh | 7 | 1.1731 | 6 | 0 | 1.0000 |
| final | RTX 5080 | grid | 32 | tiled silu | 1 | cold | 8 | 1.0987 | 3 | 0 | 1.0000 |
| final | RTX 5080 | grid | 32 | tiled silu | 0 | cold | 7 | 1.0714 | 3 | 2 | 0.9921 |
| final | RTX 5080 | grid | 32 | tiled silu | 1 | warm | 8 | 1.5036 | 8 | 0 | 1.2527 |
| final | RTX 5080 | grid | 32 | tiled silu | 0 | warm | 7 | 1.6029 | 6 | 0 | 1.0126 |
| final | RTX 5080 | grid | 32 | tiled silu | 1 | fresh | 8 | 1.0507 | 3 | 1 | 0.9801 |
| final | RTX 5080 | grid | 32 | tiled silu | 0 | fresh | 7 | 1.1404 | 6 | 0 | 1.0000 |
| final | RTX 5080 | early | 32 | tiled silu | 1 | cold | 8 | 1.0705 | 3 | 0 | 1.0000 |
| final | RTX 5080 | early | 32 | tiled silu | 0 | cold | 7 | 1.1439 | 5 | 0 | 1.0066 |
| final | RTX 5080 | early | 32 | tiled silu | 1 | warm | 8 | 1.5238 | 8 | 0 | 1.2975 |
| final | RTX 5080 | early | 32 | tiled silu | 0 | warm | 7 | 1.6806 | 7 | 0 | 1.0762 |
| final | RTX 5080 | early | 32 | tiled silu | 1 | fresh | 8 | 1.0664 | 2 | 0 | 1.0000 |
| final | RTX 5080 | early | 32 | tiled silu | 0 | fresh | 7 | 1.2319 | 6 | 0 | 1.0000 |
| final | RTX 5080 | ship | 32 | tiled silu | 1 | cold | 8 | 1.1315 | 5 | 0 | 1.0000 |
| final | RTX 5080 | ship | 32 | tiled silu | 0 | cold | 7 | 1.1412 | 5 | 0 | 1.0000 |
| final | RTX 5080 | ship | 32 | tiled silu | 1 | warm | 8 | 1.4847 | 8 | 0 | 1.1765 |
| final | RTX 5080 | ship | 32 | tiled silu | 0 | warm | 7 | 1.6589 | 7 | 0 | 1.0557 |
| final | RTX 5080 | ship | 32 | tiled silu | 1 | fresh | 8 | 1.0662 | 3 | 1 | 0.9739 |
| final | RTX 5080 | ship | 32 | tiled silu | 0 | fresh | 7 | 1.2156 | 6 | 0 | 1.0000 |
| final | RTX 5080 | fixed | 48 | tiled silu | 1 | cold | 6 | 0.9996 | 0 | 1 | 0.9978 |
| final | RTX 5080 | fixed | 48 | tiled silu | 0 | cold | 9 | 1.0767 | 6 | 0 | 1.0000 |
| final | RTX 5080 | fixed | 48 | tiled silu | 1 | warm | 6 | 1.2281 | 5 | 1 | 0.9000 |
| final | RTX 5080 | fixed | 48 | tiled silu | 0 | warm | 9 | 1.2740 | 8 | 0 | 1.0261 |
| final | RTX 5080 | fixed | 48 | tiled silu | 1 | fresh | 6 | 0.9944 | 1 | 2 | 0.9082 |
| final | RTX 5080 | fixed | 48 | tiled silu | 0 | fresh | 9 | 1.0906 | 6 | 0 | 1.0000 |
| final | RTX 5080 | uint | 48 | tiled silu | 1 | cold | 6 | 1.0176 | 1 | 1 | 0.9631 |
| final | RTX 5080 | uint | 48 | tiled silu | 0 | cold | 9 | 1.1344 | 7 | 0 | 1.0114 |
| final | RTX 5080 | uint | 48 | tiled silu | 1 | warm | 6 | 1.4706 | 5 | 0 | 1.0000 |
| final | RTX 5080 | uint | 48 | tiled silu | 0 | warm | 9 | 1.4153 | 8 | 0 | 1.0275 |
| final | RTX 5080 | uint | 48 | tiled silu | 1 | fresh | 6 | 1.0008 | 0 | 1 | 0.9736 |
| final | RTX 5080 | uint | 48 | tiled silu | 0 | fresh | 9 | 1.1382 | 7 | 0 | 1.0000 |
| final | RTX 5080 | row | 48 | tiled silu | 1 | cold | 6 | 1.0153 | 1 | 1 | 0.9696 |
| final | RTX 5080 | row | 48 | tiled silu | 0 | cold | 9 | 1.0902 | 6 | 0 | 1.0000 |
| final | RTX 5080 | row | 48 | tiled silu | 1 | warm | 6 | 1.5042 | 6 | 0 | 1.0590 |
| final | RTX 5080 | row | 48 | tiled silu | 0 | warm | 9 | 1.4649 | 8 | 0 | 1.0253 |
| final | RTX 5080 | row | 48 | tiled silu | 1 | fresh | 6 | 1.0384 | 1 | 1 | 0.9739 |
| final | RTX 5080 | row | 48 | tiled silu | 0 | fresh | 9 | 1.1619 | 7 | 0 | 1.0000 |
| final | RTX 5080 | grid | 48 | tiled silu | 1 | cold | 6 | 1.0597 | 2 | 1 | 0.9870 |
| final | RTX 5080 | grid | 48 | tiled silu | 0 | cold | 9 | 1.0611 | 4 | 3 | 0.9477 |
| final | RTX 5080 | grid | 48 | tiled silu | 1 | warm | 6 | 1.4818 | 6 | 0 | 1.0800 |
| final | RTX 5080 | grid | 48 | tiled silu | 0 | warm | 9 | 1.5308 | 8 | 1 | 0.9928 |
| final | RTX 5080 | grid | 48 | tiled silu | 1 | fresh | 6 | 1.0318 | 2 | 2 | 0.9479 |
| final | RTX 5080 | grid | 48 | tiled silu | 0 | fresh | 9 | 1.1010 | 6 | 1 | 0.9573 |
| final | RTX 5080 | early | 48 | tiled silu | 1 | cold | 6 | 1.0125 | 1 | 2 | 0.9717 |
| final | RTX 5080 | early | 48 | tiled silu | 0 | cold | 9 | 1.1548 | 6 | 0 | 1.0028 |
| final | RTX 5080 | early | 48 | tiled silu | 1 | warm | 6 | 1.5091 | 6 | 0 | 1.1244 |
| final | RTX 5080 | early | 48 | tiled silu | 0 | warm | 9 | 1.6198 | 8 | 0 | 1.0291 |
| final | RTX 5080 | early | 48 | tiled silu | 1 | fresh | 6 | 1.0152 | 1 | 1 | 0.9479 |
| final | RTX 5080 | early | 48 | tiled silu | 0 | fresh | 9 | 1.2200 | 7 | 0 | 1.0000 |
| final | RTX 5080 | ship | 48 | tiled silu | 1 | cold | 6 | 1.0408 | 2 | 2 | 0.9563 |
| final | RTX 5080 | ship | 48 | tiled silu | 0 | cold | 9 | 1.1685 | 7 | 0 | 1.0114 |
| final | RTX 5080 | ship | 48 | tiled silu | 1 | warm | 6 | 1.4706 | 6 | 0 | 1.0883 |
| final | RTX 5080 | ship | 48 | tiled silu | 0 | warm | 9 | 1.6113 | 8 | 0 | 1.0344 |
| final | RTX 5080 | ship | 48 | tiled silu | 1 | fresh | 6 | 1.0357 | 1 | 2 | 0.9739 |
| final | RTX 5080 | ship | 48 | tiled silu | 0 | fresh | 9 | 1.2202 | 7 | 0 | 1.0000 |
| final | RTX 5080 | fixed | 60 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | fixed | 60 | tiled sigmoid | 0 | cold | 2 | 1.0472 | 1 | 0 | 1.0092 |
| final | RTX 5080 | fixed | 60 | tiled sigmoid | 1 | warm | 1 | 1.3179 | 1 | 0 | 1.3179 |
| final | RTX 5080 | fixed | 60 | tiled sigmoid | 0 | warm | 2 | 1.1963 | 2 | 0 | 1.0776 |
| final | RTX 5080 | fixed | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | fixed | 60 | tiled sigmoid | 0 | fresh | 2 | 1.1106 | 2 | 0 | 1.0964 |
| final | RTX 5080 | uint | 60 | tiled sigmoid | 1 | cold | 1 | 1.0275 | 0 | 0 | 1.0275 |
| final | RTX 5080 | uint | 60 | tiled sigmoid | 0 | cold | 2 | 1.0584 | 1 | 0 | 1.0146 |
| final | RTX 5080 | uint | 60 | tiled sigmoid | 1 | warm | 1 | 1.6108 | 1 | 0 | 1.6108 |
| final | RTX 5080 | uint | 60 | tiled sigmoid | 0 | warm | 2 | 1.3060 | 2 | 0 | 1.0817 |
| final | RTX 5080 | uint | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | uint | 60 | tiled sigmoid | 0 | fresh | 2 | 1.1462 | 2 | 0 | 1.1398 |
| final | RTX 5080 | row | 60 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | row | 60 | tiled sigmoid | 0 | cold | 2 | 1.0556 | 1 | 0 | 1.0092 |
| final | RTX 5080 | row | 60 | tiled sigmoid | 1 | warm | 1 | 1.6071 | 1 | 0 | 1.6071 |
| final | RTX 5080 | row | 60 | tiled sigmoid | 0 | warm | 2 | 1.3523 | 2 | 0 | 1.0864 |
| final | RTX 5080 | row | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | row | 60 | tiled sigmoid | 0 | fresh | 2 | 1.1185 | 2 | 0 | 1.0909 |
| final | RTX 5080 | grid | 60 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | grid | 60 | tiled sigmoid | 0 | cold | 2 | 0.9868 | 0 | 1 | 0.9402 |
| final | RTX 5080 | grid | 60 | tiled sigmoid | 1 | warm | 1 | 1.5822 | 1 | 0 | 1.5822 |
| final | RTX 5080 | grid | 60 | tiled sigmoid | 0 | warm | 2 | 1.3251 | 1 | 0 | 1.0121 |
| final | RTX 5080 | grid | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0110 | 0 | 0 | 1.0110 |
| final | RTX 5080 | grid | 60 | tiled sigmoid | 0 | fresh | 2 | 1.0955 | 1 | 0 | 1.0001 |
| final | RTX 5080 | early | 60 | tiled sigmoid | 1 | cold | 1 | 1.0195 | 0 | 0 | 1.0195 |
| final | RTX 5080 | early | 60 | tiled sigmoid | 0 | cold | 2 | 1.0726 | 1 | 0 | 1.0239 |
| final | RTX 5080 | early | 60 | tiled sigmoid | 1 | warm | 1 | 1.5431 | 1 | 0 | 1.5431 |
| final | RTX 5080 | early | 60 | tiled sigmoid | 0 | warm | 2 | 1.4012 | 2 | 0 | 1.0834 |
| final | RTX 5080 | early | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | early | 60 | tiled sigmoid | 0 | fresh | 2 | 1.1753 | 2 | 0 | 1.1453 |
| final | RTX 5080 | ship | 60 | tiled sigmoid | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | ship | 60 | tiled sigmoid | 0 | cold | 2 | 1.0789 | 1 | 0 | 1.0184 |
| final | RTX 5080 | ship | 60 | tiled sigmoid | 1 | warm | 1 | 1.6272 | 1 | 0 | 1.6272 |
| final | RTX 5080 | ship | 60 | tiled sigmoid | 0 | warm | 2 | 1.4046 | 2 | 0 | 1.0897 |
| final | RTX 5080 | ship | 60 | tiled sigmoid | 1 | fresh | 1 | 1.0527 | 1 | 0 | 1.0527 |
| final | RTX 5080 | ship | 60 | tiled sigmoid | 0 | fresh | 2 | 1.1792 | 2 | 0 | 1.1527 |
| final | RTX 5080 | fixed | 64 | tiled silu | 1 | cold | 1 | 0.9479 | 0 | 1 | 0.9479 |
| final | RTX 5080 | fixed | 64 | tiled silu | 0 | cold | 2 | 1.0598 | 1 | 0 | 1.0251 |
| final | RTX 5080 | fixed | 64 | tiled silu | 1 | warm | 1 | 1.1770 | 1 | 0 | 1.1770 |
| final | RTX 5080 | fixed | 64 | tiled silu | 0 | warm | 2 | 1.1870 | 2 | 0 | 1.0768 |
| final | RTX 5080 | fixed | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | fixed | 64 | tiled silu | 0 | fresh | 2 | 1.1228 | 2 | 0 | 1.0667 |
| final | RTX 5080 | uint | 64 | tiled silu | 1 | cold | 1 | 1.0022 | 0 | 0 | 1.0022 |
| final | RTX 5080 | uint | 64 | tiled silu | 0 | cold | 2 | 1.0704 | 1 | 0 | 1.0296 |
| final | RTX 5080 | uint | 64 | tiled silu | 1 | warm | 1 | 1.4294 | 1 | 0 | 1.4294 |
| final | RTX 5080 | uint | 64 | tiled silu | 0 | warm | 2 | 1.2787 | 2 | 0 | 1.0791 |
| final | RTX 5080 | uint | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | uint | 64 | tiled silu | 0 | fresh | 2 | 1.1291 | 2 | 0 | 1.0787 |
| final | RTX 5080 | row | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | row | 64 | tiled silu | 0 | cold | 2 | 1.0753 | 1 | 0 | 1.0259 |
| final | RTX 5080 | row | 64 | tiled silu | 1 | warm | 1 | 1.5394 | 1 | 0 | 1.5394 |
| final | RTX 5080 | row | 64 | tiled silu | 0 | warm | 2 | 1.3247 | 2 | 0 | 1.0822 |
| final | RTX 5080 | row | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | row | 64 | tiled silu | 0 | fresh | 2 | 1.1291 | 2 | 0 | 1.0787 |
| final | RTX 5080 | grid | 64 | tiled silu | 1 | cold | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | grid | 64 | tiled silu | 0 | cold | 2 | 1.0245 | 1 | 1 | 0.9868 |
| final | RTX 5080 | grid | 64 | tiled silu | 1 | warm | 1 | 1.4286 | 1 | 0 | 1.4286 |
| final | RTX 5080 | grid | 64 | tiled silu | 0 | warm | 2 | 1.3090 | 1 | 1 | 0.9662 |
| final | RTX 5080 | grid | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | grid | 64 | tiled silu | 0 | fresh | 2 | 1.1003 | 1 | 0 | 1.0000 |
| final | RTX 5080 | early | 64 | tiled silu | 1 | cold | 1 | 0.9718 | 0 | 1 | 0.9718 |
| final | RTX 5080 | early | 64 | tiled silu | 0 | cold | 2 | 1.0794 | 1 | 0 | 1.0339 |
| final | RTX 5080 | early | 64 | tiled silu | 1 | warm | 1 | 1.3570 | 1 | 0 | 1.3570 |
| final | RTX 5080 | early | 64 | tiled silu | 0 | warm | 2 | 1.4216 | 2 | 0 | 1.0862 |
| final | RTX 5080 | early | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | early | 64 | tiled silu | 0 | fresh | 2 | 1.1909 | 2 | 0 | 1.0909 |
| final | RTX 5080 | ship | 64 | tiled silu | 1 | cold | 1 | 1.0112 | 0 | 0 | 1.0112 |
| final | RTX 5080 | ship | 64 | tiled silu | 0 | cold | 2 | 1.0794 | 1 | 0 | 1.0341 |
| final | RTX 5080 | ship | 64 | tiled silu | 1 | warm | 1 | 1.3801 | 1 | 0 | 1.3801 |
| final | RTX 5080 | ship | 64 | tiled silu | 0 | warm | 2 | 1.4121 | 2 | 0 | 1.0819 |
| final | RTX 5080 | ship | 64 | tiled silu | 1 | fresh | 1 | 1.0000 | 0 | 0 | 1.0000 |
| final | RTX 5080 | ship | 64 | tiled silu | 0 | fresh | 2 | 1.1628 | 2 | 0 | 1.0909 |
