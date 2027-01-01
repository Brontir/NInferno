### #2475 device-link fix and fresh measurements

The six mixed kernels now each declare one local shared object. The first two 8-byte aligned fields hold the Gate and Up tables. A small decoder adapter passes the matching pointer through the existing run to the pair decoder. The unchanged FP32 reduction scratch is the third field. The independent single-codec paths keep their decoder-local lookup tables.

Windows nvcc 13.4.59 did not reproduce the original 0xf500 failure under 13.4.92. It did charge the same 0x7500 to all six mixed kernels in the pre-change SM86 device link. The patched standalone SM86 and SM89 device links and the combined SM86 device link of the six affected production translation units all reported exactly the following mixed shared sizes.

| Gate paired with IQ2_XS Up | Direct | Relocated |
|---|---:|---:|
| IQ2_XXS | 0x4100 | 0x4100 |
| IQ1_S | 0x5500 | 0x5500 |
| IQ1_M | 0x7500 | 0x7500 |

The 82 other kernels in the IQ2_XXS translation unit retained their instruction words. All six patched V entries in the xxs timing object matched the production instructions on SM86 RDC and SM120a full, with no spills. Total mixed text was unchanged in size on SM86 and grew by 1,152 bytes on SM120a. The latter uses a further 1,024 shared bytes per CTA, maximum 30,976.

#### New seed on the same real Qwen4 35B-A3B weight ranges

T3 and T4 are scatter activation cases in µs. B means two independent launches on the prior split route (#2471). V means one joined launch after the build fix. Ratios summarize 13 widths and five routing distributions per gate and board. The last column also challenges V with the alternative D or E split within each cell.

| Gate | Device | T3 B → V | T4 B → V | B/V | Faster split/V |
|---|---|---:|---:|---:|---:|
| IQ2_XXS | RTX 3090 | 41.06 → 34.56 | 51.77 → 44.29 | 1.210× | 1.200× |
| IQ2_XXS | RTX 4080S | 31.43 → 28.59 | 38.27 → 35.36 | 1.171× | 1.161× |
| IQ2_XXS | RTX 5080 | 28.13 → 26.38 | 34.97 → 32.67 | 1.166× | 1.138× |
| IQ1_M | RTX 3090 | 54.68 → 34.66 | 69.06 → 43.90 | 1.577× | 1.249× |
| IQ1_M | RTX 4080S | 42.53 → 27.68 | 53.42 → 34.42 | 1.568× | 1.223× |
| IQ1_M | RTX 5080 | 37.03 → 25.41 | 45.72 → 31.63 | 1.531× | 1.282× |
| IQ1_S | RTX 3090 | 50.28 → 33.79 | 63.36 → 42.69 | 1.506× | 1.214× |
| IQ1_S | RTX 4080S | 38.53 → 27.23 | 48.45 → 33.79 | 1.487× | 1.181× |
| IQ1_S | RTX 5080 | 35.81 → 24.01 | 44.17 → 29.98 | 1.544× | 1.263× |

585/585 cells ≥1.05× vs B (minimum 1.057×). Against the faster split control 567/585 reached 1.05× (minimum 1.026×). The maximum difference between median ABBA and BAAB ratios for the B/V comparison was 5.8%. All 16,902 byte comparisons passed, including the BF16 intermediate audit. Activations and routes are generated. This is a regression check for the original finding. The ratios compare V against B within each run. They cannot establish a direct before-and-after V timing for the compiler that failed to link the previous version.
