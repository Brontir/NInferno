# Ada follow-up to #2438

The same balance kit and paired nine-trial analysis as the original release.
The SHA-256 of kits/balance.tgz is
047cf2f2bb1531c631ee6571a1ce5c4ba3d793fe7c00701b791f1d48425d21b4.
All 1,806 byte comparisons passed across 1,050 shapes, 828 of them timed.
Neither production code nor the shape selection changed between runs.

| GPU | Long A → B, µs | Long ratio | Uniform | Partly clustered | Correlated | Min | ≥5% |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 4060 Ti | 33.174 → 30.481 | 1.0884× | 1.0396× | 1.1400× | 1.0878× | 1.0006× | 94/180 |
| RTX 4080 Super | 24.162 → 21.214 | 1.1391× | 1.0770× | 1.2452× | 1.1021× | 1.0000× | 158/216 |
| RTX 4090 | 20.518 → 17.831 | 1.1506× | 1.0877× | 1.2599× | 1.1115× | 1.0075× | 167/216 |

The 612 long cells reached 1.1279× combined, 419 ≥5%. No affected
median fell below parity. Across all 736 affected cells the ratio was
1.1257× and 519 reached 5%. The 4060 Ti takes the whole route in
56 cases, including 36 of the long shapes, due to the smaller SM count.
Among 92 unchanged controls including these 56, 26 cells dipped below
parity, none by more than 1%.

Projected ten-layer savings for widths 3 / 4, µs, on synthetic data.
Geometric means above and per-shape median savings below are for QSA
row attention and gated merge. No model or serving run is implied.

| GPU | B1 65,536 | B1 131,072 | B4 131,072 |
|---|---:|---:|---:|
| RTX 4060 Ti | 13.57 / 12.03 | 15.36 / 11.01 | 5.97 / 10.24 |
| RTX 4080 Super | 16.13 / 15.62 | 17.15 / 15.10 | 29.87 / 30.72 |
| RTX 4090 | 13.82 / 17.15 | 15.10 / 19.46 | 13.65 / 28.16 |

Run with Python 3.9+. A new GPU run needs CUDA and g++ on Linux.

```sh
python3 verify.py >recomputed.csv
diff -u cells.csv recomputed.csv
python3 analysis.py
mkdir rerun
tar -xzf kits/balance.tgz -C rerun
(cd rerun && bash run.sh 89 9 30293 >run.csv 2>test.log)
```
