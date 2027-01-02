# Development sweeps

Four, eight and sixteen time rows per block were compared. The initial sweep was discarded because the test did not restore ring state before switching configurations. The independent restored rerun here informed the choice of four rows. The larger tiles lost on some short inputs.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n34.cu && ./bench 302347 7 > n34.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n34-R50 | RTX 3080 | v43s16 | 56 | 33.9627 | 19.1147 | 1.513x | 42 | 7 | 0.937x |
| n34-R50 | RTX 3080 | v43s4 | 56 | 34.0480 | 16.8107 | 1.716x | 56 | 0 | 1.115x |
| n34-R50 | RTX 3080 | v43s8 | 56 | 33.9627 | 17.3227 | 1.688x | 56 | 0 | 1.058x |
| n34-R50 | RTX 4060 Ti | v43s16 | 56 | 23.2960 | 18.7733 | 1.161x | 32 | 13 | 0.793x |
| n34-R50 | RTX 4060 Ti | v43s4 | 56 | 23.3813 | 17.7493 | 1.300x | 49 | 0 | 1.030x |
| n34-R50 | RTX 4060 Ti | v43s8 | 56 | 23.3813 | 17.4080 | 1.296x | 45 | 0 | 1.000x |
| n34-R50 | RTX 5080 | v43s16 | 56 | 21.1760 | 12.7147 | 1.479x | 44 | 9 | 0.830x |
| n34-R50 | RTX 5080 | v43s4 | 56 | 20.9040 | 11.2533 | 1.791x | 56 | 0 | 1.093x |
| n34-R50 | RTX 5080 | v43s8 | 56 | 21.0640 | 11.5200 | 1.743x | 56 | 0 | 1.055x |
| n34-R50 | RTX 5090 | v43s16 | 56 | 16.8107 | 9.5573 | 1.710x | 44 | 9 | 0.793x |
| n34-R50 | RTX 5090 | v43s4 | 56 | 16.7253 | 7.1627 | 2.231x | 56 | 0 | 1.250x |
| n34-R50 | RTX 5090 | v43s8 | 56 | 16.7227 | 7.5040 | 2.102x | 56 | 0 | 1.090x |
