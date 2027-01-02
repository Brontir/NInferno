# Development sweeps

The original resident kernel tried both 768 and 384 threads including one-query calls and narrow rows. Large state counts and one-query performance depended heavily on occupancy. We kept the smaller CTA for long multi-query grids only.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n09.cu && ./bench 355009 7 > n09.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n09-R13 | RTX 3060 | w16 | 81 | 30.1265 | 28.0290 | 1.261x | 68 | 9 | 0.908x |
| n09-R13 | RTX 3060 | w17 | 81 | 30.1280 | 26.4533 | 1.285x | 68 | 9 | 0.919x |
| n09-R13 | RTX 3080 | w16 | 81 | 26.0389 | 20.0672 | 1.222x | 65 | 16 | 0.604x |
| n09-R13 | RTX 3080 | w17 | 81 | 26.0312 | 19.6864 | 1.241x | 64 | 16 | 0.594x |
| n09-R13 | RTX 4060 Ti | w16 | 81 | 19.2777 | 15.6450 | 1.262x | 69 | 11 | 0.900x |
| n09-R13 | RTX 4060 Ti | w17 | 81 | 19.2808 | 15.8232 | 1.281x | 68 | 11 | 0.877x |
| n09-R13 | RTX 5080 | w16 | 81 | 25.8941 | 18.2304 | 1.202x | 63 | 16 | 0.607x |
| n09-R13 | RTX 5080 | w17 | 81 | 25.8941 | 18.5632 | 1.200x | 63 | 16 | 0.597x |
| n09-R13 | RTX 5090 | w16 | 81 | 14.5344 | 12.4704 | 1.135x | 55 | 23 | 0.484x |
| n09-R13 | RTX 5090 | w17 | 81 | 14.5024 | 12.8640 | 1.127x | 54 | 23 | 0.479x |
