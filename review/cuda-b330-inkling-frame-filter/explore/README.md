# Development sweeps

The initial kernels exchanged all samples and reused mutable buffers across timing intervals. These measurements only informed the occupancy and token-count limits and the choice of four samples per warp. The final version exchanges only the tail, and both screen and confirmation restore data before timing.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n26.cu && ./bench 302339 7 > n26.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n26-R41 | RTX 3080 | v39 | 72 | 10.3633 | 3.8467 | 2.159x | 67 | 3 | 0.857x |
| n26-R41 | RTX 3080 | v40 | 72 | 10.3793 | 3.8813 | 2.290x | 68 | 3 | 0.848x |
| n26-R41 | RTX 3080 | v41 | 72 | 10.3447 | 3.8687 | 2.058x | 66 | 6 | 0.657x |
| n26-R41 | RTX 3080 | v42 | 72 | 10.3707 | 4.0960 | 2.203x | 61 | 10 | 0.544x |
| n26-R41 | RTX 4060 Ti | v39 | 72 | 7.3240 | 3.4307 | 1.771x | 62 | 9 | 0.681x |
| n26-R41 | RTX 4060 Ti | v40 | 72 | 7.3300 | 3.3067 | 1.845x | 62 | 8 | 0.653x |
| n26-R41 | RTX 4060 Ti | v41 | 72 | 7.3167 | 4.0273 | 1.616x | 55 | 11 | 0.510x |
| n26-R41 | RTX 4060 Ti | v42 | 72 | 7.3327 | 4.3913 | 1.668x | 53 | 17 | 0.389x |
| n26-R41 | RTX 5090 | v39 | 72 | 40.4927 | 9.7893 | 3.481x | 72 | 0 | 1.129x |
| n26-R41 | RTX 5090 | v40 | 72 | 40.5340 | 10.0420 | 3.411x | 72 | 0 | 1.118x |
| n26-R41 | RTX 5090 | v41 | 72 | 40.5840 | 9.3833 | 3.689x | 71 | 0 | 1.048x |
| n26-R41 | RTX 5090 | v42 | 72 | 40.5627 | 9.4687 | 3.686x | 70 | 1 | 0.857x |
