# Development sweeps

n51 compared four alternatives on every launch shape. v75 reverses query tiles per request, v76 interleaves requests across reversed tiles, v77 reads Q without shared staging and v78 alternates long and short tiles. Some schedules regressed on narrow and sliding grids. n52 and n53 exercised the interleaved-request schedule v76 on multi-wave full attention only. Four concurrent requests on RTX 3080 repeatedly measured about 4% slower. On RTX 3060 the worst ratio was 0.850x. The final patch instead uses v75 for a single request only. n55 repeats the first width set with a new seed, n56 uses a new confirmation grid and new histories. All unchanged routes are excluded from target aggregates.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n51.cu && ./bench 302364 7 > n51.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n52.cu && ./bench 302365 7 > n52.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n53.cu && ./bench 302366 9 > n53.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n51-R89 | RTX 3060 | v75 | 93 | 190.8053 | 186.3573 | 1.036x | 26 | 22 | 0.980x |
| n51-R89 | RTX 3060 | v76 | 93 | 191.1200 | 189.0773 | 1.035x | 22 | 22 | 0.972x |
| n51-R89 | RTX 3060 | v77 | 93 | 190.9760 | 185.5147 | 1.028x | 6 | 2 | 1.000x |
| n51-R89 | RTX 3060 | v78 | 93 | 191.3120 | 184.6613 | 1.056x | 44 | 8 | 0.979x |
| n51-R89 | RTX 3080 | v75 | 93 | 67.5787 | 63.8293 | 1.044x | 35 | 27 | 0.971x |
| n51-R89 | RTX 3080 | v76 | 93 | 67.4133 | 64.1547 | 1.047x | 38 | 28 | 0.971x |
| n51-R89 | RTX 3080 | v77 | 93 | 67.4133 | 65.7067 | 1.021x | 1 | 13 | 0.985x |
| n51-R89 | RTX 3080 | v78 | 93 | 67.4133 | 64.1707 | 1.053x | 37 | 31 | 0.957x |
| n51-R89 | RTX 4060 Ti | v75 | 93 | 74.4107 | 70.6240 | 1.032x | 28 | 21 | 0.980x |
| n51-R89 | RTX 4060 Ti | v76 | 93 | 74.4107 | 71.6800 | 1.034x | 22 | 23 | 0.983x |
| n51-R89 | RTX 4060 Ti | v77 | 93 | 74.4107 | 72.2987 | 1.024x | 5 | 6 | 0.985x |
| n51-R89 | RTX 4060 Ti | v78 | 93 | 74.4000 | 67.8613 | 1.066x | 60 | 16 | 0.962x |
| n51-R89 | RTX 5090 | v75 | 93 | 31.6853 | 29.2480 | 1.108x | 46 | 25 | 0.968x |
| n51-R89 | RTX 5090 | v76 | 93 | 31.6640 | 29.2213 | 1.108x | 48 | 31 | 0.966x |
| n51-R89 | RTX 5090 | v77 | 93 | 31.6480 | 31.3013 | 1.017x | 6 | 9 | 0.974x |
| n51-R89 | RTX 5090 | v78 | 93 | 31.6427 | 31.3013 | 1.065x | 40 | 35 | 0.943x |
| n51-R90 | RTX 3070 | v75 | 93 | 97.7707 | 93.5253 | 1.045x | 34 | 30 | 0.971x |
| n51-R90 | RTX 3070 | v76 | 93 | 97.6213 | 93.4613 | 1.042x | 33 | 25 | 0.946x |
| n51-R90 | RTX 3070 | v77 | 93 | 98.0853 | 94.5493 | 1.026x | 6 | 8 | 0.985x |
| n51-R90 | RTX 3070 | v78 | 93 | 98.0800 | 90.9653 | 1.060x | 49 | 20 | 0.948x |
| n51-R90 | RTX 3090 | v75 | 93 | 60.5867 | 60.0747 | 1.058x | 39 | 28 | 0.958x |
| n51-R90 | RTX 3090 | v76 | 93 | 60.5280 | 60.0747 | 1.058x | 39 | 28 | 0.952x |
| n51-R90 | RTX 3090 | v77 | 93 | 60.7307 | 59.3760 | 1.021x | 4 | 15 | 0.984x |
| n51-R90 | RTX 3090 | v78 | 93 | 60.5653 | 57.3440 | 1.057x | 42 | 25 | 0.918x |
| n51-R90 | RTX 4070 Ti | v75 | 93 | 50.0053 | 47.9573 | 1.051x | 33 | 16 | 0.976x |
| n51-R90 | RTX 4070 Ti | v76 | 93 | 50.1760 | 48.1280 | 1.052x | 37 | 12 | 0.980x |
| n51-R90 | RTX 4070 Ti | v77 | 93 | 50.1760 | 49.3227 | 1.022x | 5 | 9 | 0.981x |
| n51-R90 | RTX 4070 Ti | v78 | 93 | 50.0053 | 49.1520 | 1.062x | 48 | 17 | 0.938x |
| n52-R92 | RTX 3080 | v76f control | 24 | 33.7067 | 33.7493 | 0.999x | 0 | 10 | 0.989x |
| n52-R92 | RTX 3080 | v76f | 68 | 247.3787 | 239.4453 | 1.106x | 56 | 4 | 0.960x |
| n52-R92 | RTX 4060 Ti | v76f control | 18 | 26.0133 | 26.0227 | 1.000x | 0 | 6 | 0.996x |
| n52-R92 | RTX 4060 Ti | v76f | 74 | 264.8507 | 255.5387 | 1.049x | 31 | 12 | 0.969x |
| n52-R92 | RTX 5080 | v76f control | 30 | 23.6840 | 23.6827 | 1.000x | 0 | 16 | 0.991x |
| n52-R92 | RTX 5080 | v76f | 62 | 172.4107 | 136.1760 | 1.285x | 62 | 0 | 1.158x |
| n52-R93 | RTX 3060 | v76f control | 14 | 41.6653 | 41.6427 | 0.999x | 0 | 8 | 0.984x |
| n52-R93 | RTX 3060 | v76f | 78 | 435.4560 | 408.3200 | 1.032x | 33 | 21 | 0.852x |
| n52-R93 | RTX 4060 Ti | v76f control | 18 | 26.6240 | 26.6213 | 1.000x | 0 | 2 | 0.998x |
| n52-R93 | RTX 4060 Ti | v76f | 74 | 271.7013 | 263.6800 | 1.049x | 30 | 11 | 0.965x |
| n52-R93 | RTX 5080 | v76f control | 30 | 24.0667 | 24.0840 | 1.000x | 0 | 15 | 0.985x |
| n52-R93 | RTX 5080 | v76f | 62 | 172.2160 | 135.4720 | 1.283x | 62 | 0 | 1.139x |
| n52-R93 | RTX 5090 | v76f control | 44 | 26.9173 | 27.0427 | 0.999x | 0 | 26 | 0.980x |
| n52-R93 | RTX 5090 | v76f | 48 | 141.0347 | 106.3840 | 1.340x | 48 | 0 | 1.191x |
| n53-R92 | RTX 3080 | v76f control | 24 | 43.9040 | 43.9880 | 0.999x | 0 | 9 | 0.992x |
| n53-R92 | RTX 3080 | v76f | 68 | 309.6053 | 297.1067 | 1.091x | 53 | 8 | 0.956x |
| n53-R92 | RTX 4060 Ti | v76f control | 14 | 31.6427 | 31.6160 | 1.000x | 0 | 3 | 0.998x |
| n53-R92 | RTX 4060 Ti | v76f | 78 | 307.2293 | 296.1387 | 1.044x | 23 | 6 | 0.990x |
| n53-R92 | RTX 5080 | v76f control | 28 | 30.1840 | 30.0613 | 0.998x | 0 | 16 | 0.975x |
| n53-R92 | RTX 5080 | v76f | 64 | 208.3147 | 168.1573 | 1.254x | 64 | 0 | 1.143x |
| n53-R93 | RTX 3060 | v76f control | 14 | 51.9333 | 51.9600 | 0.999x | 0 | 8 | 0.992x |
| n53-R93 | RTX 3060 | v76f | 78 | 506.0880 | 493.4720 | 1.028x | 27 | 19 | 0.850x |
| n53-R93 | RTX 4060 Ti | v76f control | 14 | 34.4280 | 34.3893 | 1.001x | 0 | 2 | 0.998x |
| n53-R93 | RTX 4060 Ti | v76f | 78 | 311.2960 | 299.9467 | 1.044x | 23 | 6 | 0.987x |
| n53-R93 | RTX 5080 | v76f control | 28 | 30.5680 | 30.6347 | 1.001x | 0 | 7 | 0.991x |
| n53-R93 | RTX 5080 | v76f | 64 | 207.2027 | 167.9440 | 1.251x | 64 | 0 | 1.118x |
| n53-R93 | RTX 5090 | v76f control | 44 | 36.6427 | 36.5093 | 1.000x | 0 | 22 | 0.987x |
| n53-R93 | RTX 5090 | v76f | 48 | 166.6480 | 121.6000 | 1.319x | 48 | 0 | 1.170x |
