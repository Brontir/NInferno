# Development sweeps

A fresh fixed-permutation kernel was timed after the original permutation failed bit comparisons. n18 tested 257 and 2048 selection slots without a width guard. The submitted version uses a template argument on the existing kernel and retains the existing fallback below 512 slots. Repeat GPU sweeps appear separately here.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n18.cu && ./bench 302331 7 > n18.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n18-R25 | RTX 3080 | v26 | 90 | 66.5890 | 37.5580 | 1.638x | 83 | 1 | 0.990x |
| n18-R25 | RTX 4060 Ti | v26 | 90 | 74.3390 | 38.9030 | 1.669x | 90 | 0 | 1.079x |
| n18-R27 | RTX 3060 | v26 | 90 | 106.4310 | 67.1650 | 1.686x | 90 | 0 | 1.071x |
| n18-R27 | RTX 3080 | v26 | 90 | 63.8080 | 35.3590 | 1.646x | 82 | 1 | 0.994x |
| n18-R27 | RTX 4070 Ti | v26 | 90 | 39.9360 | 23.8400 | 1.624x | 82 | 5 | 0.952x |
| n18-R27 | RTX 5090 | v26 | 90 | 16.8780 | 10.5000 | 1.668x | 88 | 0 | 1.020x |
