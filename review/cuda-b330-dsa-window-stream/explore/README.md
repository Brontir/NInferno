# Development sweeps

n25 compared a full three-digit stream, a 16-stripe register cache, compaction after the first digit and replicated leading bins. n27 and n28 added early termination with no limit above 8192. The tied-history regression at 26588 positions in n28 led to the sixteen-stripe limit, retested at the same width as a fallback in both final sweeps.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n25.cu && ./bench 302338 7 > n25.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n27.cu && ./bench 302340 7 > n27.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n28.cu && ./bench 302341 9 > n28.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n25-R39 | RTX 3080 | v35 | 60 | 25.3013 | 19.9147 | 1.215x | 60 | 0 | 1.056x |
| n25-R39 | RTX 3080 | v36 | 56 | 23.4987 | 20.2773 | 1.226x | 52 | 0 | 1.018x |
| n25-R39 | RTX 3080 | v37 | 60 | 25.3013 | 19.6480 | 1.235x | 60 | 0 | 1.095x |
| n25-R39 | RTX 3080 | v38 | 60 | 25.2907 | 20.2560 | 1.188x | 59 | 1 | 0.995x |
| n25-R39 | RTX 4060 Ti | v35 | 72 | 29.4507 | 23.5200 | 1.260x | 72 | 0 | 1.149x |
| n25-R39 | RTX 4060 Ti | v36 | 60 | 23.4870 | 21.2480 | 1.323x | 60 | 0 | 1.071x |
| n25-R39 | RTX 4060 Ti | v37 | 72 | 29.4713 | 23.4123 | 1.292x | 72 | 0 | 1.174x |
| n25-R39 | RTX 4060 Ti | v38 | 72 | 29.4800 | 24.8427 | 1.214x | 72 | 0 | 1.083x |
| n25-R39 | RTX 5070 Ti | v35 | 60 | 36.9590 | 26.4420 | 1.335x | 60 | 0 | 1.157x |
| n25-R39 | RTX 5070 Ti | v36 | 56 | 35.8610 | 28.3123 | 1.306x | 56 | 0 | 1.102x |
| n25-R39 | RTX 5070 Ti | v37 | 60 | 36.9517 | 27.0287 | 1.310x | 60 | 0 | 1.202x |
| n25-R39 | RTX 5070 Ti | v38 | 60 | 36.9557 | 27.1577 | 1.296x | 60 | 0 | 1.129x |
| n25-R39 | RTX 5080 | v35 | 60 | 17.2303 | 12.4520 | 1.322x | 60 | 0 | 1.144x |
| n25-R39 | RTX 5080 | v36 | 56 | 16.6440 | 13.2573 | 1.305x | 56 | 0 | 1.108x |
| n25-R39 | RTX 5080 | v37 | 60 | 17.2250 | 12.7210 | 1.297x | 60 | 0 | 1.187x |
| n25-R39 | RTX 5080 | v38 | 60 | 17.2250 | 12.7487 | 1.285x | 60 | 0 | 1.124x |
| n27-R43 | RTX 3080 | v35f control | 28 | 15.7013 | 15.7013 | 1.000x | 0 | 6 | 0.996x |
| n27-R43 | RTX 3080 | v35f | 105 | 154.2827 | 154.2827 | 1.095x | 58 | 15 | 0.988x |
| n27-R43 | RTX 4060 Ti | v35f control | 32 | 10.6633 | 10.6653 | 1.001x | 0 | 9 | 0.998x |
| n27-R43 | RTX 4060 Ti | v35f | 125 | 57.3440 | 45.1733 | 1.263x | 125 | 0 | 1.129x |
| n28-R43 | RTX 3080 | v35f control | 18 | 34.7093 | 34.6667 | 1.000x | 0 | 5 | 0.997x |
| n28-R43 | RTX 3080 | v35f | 130 | 104.4480 | 86.1867 | 1.140x | 93 | 21 | 0.914x |
| n28-R43 | RTX 4060 Ti | v35f control | 19 | 7.3800 | 7.3387 | 1.000x | 0 | 9 | 0.996x |
| n28-R43 | RTX 4060 Ti | v35f | 135 | 64.8533 | 49.8347 | 1.274x | 135 | 0 | 1.088x |
