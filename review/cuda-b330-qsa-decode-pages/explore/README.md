# Development sweeps

The initial one-, two- and four-warp layouts run on all grids. arg records the product order that matched the baseline. This development-only diagnostic chooses a byte-exact order before timing. The submitted kernel fixes it at compile time. The previous one-step SM120 kernel won, and remains in use there. n14/n15 used a nominal batch-based grid. Their arg is the active flag.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n10.cu && ./bench 302323 7 > n10.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n14.cu && ./bench 302327 7 > n14.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n15.cu && ./bench 302328 9 > n15.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n10-R19 | RTX 3080 | v23 | 72 | 3.2677 | 3.1403 | 1.055x | 35 | 19 | 0.799x |
| n10-R19 | RTX 3080 | v24 | 72 | 3.2731 | 3.1520 | 1.168x | 58 | 2 | 0.974x |
| n10-R19 | RTX 3080 | v25 | 72 | 3.2683 | 3.1307 | 1.149x | 52 | 1 | 0.989x |
| n10-R19 | RTX 4060 Ti | v23 | 72 | 3.2597 | 2.8272 | 1.131x | 55 | 8 | 0.879x |
| n10-R19 | RTX 4060 Ti | v24 | 72 | 3.2736 | 2.6624 | 1.217x | 53 | 10 | 0.946x |
| n10-R19 | RTX 4060 Ti | v25 | 72 | 3.2741 | 2.5584 | 1.221x | 40 | 21 | 0.897x |
| n10-R19 | RTX 5080 | v23 | 72 | 1.9541 | 2.0885 | 0.843x | 0 | 60 | 0.392x |
| n10-R19 | RTX 5080 | v24 | 72 | 1.9520 | 2.2197 | 0.898x | 0 | 70 | 0.660x |
| n10-R19 | RTX 5080 | v25 | 72 | 1.9525 | 2.2213 | 0.908x | 0 | 72 | 0.794x |
| n10-R19 | RTX 5090 | v23 | 72 | 7.4032 | 7.6880 | 0.832x | 4 | 45 | 0.337x |
| n10-R19 | RTX 5090 | v24 | 72 | 7.3963 | 7.9904 | 0.885x | 0 | 70 | 0.586x |
| n10-R19 | RTX 5090 | v25 | 72 | 7.4213 | 8.3328 | 0.901x | 0 | 71 | 0.781x |
| n14-R23 | RTX 3060 | v24f control | 12 | 2.3867 | 2.3707 | 1.005x | 0 | 1 | 0.992x |
| n14-R23 | RTX 3060 | v24f | 52 | 9.5691 | 6.4000 | 1.230x | 47 | 0 | 1.032x |
| n14-R23 | RTX 3080 | v24f control | 20 | 2.5525 | 2.5472 | 1.004x | 0 | 3 | 0.999x |
| n14-R23 | RTX 3080 | v24f | 44 | 5.9509 | 4.8091 | 1.178x | 35 | 1 | 0.999x |
| n14-R23 | RTX 4060 Ti | v24f control | 12 | 2.0117 | 1.9947 | 1.002x | 0 | 2 | 0.983x |
| n14-R23 | RTX 4060 Ti | v24f | 52 | 6.1611 | 4.3691 | 1.309x | 50 | 0 | 1.028x |
| n14-R25 | RTX 3080 | v24f control | 20 | 2.5925 | 2.5728 | 1.004x | 0 | 1 | 1.000x |
| n14-R25 | RTX 3080 | v24f | 44 | 5.9995 | 4.8640 | 1.179x | 36 | 1 | 0.982x |
| n14-R25 | RTX 4060 Ti | v24f control | 12 | 1.9216 | 1.9173 | 1.000x | 0 | 4 | 0.985x |
| n14-R25 | RTX 4060 Ti | v24f | 52 | 6.0032 | 4.2155 | 1.321x | 50 | 0 | 1.029x |
| n15-R23 | RTX 3060 | v24f control | 6 | 2.3040 | 2.3168 | 1.000x | 0 | 2 | 1.000x |
| n15-R23 | RTX 3060 | v24f | 58 | 11.2811 | 10.5067 | 1.223x | 50 | 0 | 1.029x |
| n15-R23 | RTX 3080 | v24f control | 16 | 2.5552 | 2.5504 | 1.002x | 0 | 4 | 0.997x |
| n15-R23 | RTX 3080 | v24f | 48 | 6.9227 | 5.1616 | 1.191x | 42 | 0 | 1.009x |
| n15-R23 | RTX 4060 Ti | v24f control | 10 | 1.9456 | 1.9285 | 1.003x | 0 | 1 | 0.983x |
| n15-R23 | RTX 4060 Ti | v24f | 54 | 7.3045 | 5.2224 | 1.309x | 51 | 2 | 0.907x |
| n15-R25 | RTX 3080 | v24f control | 16 | 2.5691 | 2.5691 | 1.004x | 0 | 3 | 0.998x |
| n15-R25 | RTX 3080 | v24f | 48 | 7.1803 | 5.1933 | 1.199x | 44 | 0 | 1.007x |
| n15-R25 | RTX 4060 Ti | v24f control | 10 | 1.8768 | 1.8768 | 1.002x | 0 | 2 | 0.997x |
| n15-R25 | RTX 4060 Ti | v24f | 54 | 7.0517 | 5.0115 | 1.320x | 52 | 2 | 0.911x |
