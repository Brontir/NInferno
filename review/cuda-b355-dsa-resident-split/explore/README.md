# Development sweeps

n14 uses SM80+ only. It compared a streaming selector, score residency, warp-aggregated voting and bank striping. The final experimental variant w21 (bank striping) failed with a mismatch at 2122/4096 on the 3060, 3080 and 4070 Ti. The partial CSVs are provided for diagnosis only. The bank-striped variant was discarded. n21 and n22 tested the three-digit resident version on all architectures. The final runs guard for native reduction support after losses on SM75. Neither earlier attempt counts toward the final aggregate.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n14.cu && ./bench 355014 7 > n14.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n21.cu && ./bench 355021 7 > n21.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n22.cu && ./bench 355022 9 > n22.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n14-R21 | RTX 5080 | w18 | 128 | 13.0190 | 9.9440 | 1.269x | 93 | 20 | 0.821x |
| n14-R21 | RTX 5080 | w19 | 128 | 13.0220 | 10.4650 | 1.201x | 96 | 32 | 0.589x |
| n14-R21 | RTX 5080 | w20 | 128 | 13.0250 | 14.5110 | 0.892x | 36 | 73 | 0.398x |
| n14-R21 | RTX 5080 | w21 | 128 | 13.0160 | 10.9350 | 1.156x | 96 | 32 | 0.532x |
| n14-R21 | RTX 5090 | w18 | 128 | 12.2480 | 9.6060 | 1.225x | 87 | 34 | 0.785x |
| n14-R21 | RTX 5090 | w19 | 128 | 12.2440 | 10.2120 | 1.154x | 96 | 32 | 0.564x |
| n14-R21 | RTX 5090 | w20 | 128 | 12.2140 | 13.9680 | 0.862x | 33 | 87 | 0.387x |
| n14-R21 | RTX 5090 | w21 | 128 | 12.2240 | 10.5930 | 1.113x | 96 | 32 | 0.517x |
| n21-R38 | RTX 2080 Ti | w19f | 112 | 29.3140 | 27.2800 | 1.162x | 63 | 37 | 0.702x |
| n21-R38 | RTX 3080 | w19f | 112 | 16.6400 | 10.2610 | 1.593x | 96 | 3 | 0.997x |
| n21-R38 | RTX 4060 Ti | w19f | 96 | 12.0200 | 7.2880 | 1.588x | 80 | 8 | 0.996x |
| n21-R38 | RTX 5080 | w19f | 112 | 16.2480 | 11.7210 | 1.360x | 96 | 8 | 0.994x |
| n21-R38 | RTX 5090 | w19f | 112 | 12.8630 | 8.9170 | 1.412x | 96 | 7 | 0.999x |
| n22-R38 | RTX 2080 Ti | w19f | 112 | 29.2560 | 27.1240 | 1.156x | 61 | 37 | 0.719x |
| n22-R38 | RTX 3080 | w19f | 112 | 17.1010 | 10.3490 | 1.587x | 96 | 5 | 0.997x |
| n22-R38 | RTX 4060 Ti | w19f | 96 | 12.1530 | 7.3720 | 1.577x | 80 | 4 | 0.998x |
| n22-R38 | RTX 5080 | w19f | 112 | 16.2460 | 11.7740 | 1.349x | 96 | 2 | 0.999x |
| n22-R38 | RTX 5090 | w19f | 112 | 12.9160 | 8.9060 | 1.406x | 96 | 11 | 0.995x |
