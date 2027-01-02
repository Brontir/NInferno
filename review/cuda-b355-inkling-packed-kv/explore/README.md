# Development sweeps

The first sweep kept full frames in shared memory, varying the warp count from four through sixteen. The second sweep held strips in registers with lengths four, eight and sixteen. The last two lost ground on very short frames of two clients. The final implementation leaves all two- and three-client calls unchanged and limits strip length to four columns up to 32 tokens.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n28.cu && ./bench 355028 7 > n28.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n30.cu && ./bench 355030 7 > n30.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n28-R49 | RTX 3060 | w28 | 120 | 18.1728 | 8.3712 | 1.970x | 120 | 0 | 1.222x |
| n28-R49 | RTX 3060 | w29 | 120 | 18.1248 | 8.1920 | 2.069x | 120 | 0 | 1.353x |
| n28-R49 | RTX 3060 | w30 | 120 | 18.1760 | 10.1888 | 1.737x | 120 | 0 | 1.189x |
| n28-R49 | RTX 5080 | w28 | 120 | 10.6496 | 4.0960 | 2.333x | 110 | 0 | 1.000x |
| n28-R49 | RTX 5080 | w29 | 120 | 10.6496 | 4.0960 | 2.627x | 120 | 0 | 1.167x |
| n28-R49 | RTX 5080 | w30 | 120 | 10.6496 | 4.0960 | 2.421x | 120 | 0 | 1.180x |
| n28-R51 | RTX 4060 Ti | w28 | 120 | 12.6640 | 6.1360 | 1.918x | 120 | 0 | 1.235x |
| n28-R51 | RTX 4060 Ti | w29 | 120 | 12.5440 | 6.0160 | 1.997x | 120 | 0 | 1.235x |
| n28-R51 | RTX 4060 Ti | w30 | 120 | 12.5952 | 7.0616 | 1.714x | 120 | 0 | 1.096x |
| n28-R51 | RTX 4070 Ti | w28 | 120 | 11.7760 | 4.8128 | 2.452x | 120 | 0 | 1.269x |
| n28-R51 | RTX 4070 Ti | w29 | 120 | 11.8224 | 4.6080 | 2.530x | 120 | 0 | 1.433x |
| n28-R51 | RTX 4070 Ti | w30 | 120 | 11.8272 | 5.1120 | 2.277x | 120 | 0 | 1.344x |
| n28-R51 | RTX 5090 | w28 | 120 | 11.0240 | 4.3560 | 2.529x | 112 | 4 | 0.980x |
| n28-R51 | RTX 5090 | w29 | 120 | 11.0936 | 3.7072 | 2.920x | 120 | 0 | 1.210x |
| n28-R51 | RTX 5090 | w30 | 120 | 11.0512 | 3.6368 | 2.919x | 120 | 0 | 1.135x |
| n30-R53 | RTX 4060 Ti | w34 | 120 | 11.8400 | 5.2904 | 2.083x | 120 | 0 | 1.161x |
| n30-R53 | RTX 4060 Ti | w35 | 120 | 11.8016 | 4.3520 | 2.453x | 118 | 1 | 0.989x |
| n30-R53 | RTX 4060 Ti | w36 | 120 | 11.8464 | 4.6080 | 2.368x | 114 | 6 | 0.923x |
| n30-R53 | RTX 4070 Ti | w34 | 120 | 12.0216 | 4.6960 | 2.438x | 117 | 1 | 0.967x |
| n30-R53 | RTX 4070 Ti | w35 | 120 | 11.7760 | 3.9936 | 2.667x | 115 | 4 | 0.887x |
| n30-R53 | RTX 4070 Ti | w36 | 120 | 12.0576 | 4.3376 | 2.543x | 111 | 7 | 0.921x |
| n30-R53 | RTX 5080 | w34 | 120 | 10.4960 | 3.6864 | 2.650x | 118 | 0 | 1.000x |
| n30-R53 | RTX 5080 | w35 | 120 | 10.6496 | 3.2768 | 2.985x | 116 | 2 | 0.750x |
| n30-R53 | RTX 5080 | w36 | 120 | 10.4960 | 4.0960 | 2.644x | 111 | 8 | 0.636x |
