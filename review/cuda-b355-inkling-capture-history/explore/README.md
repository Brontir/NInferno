# Development sweeps

n25 compared 4-sample tiles of 256 and 128 channels with an 8-sample tile of 128 channels. A conservative 2048-token limit keeps longer memory-bound spans on the original path. The earlier exploration includes those spans and uses padded slots.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n25.cu && ./bench 355025 7 > n25.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n25-R44 | RTX 2080 Ti | w25 | 104 | 18.5660 | 8.3340 | 1.969x | 104 | 0 | 1.054x |
| n25-R44 | RTX 2080 Ti | w26 | 104 | 18.5413 | 7.9167 | 2.039x | 104 | 0 | 1.059x |
| n25-R44 | RTX 2080 Ti | w27 | 104 | 18.5627 | 7.9580 | 2.002x | 104 | 0 | 1.076x |
| n25-R44 | RTX 4060 Ti | w25 | 104 | 10.6453 | 5.8880 | 1.689x | 96 | 0 | 1.011x |
| n25-R44 | RTX 4060 Ti | w26 | 104 | 10.6453 | 5.7600 | 1.739x | 96 | 0 | 1.009x |
| n25-R44 | RTX 4060 Ti | w27 | 104 | 10.6453 | 5.3760 | 1.896x | 96 | 0 | 1.010x |
| n25-R44 | RTX 5080 | w25 | 104 | 7.8560 | 3.2893 | 2.048x | 104 | 0 | 1.059x |
| n25-R44 | RTX 5080 | w26 | 104 | 7.8867 | 3.2200 | 2.096x | 104 | 0 | 1.086x |
| n25-R44 | RTX 5080 | w27 | 104 | 7.9087 | 2.9013 | 2.149x | 104 | 0 | 1.309x |
| n25-R44 | RTX 5090 | w25 | 104 | 74.5793 | 23.7227 | 2.514x | 104 | 0 | 1.126x |
| n25-R44 | RTX 5090 | w26 | 104 | 74.5573 | 22.1427 | 2.612x | 104 | 0 | 1.131x |
| n25-R44 | RTX 5090 | w27 | 104 | 74.5800 | 23.3380 | 2.530x | 104 | 0 | 1.395x |
