# Development sweeps

Development tested retained-ring strips, per-sample warps and paired channels without the final wave cap. Overfull grids slowed down, especially on the 4060 Ti. The comparison against existing strips is fixed across all sweeps.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n08.cu && ./bench 355008 7 > n08.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n08-R12 | RTX 4060 Ti | w13 | 192 | 2.6369 | 2.2055 | 1.183x | 85 | 65 | 0.330x |
| n08-R12 | RTX 4060 Ti | w14 | 174 | 2.5994 | 2.0086 | 1.243x | 88 | 46 | 0.495x |
| n08-R12 | RTX 4060 Ti | w15 | 174 | 2.5994 | 2.0265 | 1.228x | 92 | 46 | 0.558x |
| n08-R12 | RTX 5080 | w13 | 192 | 2.6782 | 1.7329 | 1.527x | 116 | 15 | 0.595x |
| n08-R12 | RTX 5080 | w14 | 174 | 2.6782 | 1.7329 | 1.613x | 120 | 3 | 0.962x |
| n08-R12 | RTX 5080 | w15 | 174 | 2.6782 | 1.7329 | 1.512x | 123 | 1 | 0.999x |
| n08-R12 | RTX 5090 | w13 | 192 | 2.6782 | 1.7360 | 1.675x | 128 | 20 | 0.872x |
| n08-R12 | RTX 5090 | w14 | 174 | 2.5206 | 1.5705 | 1.770x | 123 | 21 | 0.959x |
| n08-R12 | RTX 5090 | w15 | 174 | 2.5151 | 1.7329 | 1.591x | 123 | 11 | 0.957x |
