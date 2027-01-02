# Development sweeps

n05 used packed counters with no replicas through 8192 pools. n06 coalesced votes by warp. n09 tested two and four bank replicas through 4096. n11 and n12 measured the four-replica kernel with a lower grid limit. Identical scores, sparse buckets or ragged grids made several of these preliminary versions slower.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n05.cu && ./bench 302318 7 > n05.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n06.cu && ./bench 302319 7 > n06.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n09.cu && ./bench 302322 7 > n09.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n11.cu && ./bench 302324 7 > n11.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n12.cu && ./bench 302325 9 > n12.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n05-R8 | RTX 3080 | v7 | 90 | 8.9600 | 10.4000 | 0.906x | 38 | 51 | 0.354x |
| n05-R8 | RTX 3080 | v8 | 90 | 8.9880 | 10.2720 | 0.921x | 37 | 46 | 0.349x |
| n05-R8 | RTX 3080 | v9 | 90 | 8.9860 | 9.8220 | 0.951x | 44 | 40 | 0.359x |
| n05-R8 | RTX 4060 Ti | v7 | 90 | 11.9970 | 11.7440 | 0.973x | 44 | 44 | 0.361x |
| n05-R8 | RTX 4060 Ti | v8 | 90 | 12.0000 | 11.7760 | 0.983x | 45 | 44 | 0.360x |
| n05-R8 | RTX 4060 Ti | v9 | 90 | 12.0000 | 11.4240 | 0.983x | 47 | 37 | 0.359x |
| n05-R8 | RTX 5080 | v7 | 90 | 5.4460 | 6.2170 | 0.860x | 32 | 54 | 0.323x |
| n05-R8 | RTX 5080 | v8 | 90 | 5.4730 | 6.3580 | 0.820x | 25 | 61 | 0.325x |
| n05-R8 | RTX 5080 | v9 | 90 | 5.5500 | 5.4480 | 0.971x | 47 | 37 | 0.349x |
| n05-R8 | RTX 5090 | v7 | 90 | 3.5240 | 5.0710 | 0.748x | 14 | 75 | 0.281x |
| n05-R8 | RTX 5090 | v8 | 90 | 3.5200 | 5.3890 | 0.719x | 12 | 77 | 0.312x |
| n05-R8 | RTX 5090 | v9 | 90 | 3.5220 | 4.2920 | 0.871x | 25 | 58 | 0.332x |
| n06-R11 | RTX 3060 | v10 | 42 | 14.5470 | 16.1910 | 1.027x | 19 | 20 | 0.648x |
| n06-R11 | RTX 3060 | v11 | 84 | 17.9640 | 18.7780 | 1.005x | 38 | 40 | 0.619x |
| n06-R11 | RTX 3060 | v12 | 84 | 17.9820 | 18.8700 | 1.001x | 41 | 40 | 0.619x |
| n06-R11 | RTX 3080 | v10 | 42 | 14.9030 | 16.9280 | 1.017x | 19 | 21 | 0.658x |
| n06-R11 | RTX 3080 | v11 | 84 | 19.8720 | 19.3600 | 0.995x | 35 | 42 | 0.629x |
| n06-R11 | RTX 3080 | v12 | 84 | 19.9280 | 19.4520 | 0.998x | 41 | 40 | 0.630x |
| n06-R11 | RTX 4060 Ti | v10 | 42 | 10.7500 | 11.9990 | 1.018x | 19 | 21 | 0.651x |
| n06-R11 | RTX 4060 Ti | v11 | 84 | 13.3420 | 13.6930 | 0.987x | 37 | 42 | 0.576x |
| n06-R11 | RTX 4060 Ti | v12 | 84 | 13.3760 | 13.6930 | 0.988x | 38 | 40 | 0.577x |
| n06-R11 | RTX 5080 | v10 | 42 | 9.1580 | 10.5200 | 1.003x | 18 | 22 | 0.602x |
| n06-R11 | RTX 5080 | v11 | 84 | 10.9620 | 10.4650 | 1.054x | 41 | 37 | 0.571x |
| n06-R11 | RTX 5080 | v12 | 84 | 10.9630 | 10.8980 | 1.001x | 29 | 49 | 0.569x |
| n06-R11 | RTX 5090 | v10 | 42 | 42.1060 | 48.8370 | 0.990x | 17 | 23 | 0.583x |
| n06-R11 | RTX 5090 | v11 | 84 | 50.6110 | 48.5420 | 1.040x | 42 | 39 | 0.552x |
| n06-R11 | RTX 5090 | v12 | 84 | 50.8160 | 50.4150 | 0.982x | 25 | 50 | 0.556x |
| n09-R17 | RTX 3080 | v20 | 42 | 19.3860 | 15.4780 | 1.322x | 35 | 4 | 0.890x |
| n09-R17 | RTX 3080 | v21 | 42 | 19.4010 | 15.3810 | 1.307x | 42 | 0 | 1.140x |
| n09-R17 | RTX 3080 | v22 | 42 | 19.3910 | 16.0000 | 1.247x | 42 | 0 | 1.084x |
| n09-R17 | RTX 4060 Ti | v20 | 42 | 13.0240 | 10.3040 | 1.340x | 35 | 4 | 0.886x |
| n09-R17 | RTX 4060 Ti | v21 | 42 | 13.1500 | 10.5600 | 1.327x | 42 | 0 | 1.163x |
| n09-R17 | RTX 4060 Ti | v22 | 42 | 13.0500 | 11.0080 | 1.263x | 42 | 0 | 1.073x |
| n09-R17 | RTX 5080 | v20 | 42 | 11.5990 | 8.5370 | 1.390x | 34 | 4 | 0.890x |
| n09-R17 | RTX 5080 | v21 | 42 | 11.5900 | 8.6070 | 1.413x | 42 | 0 | 1.214x |
| n09-R17 | RTX 5080 | v22 | 42 | 11.5940 | 9.6780 | 1.236x | 42 | 0 | 1.075x |
| n11-R20 | RTX 3080 | v21f control | 24 | 17.5950 | 17.5900 | 1.000x | 0 | 8 | 0.996x |
| n11-R20 | RTX 3080 | v21f | 84 | 19.1590 | 15.2320 | 1.258x | 80 | 2 | 0.941x |
| n11-R20 | RTX 4060 Ti | v21f control | 24 | 12.1920 | 12.1920 | 0.999x | 0 | 8 | 0.994x |
| n11-R20 | RTX 4060 Ti | v21f | 84 | 13.2480 | 10.5920 | 1.271x | 81 | 2 | 0.908x |
| n11-R20 | RTX 5080 | v21f control | 24 | 10.0630 | 10.0510 | 1.000x | 0 | 14 | 0.995x |
| n11-R20 | RTX 5080 | v21f | 84 | 10.9470 | 9.5070 | 1.207x | 66 | 6 | 0.954x |
| n11-R20 | RTX 5090 | v21f control | 24 | 10.4480 | 10.3860 | 1.000x | 0 | 11 | 0.992x |
| n11-R20 | RTX 5090 | v21f | 84 | 11.4250 | 9.8000 | 1.205x | 68 | 4 | 0.965x |
| n12-R20 | RTX 3080 | v21f control | 24 | 18.8100 | 18.8160 | 1.000x | 0 | 6 | 0.997x |
| n12-R20 | RTX 3080 | v21f | 84 | 22.8710 | 18.0680 | 1.265x | 83 | 1 | 0.981x |
| n12-R20 | RTX 4060 Ti | v21f control | 24 | 12.8960 | 12.9270 | 1.000x | 0 | 3 | 0.992x |
| n12-R20 | RTX 4060 Ti | v21f | 84 | 15.7760 | 12.3840 | 1.281x | 84 | 0 | 1.109x |
| n12-R20 | RTX 5080 | v21f control | 24 | 10.5810 | 10.5630 | 1.000x | 0 | 13 | 0.992x |
| n12-R20 | RTX 5080 | v21f | 84 | 12.9650 | 10.1150 | 1.286x | 84 | 0 | 1.113x |
| n12-R20 | RTX 5090 | v21f control | 24 | 11.1410 | 11.1810 | 1.001x | 0 | 7 | 0.988x |
| n12-R20 | RTX 5090 | v21f | 84 | 12.8650 | 10.4350 | 1.272x | 84 | 0 | 1.085x |
