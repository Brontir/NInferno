# Development sweeps

Development sweeps compared independent per-token loads followed by a history barrier to three register-resident residue chains with 32, 64 or 128 channels per block. The final choice uses one warp per residue.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n36.cu && ./bench 355036 7 > n36.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n39.cu && ./bench 355039 7 > n39.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n36-R64 | RTX 2080 Ti | w39 | 40 | 120.7936 | 48.2368 | 2.285x | 40 | 0 | 1.384x |
| n36-R64 | RTX 2080 Ti | w40 | 40 | 122.5040 | 49.4528 | 2.200x | 40 | 0 | 1.421x |
| n36-R64 | RTX 2080 Ti | w41 | 40 | 122.6016 | 54.6528 | 2.040x | 40 | 0 | 1.380x |
| n36-R64 | RTX 3080 | w39 | 40 | 88.8720 | 29.4576 | 2.673x | 40 | 0 | 1.666x |
| n36-R64 | RTX 3080 | w40 | 40 | 88.9152 | 31.2576 | 2.535x | 40 | 0 | 1.730x |
| n36-R64 | RTX 3080 | w41 | 40 | 88.9136 | 31.1696 | 2.567x | 40 | 0 | 1.889x |
| n36-R64 | RTX 4060 Ti | w39 | 40 | 87.8080 | 29.0304 | 2.480x | 40 | 0 | 1.332x |
| n36-R64 | RTX 4060 Ti | w40 | 40 | 87.7520 | 32.6656 | 2.250x | 40 | 0 | 1.341x |
| n36-R64 | RTX 4060 Ti | w41 | 40 | 87.6544 | 32.4560 | 2.234x | 40 | 0 | 1.367x |
| n36-R64 | RTX 5080 | w39 | 40 | 65.4128 | 14.5744 | 3.820x | 40 | 0 | 2.105x |
| n36-R64 | RTX 5080 | w40 | 40 | 65.3376 | 14.2064 | 3.796x | 40 | 0 | 2.325x |
| n36-R64 | RTX 5080 | w41 | 40 | 65.4080 | 14.3408 | 3.737x | 40 | 0 | 2.254x |
| n36-R64 | RTX 5090 | w39 | 40 | 61.1136 | 10.3584 | 4.973x | 40 | 0 | 2.875x |
| n36-R64 | RTX 5090 | w40 | 40 | 61.0624 | 9.6944 | 5.224x | 40 | 0 | 2.820x |
| n36-R64 | RTX 5090 | w41 | 40 | 60.9536 | 9.9776 | 5.188x | 40 | 0 | 2.824x |
| n39-R67 | RTX 3080 | w42 | 40 | 86.7056 | 28.6192 | 2.882x | 40 | 0 | 1.759x |
| n39-R67 | RTX 3080 | w43 | 40 | 86.7104 | 28.8704 | 2.842x | 40 | 0 | 1.768x |
| n39-R67 | RTX 3080 | w44 | 40 | 86.6560 | 29.1632 | 2.827x | 40 | 0 | 1.770x |
| n39-R67 | RTX 4070 Ti | w42 | 40 | 65.3312 | 16.9472 | 3.276x | 40 | 0 | 2.199x |
| n39-R67 | RTX 4070 Ti | w43 | 40 | 65.3824 | 17.0496 | 3.258x | 40 | 0 | 2.152x |
| n39-R67 | RTX 4070 Ti | w44 | 40 | 65.3776 | 17.1488 | 3.249x | 40 | 0 | 2.185x |
| n39-R67 | RTX 5080 | w42 | 40 | 65.7328 | 11.4752 | 4.769x | 40 | 0 | 2.886x |
| n39-R67 | RTX 5080 | w43 | 40 | 65.7232 | 11.3296 | 4.779x | 40 | 0 | 2.819x |
| n39-R67 | RTX 5080 | w44 | 40 | 65.6944 | 11.2672 | 4.761x | 40 | 0 | 2.790x |
