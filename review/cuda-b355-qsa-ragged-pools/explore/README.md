# Development sweeps

Development coverage compared one, two or four pool warps per CTA under both serial baselines combined. Full results from both jobs appear here, including a second measurement of 5080. These values do not enter either final sweep.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n29.cu && ./bench 355029 7 > n29.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n29-R52 | RTX 2080 Ti | w31 | 108 | 10.2773 | 2.8260 | 3.679x | 108 | 0 | 1.475x |
| n29-R52 | RTX 2080 Ti | w32 | 108 | 10.1333 | 2.9307 | 3.595x | 108 | 0 | 1.469x |
| n29-R52 | RTX 2080 Ti | w33 | 108 | 10.0667 | 2.7740 | 3.659x | 108 | 0 | 1.462x |
| n29-R52 | RTX 3060 | w31 | 108 | 7.9147 | 2.3040 | 3.435x | 108 | 0 | 1.306x |
| n29-R52 | RTX 3060 | w32 | 108 | 7.9300 | 2.3040 | 3.473x | 108 | 0 | 1.370x |
| n29-R52 | RTX 3060 | w33 | 108 | 7.9067 | 2.4253 | 3.405x | 108 | 0 | 1.375x |
| n29-R52 | RTX 3080 | w31 | 108 | 8.6560 | 2.4653 | 3.510x | 108 | 0 | 1.393x |
| n29-R52 | RTX 3080 | w32 | 108 | 8.6540 | 2.4660 | 3.515x | 108 | 0 | 1.400x |
| n29-R52 | RTX 3080 | w33 | 108 | 8.6547 | 2.4653 | 3.457x | 108 | 0 | 1.395x |
| n29-R52 | RTX 5080 | w31 | 108 | 6.0680 | 1.6620 | 3.520x | 108 | 0 | 1.421x |
| n29-R52 | RTX 5080 | w32 | 108 | 6.0640 | 1.6733 | 3.484x | 108 | 0 | 1.412x |
| n29-R52 | RTX 5080 | w33 | 108 | 6.0580 | 1.7293 | 3.386x | 108 | 0 | 1.424x |
| n29-R53 | RTX 4060 Ti | w31 | 108 | 6.6267 | 1.8760 | 3.450x | 108 | 0 | 1.420x |
| n29-R53 | RTX 4060 Ti | w32 | 108 | 6.6247 | 1.8673 | 3.474x | 108 | 0 | 1.415x |
| n29-R53 | RTX 4060 Ti | w33 | 108 | 6.6173 | 1.9080 | 3.438x | 108 | 0 | 1.420x |
| n29-R53 | RTX 4070 Ti | w31 | 108 | 6.4427 | 1.8773 | 3.253x | 107 | 0 | 1.002x |
| n29-R53 | RTX 4070 Ti | w32 | 108 | 6.4413 | 1.8747 | 3.203x | 106 | 0 | 1.002x |
| n29-R53 | RTX 4070 Ti | w33 | 108 | 6.4587 | 1.8773 | 3.102x | 106 | 2 | 0.907x |
| n29-R53 | RTX 5080 | w31 | 108 | 6.1380 | 1.6267 | 3.572x | 108 | 0 | 1.423x |
| n29-R53 | RTX 5080 | w32 | 108 | 6.1500 | 1.6313 | 3.555x | 108 | 0 | 1.412x |
| n29-R53 | RTX 5080 | w33 | 108 | 6.1400 | 1.6767 | 3.487x | 108 | 0 | 1.424x |
