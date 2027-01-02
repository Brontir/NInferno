# Development sweeps

Six development schedules. The unchanged native-pair batch helper lost on software conversions under SM89. The two-warp CTA uses scalar pairs on these devices. The final confirmation retains the independent direct, selected and masked checks plus shifted controls.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n15.cu && ./bench 355015 7 > n15.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n15-R22 | RTX 2080 Ti | w79 | 72 | 4.5220 | 5.9895 | 0.741x | 0 | 72 | 0.581x |
| n15-R22 | RTX 2080 Ti | w80 | 72 | 4.5207 | 3.7282 | 1.131x | 52 | 4 | 0.972x |
| n15-R22 | RTX 2080 Ti | w81 | 72 | 4.5040 | 3.7857 | 1.125x | 58 | 10 | 0.958x |
| n15-R22 | RTX 2080 Ti | w82 | 72 | 4.5198 | 4.0302 | 1.112x | 70 | 2 | 0.955x |
| n15-R22 | RTX 2080 Ti | w83 | 72 | 4.5115 | 4.0370 | 1.117x | 69 | 0 | 1.001x |
| n15-R22 | RTX 2080 Ti | w84 | 72 | 4.5153 | 4.2792 | 1.041x | 38 | 9 | 0.837x |
| n15-R22 | RTX 3080 | w79 | 72 | 2.6003 | 3.6443 | 0.702x | 0 | 70 | 0.550x |
| n15-R22 | RTX 3080 | w80 | 72 | 2.6005 | 2.3307 | 1.083x | 44 | 11 | 0.940x |
| n15-R22 | RTX 3080 | w81 | 72 | 2.5997 | 2.4028 | 1.055x | 36 | 15 | 0.962x |
| n15-R22 | RTX 3080 | w82 | 72 | 2.5955 | 2.3012 | 1.114x | 62 | 5 | 0.984x |
| n15-R22 | RTX 3080 | w83 | 72 | 2.5955 | 2.3163 | 1.108x | 64 | 5 | 0.970x |
| n15-R22 | RTX 3080 | w84 | 72 | 2.5955 | 2.5167 | 1.017x | 25 | 14 | 0.832x |
| n15-R22 | RTX 4060 Ti | w79 | 72 | 1.9922 | 1.7348 | 1.221x | 64 | 6 | 0.950x |
| n15-R22 | RTX 4060 Ti | w80 | 72 | 1.9942 | 2.0465 | 1.040x | 32 | 25 | 0.899x |
| n15-R22 | RTX 4060 Ti | w81 | 72 | 1.9922 | 1.8337 | 1.085x | 48 | 12 | 0.942x |
| n15-R22 | RTX 4060 Ti | w82 | 72 | 1.9913 | 1.6867 | 1.260x | 70 | 2 | 0.981x |
| n15-R22 | RTX 4060 Ti | w83 | 72 | 1.9882 | 1.6933 | 1.259x | 70 | 2 | 0.980x |
| n15-R22 | RTX 4060 Ti | w84 | 72 | 1.9945 | 1.8520 | 1.157x | 57 | 7 | 0.881x |
| n15-R22 | RTX 5080 | w79 | 72 | 1.6252 | 1.4545 | 1.161x | 60 | 8 | 0.968x |
| n15-R22 | RTX 5080 | w80 | 72 | 1.6260 | 1.5832 | 1.035x | 36 | 14 | 0.882x |
| n15-R22 | RTX 5080 | w81 | 72 | 1.6283 | 1.5830 | 1.056x | 40 | 17 | 0.929x |
| n15-R22 | RTX 5080 | w82 | 72 | 1.6288 | 1.4123 | 1.236x | 70 | 1 | 0.986x |
| n15-R22 | RTX 5080 | w83 | 72 | 1.6260 | 1.4190 | 1.230x | 70 | 1 | 0.985x |
| n15-R22 | RTX 5080 | w84 | 72 | 1.6285 | 1.5218 | 1.089x | 52 | 11 | 0.906x |
| n15-R22 | RTX 5090 | w79 | 72 | 1.6202 | 1.4432 | 1.119x | 55 | 6 | 0.990x |
| n15-R22 | RTX 5090 | w80 | 72 | 1.6188 | 1.5447 | 1.022x | 34 | 19 | 0.892x |
| n15-R22 | RTX 5090 | w81 | 72 | 1.6205 | 1.5143 | 1.041x | 32 | 21 | 0.925x |
| n15-R22 | RTX 5090 | w82 | 72 | 1.6188 | 1.3448 | 1.193x | 70 | 2 | 0.992x |
| n15-R22 | RTX 5090 | w83 | 72 | 1.6200 | 1.3457 | 1.181x | 70 | 2 | 0.973x |
| n15-R22 | RTX 5090 | w84 | 72 | 1.6213 | 1.5138 | 1.047x | 42 | 17 | 0.930x |
