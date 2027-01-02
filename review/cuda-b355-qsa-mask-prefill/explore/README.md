# Development sweeps

Initial comparison of one warp per pool (w5), four pools per block (w6) and one warp per mask row plus one pool per block (w7). The latter won on average on every board.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n02.cu && ./bench 355002 7 > n02.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n02-R4 | RTX 4060 Ti | w5 | 82 | 3.4262 | 1.9232 | 2.136x | 82 | 0 | 1.295x |
| n02-R4 | RTX 4060 Ti | w6 | 82 | 3.4133 | 1.9702 | 2.101x | 82 | 0 | 1.242x |
| n02-R4 | RTX 4060 Ti | w7 | 82 | 3.4133 | 1.7842 | 2.220x | 82 | 0 | 1.386x |
| n02-R4 | RTX 5080 | w5 | 82 | 2.4829 | 1.6720 | 1.795x | 82 | 0 | 1.289x |
| n02-R4 | RTX 5080 | w6 | 82 | 2.4756 | 1.7079 | 1.746x | 82 | 0 | 1.243x |
| n02-R4 | RTX 5080 | w7 | 82 | 2.4732 | 1.6422 | 1.858x | 82 | 0 | 1.343x |
| n02-R4 | RTX 5090 | w5 | 82 | 2.4807 | 1.7537 | 1.608x | 82 | 0 | 1.292x |
| n02-R4 | RTX 5090 | w6 | 82 | 2.4832 | 1.7421 | 1.607x | 82 | 0 | 1.250x |
| n02-R4 | RTX 5090 | w7 | 82 | 2.4805 | 1.6776 | 1.662x | 82 | 0 | 1.348x |
