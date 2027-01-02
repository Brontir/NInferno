# Development sweeps

Development coverage compared four- and eight-byte fragments across additional controls, including unsupported single-piece and high-checkpoint-count calls. The preliminary timed serial arm used the current working token slot throughout while correctness included each real upload. In both final sweeps each serial cut sees the correct preloaded two-token pair during timing.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n35.cu && ./bench 355035 7 > n35.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n35-R61 | RTX 3060 | w37 | 108 | 12.6151 | 1.6818 | 7.258x | 108 | 0 | 1.919x |
| n35-R61 | RTX 3060 | w38 | 108 | 12.6231 | 1.6738 | 7.359x | 108 | 0 | 1.893x |
| n35-R61 | RTX 4060 Ti | w37 | 108 | 11.9751 | 1.5929 | 7.151x | 108 | 0 | 1.840x |
| n35-R61 | RTX 4060 Ti | w38 | 108 | 12.0036 | 1.5929 | 7.232x | 108 | 0 | 1.840x |
| n35-R61 | RTX 5080 | w37 | 108 | 11.4853 | 1.4231 | 7.689x | 108 | 0 | 1.890x |
| n35-R61 | RTX 5080 | w38 | 108 | 11.4942 | 1.4204 | 7.739x | 108 | 0 | 1.968x |
| n35-R61 | RTX 5090 | w37 | 108 | 11.5618 | 1.3796 | 7.740x | 108 | 0 | 1.990x |
| n35-R61 | RTX 5090 | w38 | 108 | 11.5502 | 1.3813 | 7.738x | 108 | 0 | 1.873x |
