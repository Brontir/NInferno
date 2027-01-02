# Development sweeps

The early gather used one or two channels per lane up to 32 tokens. The single-channel and large-block cases lost on the 4060 Ti. Restrict the final patch to at most 16 warps per CTA and share the pair implementation with the existing short consumer. Both main sweeps used new captures, a fresh seed and a changed implementation.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n37.cu && ./bench 302350 7 > n37.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n37-R56 | RTX 4060 Ti | v44s1 | 96 | 3.5840 | 2.9227 | 1.243x | 69 | 21 | 0.680x |
| n37-R56 | RTX 4060 Ti | v44s2 | 96 | 3.5627 | 2.3680 | 1.442x | 84 | 5 | 0.915x |
| n37-R56 | RTX 5080 | v44s1 | 96 | 3.2293 | 1.9920 | 1.527x | 90 | 5 | 0.783x |
| n37-R56 | RTX 5080 | v44s2 | 96 | 3.2247 | 1.8640 | 1.632x | 94 | 0 | 1.000x |
| n37-R56 | RTX 5090 | v44s1 | 96 | 11.6053 | 6.9120 | 1.655x | 94 | 0 | 1.022x |
| n37-R56 | RTX 5090 | v44s2 | 96 | 11.6053 | 7.2533 | 1.609x | 95 | 0 | 1.032x |
