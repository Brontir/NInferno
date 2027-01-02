# Development sweeps

n40 first compared a different pair decoder, double-buffered inputs with decoded staging, and compact warp-side decode. The decoder alone lost on Blackwell. n42 then compared five alternative geometries and fused stores on long requests. Several regressions appeared at tile edges. Keep the original route dimensions in the final, with a separate legal four-byte scale pairing and fresh sweeps.

These measurements informed the implementation or its scope. They are excluded from the final timing table and its confirmation.

Run this code from this directory. Replace 89 with the native target.

~~~bash
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n40.cu && ./bench 302353 7 > n40.csv
nvcc -std=c++20 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -o bench n42.cu && ./bench 302355 7 > n42.csv
python3 ../summarize.py *.csv
~~~


| Sweep | GPU | Tag | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| n40-R67 | RTX 3060 | v45 | 17 | 982.0160 | 981.4880 | 1.014x | 0 | 1 | 0.999x |
| n40-R67 | RTX 3060 | v46 | 17 | 995.1574 | 956.2453 | 1.151x | 14 | 0 | 1.031x |
| n40-R67 | RTX 3060 | v47 | 17 | 1000.0906 | 889.6534 | 1.538x | 17 | 0 | 1.112x |
| n40-R67 | RTX 4060 Ti | v45 | 17 | 554.8213 | 553.9840 | 1.007x | 0 | 4 | 0.992x |
| n40-R67 | RTX 4060 Ti | v46 | 17 | 554.8373 | 542.0373 | 1.080x | 9 | 1 | 0.998x |
| n40-R67 | RTX 4060 Ti | v47 | 17 | 554.8373 | 501.5893 | 1.425x | 17 | 0 | 1.075x |
| n40-R67 | RTX 5080 | v45 | 17 | 212.0480 | 216.4587 | 0.972x | 0 | 17 | 0.952x |
| n40-R67 | RTX 5080 | v46 | 17 | 212.1333 | 209.7120 | 1.069x | 9 | 0 | 1.008x |
| n40-R67 | RTX 5080 | v47 | 17 | 212.3467 | 186.1493 | 1.134x | 17 | 0 | 1.098x |
| n40-R67 | RTX 5090 | v45 | 17 | 127.1840 | 129.7547 | 0.974x | 0 | 17 | 0.964x |
| n40-R67 | RTX 5090 | v46 | 17 | 127.4453 | 126.8640 | 1.052x | 7 | 0 | 1.008x |
| n40-R67 | RTX 5090 | v47 | 17 | 127.0187 | 112.1973 | 1.097x | 15 | 0 | 1.027x |
| n42-R71 | RTX 3060 | v52 | 13 | 1497.6000 | 1323.9894 | 1.380x | 10 | 3 | 0.836x |
| n42-R71 | RTX 3060 | v53 | 13 | 1498.0907 | 1320.9440 | 1.487x | 12 | 0 | 1.029x |
| n42-R71 | RTX 3060 | v54 | 13 | 1485.9947 | 1435.4773 | 1.502x | 11 | 0 | 1.028x |
| n42-R71 | RTX 3060 | v55 | 13 | 1481.5520 | 1715.2000 | 1.455x | 12 | 1 | 0.864x |
| n42-R71 | RTX 3060 | v56 | 13 | 1484.9439 | 1517.5147 | 1.453x | 9 | 4 | 0.835x |
| n42-R71 | RTX 4060 Ti | v52 | 13 | 855.3813 | 769.0240 | 1.279x | 10 | 3 | 0.771x |
| n42-R71 | RTX 4060 Ti | v53 | 13 | 859.4507 | 773.4507 | 1.344x | 12 | 1 | 0.967x |
| n42-R71 | RTX 4060 Ti | v54 | 13 | 859.3067 | 857.0613 | 1.362x | 10 | 1 | 0.965x |
| n42-R71 | RTX 4060 Ti | v55 | 13 | 860.8427 | 968.6880 | 1.330x | 11 | 1 | 0.889x |
| n42-R71 | RTX 4060 Ti | v56 | 13 | 859.4774 | 849.0667 | 1.339x | 9 | 3 | 0.772x |
| n42-R71 | RTX 5080 | v52 | 13 | 312.9280 | 273.0720 | 1.010x | 5 | 6 | 0.841x |
| n42-R71 | RTX 5080 | v53 | 13 | 314.6933 | 274.5653 | 1.040x | 7 | 6 | 0.783x |
| n42-R71 | RTX 5080 | v54 | 13 | 312.7093 | 288.4213 | 1.084x | 7 | 5 | 0.956x |
| n42-R71 | RTX 5080 | v55 | 13 | 314.6240 | 368.9493 | 1.043x | 7 | 5 | 0.853x |
| n42-R71 | RTX 5080 | v56 | 13 | 314.5440 | 351.8773 | 1.016x | 5 | 7 | 0.838x |
| n42-R71 | RTX 5090 | v52 | 13 | 196.6880 | 177.9040 | 1.020x | 6 | 7 | 0.820x |
| n42-R71 | RTX 5090 | v53 | 13 | 196.7040 | 178.1013 | 1.019x | 7 | 6 | 0.838x |
| n42-R71 | RTX 5090 | v54 | 13 | 196.7413 | 187.7867 | 1.045x | 7 | 4 | 0.905x |
| n42-R71 | RTX 5090 | v55 | 13 | 196.7093 | 186.5333 | 1.026x | 7 | 5 | 0.715x |
| n42-R71 | RTX 5090 | v56 | 13 | 196.5067 | 177.4133 | 1.004x | 5 | 6 | 0.752x |
