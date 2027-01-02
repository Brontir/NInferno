# Rank dsa threshold ties with two ballots

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width counts keys. Batch means query columns and heads denotes the number of CTA chunks. Arg is top-k. Kind 0 is continuous, 1 repeated integer levels, 2 all equal, 3 signed zeros. Primary cells are cached single-CTA top 2048. Controls cover the entire five-launch split path and a second top-k. The measured operation starts with resident scores and ends with indices and counts.

Both GPU arms matched a separate host partial selection ordered by score, sign of zero and source position, then sorted by position. All counts, indices, padding and guard words are checked. Inputs include continuous four-term scores, quantized ties, flat scores and signed zeros. The second sweep adds fresh widths, column counts and a 3072-winner stress case. Alternative split histograms and an early radix exit failed to show independent broad gains and are excluded from the patch.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac8 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3090 | 52 | 7.8400 | 6.8373 | 1.158x | 52 | 0 | 1.124x |
| screen | RTX 4090 | 52 | 5.7917 | 5.0453 | 1.154x | 52 | 0 | 1.118x |
| screen | RTX 5060 Ti | 52 | 5.3083 | 4.6613 | 1.146x | 52 | 0 | 1.095x |
| screen | RTX 5090 | 52 | 5.2317 | 4.6303 | 1.146x | 52 | 0 | 1.110x |
| confirm | RTX 3060 | 80 | 7.0560 | 6.1613 | 1.160x | 80 | 0 | 1.129x |
| confirm | RTX 4060 Ti | 80 | 5.1933 | 4.5440 | 1.155x | 80 | 0 | 1.118x |
| confirm | RTX 4090 | 80 | 5.1200 | 4.5227 | 1.153x | 80 | 0 | 1.119x |
| confirm | RTX 5070 Ti | 80 | 9.8080 | 8.6460 | 1.149x | 80 | 0 | 1.115x |
| confirm | RTX 5060 Ti | 80 | 4.7980 | 4.2590 | 1.143x | 80 | 0 | 1.103x |
| confirm | RTX 5080 | 80 | 4.8077 | 4.2140 | 1.144x | 80 | 0 | 1.113x |
| confirm | RTX 5090 | 80 | 5.3580 | 4.7613 | 1.144x | 80 | 0 | 1.105x |

Of 768 target cases, 768 gained at least 5% and 0 measured slower. The worst paired ratio was 1.095x. The 426 control cases reached 1.077x overall with 0 slower, worst 1.014x.

- screen-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=513781, samples=7
- screen-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=513781, samples=7
- screen-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=513781, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=513781, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=723421, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=723421, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=723421, samples=9
- confirm-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=723421, samples=9
- confirm-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=723421, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=723421, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=723421, samples=9
