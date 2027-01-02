# Issue dsa partial pairs ahead of the variable-split merge

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is total query tokens, heads is Hq, arg is the split count and kind 1 includes masked records. batch is 1. The single-head controls take the existing single-head kernel in both arms. The absolute FP64 error limit is 0.00001 plus 0.004 times the reference magnitude. Repeated devices for a sweep appear under repeat- and are excluded from aggregate counts.

The two sweeps derive attainable split counts from the tested GPU and token width. Compare every BF16 byte with the runtime-split kernel. Poison values behind empty records with NaNs and include fully empty rows. Independently evaluate all 256 features of sampled token rows at first, middle and last heads using FP64 normalized exponentials. The additional engine cases use BF16 and FP8 KV input, uneven head counts and short top-k lists.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM75 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u52f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 3060 | 140 | 3.0433 | 2.1480 | 1.422x | 140 | 0 | 1.178x |
| screen-R1 | RTX 5080 | 190 | 2.2747 | 1.5813 | 1.443x | 190 | 0 | 1.108x |
| screen-R1 | RTX 5090 | 230 | 2.5380 | 1.8333 | 1.385x | 230 | 0 | 1.088x |
| screen-R2 | RTX 3070 | 180 | 3.3493 | 2.3040 | 1.481x | 180 | 0 | 1.222x |
| screen-R2 | RTX 3080 | 180 | 3.6400 | 2.5600 | 1.430x | 180 | 0 | 1.186x |
| screen-R2 | RTX 4060 Ti | 160 | 2.5600 | 1.8340 | 1.399x | 160 | 0 | 1.120x |
| screen-R2 | RTX 4070 Ti | 190 | 2.5173 | 1.7920 | 1.406x | 190 | 0 | 1.159x |
| confirm-R1 | RTX 3060 | 168 | 3.0213 | 2.2713 | 1.374x | 168 | 0 | 1.141x |
| confirm-R1 | RTX 5080 | 276 | 2.2840 | 1.6027 | 1.441x | 276 | 0 | 1.065x |
| confirm-R1 | RTX 5090 | 324 | 2.5280 | 1.8487 | 1.347x | 319 | 1 | 0.993x |
| confirm-R2 | RTX 3070 | 240 | 3.4560 | 2.4080 | 1.462x | 240 | 0 | 1.168x |
| confirm-R2 | RTX 3080 | 264 | 3.6247 | 2.6453 | 1.412x | 264 | 0 | 1.108x |
| confirm-R2 | RTX 4060 Ti | 204 | 2.4747 | 1.8773 | 1.348x | 204 | 0 | 1.093x |
| confirm-R2 | RTX 4070 Ti | 252 | 2.5173 | 1.8773 | 1.371x | 252 | 0 | 1.103x |

Of 2998 target cases, 2993 gained at least 5% and 1 measured slower. The worst paired ratio was 0.993x. The 288 control cases reached 1.000x overall with 99 slower, worst 0.967x.

- screen-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162918, samples=7
- screen-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162918, samples=7
- screen-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162918, samples=7
- screen-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162918, samples=7
- screen-R2-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162918, samples=7
- screen-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162918, samples=7
- screen-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=162918, samples=7
- repeat-screen-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162918, samples=7, 190 target cases 1.411x worst 1.127x. Repeated GPU excluded from aggregate.
- repeat-screen-R3-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162918, samples=7, 180 target cases 1.424x worst 1.137x. Repeated GPU excluded from aggregate.
- repeat-screen-R3-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162918, samples=7, 160 target cases 1.419x worst 1.139x. Repeated GPU excluded from aggregate.
- repeat-screen-R3-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162918, samples=7, 190 target cases 1.406x worst 1.134x. Repeated GPU excluded from aggregate.
- repeat-screen-R3-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162918, samples=7, 230 target cases 1.383x worst 1.085x. Repeated GPU excluded from aggregate.
- confirm-R1-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162919, samples=9
- confirm-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162919, samples=9
- confirm-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162919, samples=9
- confirm-R2-RTX_3070 device=NVIDIA GeForce RTX 3070, cc=86, sms=46, seed=162919, samples=9
- confirm-R2-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162919, samples=9
- confirm-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162919, samples=9
- confirm-R2-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=162919, samples=9
- repeat-confirm-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162919, samples=9, 276 target cases 1.408x worst 0.997x. Repeated GPU excluded from aggregate.
- repeat-confirm-R3-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162919, samples=9, 264 target cases 1.411x worst 1.126x. Repeated GPU excluded from aggregate.
- repeat-confirm-R3-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162919, samples=9, 204 target cases 1.363x worst 1.087x. Repeated GPU excluded from aggregate.
- repeat-confirm-R3-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162919, samples=9, 276 target cases 1.402x worst 0.986x. Repeated GPU excluded from aggregate.
- repeat-confirm-R3-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162919, samples=9, 324 target cases 1.346x worst 0.976x. Repeated GPU excluded from aggregate.
