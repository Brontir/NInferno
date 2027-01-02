# Reuse axial phases across gemma 4 vision layers

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width counts patch tokens. batch denotes the number of layers. heads and arg are the query head count and head dimension. The low bit of kind is 0 for planar strides and 1 for packed strides. Its next bit records the phase route. Large footprints fall back to the original CTA. Repeated devices for a sweep appear under repeat- and are excluded from aggregate counts. Timings are per series of preparations, including table setup. The FP64 sample tolerance is 0.001 plus 0.004 times the reference magnitude. The experiment measures warm-cache reuse, so attention, FFN and projection traffic in a complete encoder can change the benefit.

For both planar and packed QKV strides, compare every BF16 output byte with the current compact kernel, plus a separate double-precision RMS and 2-D rotation reference on sampled rows and heads. Check every feature in these rows. The timing includes one phase preparation and 16 or 27 QKV launches on the same buffers per image. The benchmark excludes projections and intervening attention and FFN stages. An additional integrated test compares the optional table with the existing overload on identical inputs and checks storage guards. The changed encoder passed a local MSVC syntax check.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM75 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u41g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 5060 Ti | 30 | 264.0560 | 225.4320 | 1.151x | 30 | 0 | 1.113x |
| screen-R1 | RTX 5070 Ti | 38 | 425.9040 | 364.3520 | 1.169x | 38 | 0 | 1.116x |
| screen-R1 | RTX 5080 | 40 | 205.5920 | 176.7360 | 1.152x | 40 | 0 | 1.085x |
| screen-R1 | RTX 5090 | 34 | 147.9920 | 121.8240 | 1.181x | 34 | 0 | 1.095x |
| screen-R2 | RTX 4060 Ti | 30 | 275.4400 | 249.0240 | 1.138x | 30 | 0 | 1.094x |
| confirm-R1 | RTX 5060 Ti | 58 | 162.7920 | 141.4000 | 1.159x | 58 | 0 | 1.112x |
| confirm-R1 | RTX 5070 Ti | 72 | 292.4400 | 251.4400 | 1.160x | 72 | 0 | 1.112x |
| confirm-R1 | RTX 5080 | 78 | 127.4480 | 107.1920 | 1.161x | 78 | 0 | 1.050x |
| confirm-R1 | RTX 5090 | 70 | 98.7440 | 78.2640 | 1.203x | 70 | 0 | 1.079x |
| confirm-R2 | RTX 4060 Ti | 58 | 190.4480 | 168.2800 | 1.123x | 58 | 0 | 1.091x |

Of 508 target cases, 508 gained at least 5% and 0 measured slower. The worst paired ratio was 1.050x. The 68 control cases reached 1.000x overall with 36 slower, worst 0.997x.

- screen-R1-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=162920, samples=7
- screen-R1-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=162920, samples=7
- screen-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162920, samples=7
- screen-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162920, samples=7
- screen-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162920, samples=7
- confirm-R1-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=162921, samples=9
- confirm-R1-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=162921, samples=9
- confirm-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162921, samples=9
- confirm-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162921, samples=9
- confirm-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162921, samples=9
