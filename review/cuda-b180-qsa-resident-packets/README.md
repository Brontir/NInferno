# Rotate resident qsa queries with packed butterflies

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width is query columns per request. Heads is 16 or 24. Arg gives L2 capacity in bytes, kind 1 selects packets. The displaced inputs are correctness checks outside the timed cells.

All GPU output bytes matched the old warp kernel, including a signed-zero row and deliberately offset input at widths 33 and 128. A separate scalar host butterfly checks all 256 elements on sampled rows in each shape. Traffic is one 512-byte input and one 512-byte output per head row. The isolated harness reads device L2 capacity from CUDA. Production uses class_l2_bytes so model and device decisions can share the capacity.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac2i rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 5060 Ti | 125 | 5.0838 | 4.5035 | 1.125x | 121 | 0 | 1.020x |
| screen | RTX 5070 Ti | 121 | 6.5080 | 5.8340 | 1.108x | 108 | 0 | 1.006x |
| screen | RTX 5090 | 87 | 3.9110 | 2.2305 | 1.706x | 87 | 0 | 1.284x |
| screen | RTX 3060 | 41 | 4.1730 | 3.9872 | 1.043x | 17 | 1 | 0.999x |
| screen | RTX 3090 | 72 | 4.3800 | 4.0480 | 1.062x | 54 | 0 | 1.037x |
| screen | RTX 4070 Ti | 126 | 4.0320 | 3.8110 | 1.066x | 108 | 0 | 1.021x |
| screen | RTX 4090 | 99 | 3.9600 | 3.0300 | 1.308x | 99 | 0 | 1.170x |
| confirm | RTX 3080 | 63 | 3.4078 | 3.2480 | 1.055x | 44 | 0 | 1.010x |
| confirm | RTX 4070 Ti | 119 | 4.1040 | 3.8720 | 1.068x | 107 | 0 | 1.025x |
| confirm | RTX 4090 | 96 | 4.3514 | 3.2709 | 1.315x | 96 | 0 | 1.185x |
| confirm | RTX 5070 Ti | 114 | 7.2394 | 6.4394 | 1.109x | 106 | 0 | 1.004x |
| confirm | RTX 5080 | 112 | 3.1550 | 2.8154 | 1.110x | 101 | 0 | 1.001x |
| confirm | RTX 3060 | 40 | 4.1157 | 3.9866 | 1.034x | 8 | 2 | 0.984x |
| confirm | RTX 4060 Ti | 122 | 5.8519 | 5.5221 | 1.062x | 98 | 0 | 1.008x |
| confirm | RTX 5060 Ti | 122 | 5.1871 | 4.5611 | 1.124x | 117 | 0 | 1.022x |
| confirm | RTX 5090 | 85 | 4.0940 | 2.2715 | 1.713x | 85 | 0 | 1.271x |

Of 1544 target cases, 1356 gained at least 5% and 3 measured slower. The worst paired ratio was 0.984x. The 660 control cases reached 1.000x overall with 249 slower, worst 0.989x.

- screen-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=125571, samples=9
- screen-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=125571, samples=9
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=125571, samples=9
- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=125571, samples=9
- screen-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=125571, samples=9
- screen-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=125571, samples=9
- screen-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=125571, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=227116, samples=9
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=227116, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=227116, samples=9
- confirm-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=227116, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=227116, samples=9
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=227116, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=227116, samples=9
- confirm-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=227116, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=227116, samples=9
