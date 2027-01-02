# Publish complete inkling depth chunks in one warp

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is hidden size, batch is token count, heads is live state count and arg is query count. kind=1 marks a full changed row. The original 60-word partial pitch remains unchanged. Generated BF16 states are periodic, with a different query and source seed in the confirmation sweep. A complete layer also runs the unchanged partial producer.

Use the actual upstream sum kernel once and time only the independent output stage. Compare all output bytes and guard regions. Recompute normalization, dot products, softmax and all output channels in FP64 for the first three, one-third, middle and last token positions. Apply an absolute tolerance of 0.00005 plus 0.5% of magnitude. Include widths 2048 and 2560 and token counts above the admitted bound as unchanged controls.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u1h rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 96 | 3.4006 | 2.6356 | 1.275x | 96 | 0 | 1.139x |
| screen | RTX 3080 | 96 | 2.5268 | 2.1180 | 1.221x | 96 | 0 | 1.120x |
| screen | RTX 4060 Ti | 96 | 2.5520 | 2.0070 | 1.228x | 96 | 0 | 1.105x |
| screen | RTX 5080 | 96 | 1.9578 | 1.7008 | 1.158x | 96 | 0 | 1.088x |
| screen | RTX 5090 | 108 | 1.7812 | 1.5330 | 1.165x | 108 | 0 | 1.077x |
| confirm | RTX 3060 | 120 | 3.0772 | 2.4576 | 1.267x | 120 | 0 | 1.153x |
| confirm | RTX 3080 | 120 | 2.3532 | 1.9740 | 1.215x | 120 | 0 | 1.116x |
| confirm | RTX 4060 Ti | 120 | 1.9712 | 1.6546 | 1.226x | 120 | 0 | 1.123x |
| confirm | RTX 5080 | 120 | 1.9392 | 1.7008 | 1.161x | 120 | 0 | 1.065x |
| confirm | RTX 5090 | 132 | 1.6878 | 1.5298 | 1.159x | 132 | 0 | 1.072x |

Of 1104 target cases, 1104 gained at least 5% and 0 measured slower. The worst paired ratio was 1.065x. The 238 control cases reached 1.000x overall with 113 slower, worst 0.989x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162885, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162885, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162885, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162885, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162885, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162886, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162886, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162886, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162886, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162886, samples=9
