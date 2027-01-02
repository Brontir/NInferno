# Keep the full inkling message stripes through resident prefill

Base 09c65fda636638937e784fccb1ca8e9cc5f32faa. Cuda compilation tools, release 12.8, V12.8.93.

width is 2304, batch is token count, heads records whether the current plane is common. kind=1 marks the changed route. The eight-token boundary separates the controls. Both sweeps use the L2 size returned by cudaGetDeviceProperties as the engine does when the driver reports it. The harness asserts a nonzero usable capacity. R1 and R2 are repeated executions of each sweep with the same seed. Each completed GPU and sweep contributes its own CSV. An earlier unbounded microbenchmark included sizes outside the L2 gate and is omitted from the estimates.

Both branches check every BF16 output byte and trailing guards. Compute an FP64 reference RMS for every input row and compare each result with absolute tolerance 0.00005 plus 0.5% of its magnitude. Cover common and independent current inputs. The screen and confirmation include only rows admitted by the existing cache bound, up to floor(L2 bytes / (12 × 2304 × 2)). They also cover the unchanged route through eight tokens. The full model and out-of-cache fallback were not benchmarked.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only u3 rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 3080 | 22 | 2.7526 | 2.3879 | 1.205x | 22 | 0 | 1.124x |
| screen-R1 | RTX 4060 Ti | 32 | 6.3592 | 4.7771 | 1.271x | 30 | 0 | 1.021x |
| screen-R1 | RTX 5080 | 34 | 3.4503 | 2.9474 | 1.178x | 34 | 0 | 1.052x |
| screen-R1 | RTX 5090 | 34 | 2.5350 | 2.1691 | 1.168x | 34 | 0 | 1.113x |
| screen-R2 | RTX 3060 | 18 | 3.3253 | 2.5198 | 1.266x | 18 | 0 | 1.138x |
| screen-R2 | RTX 3080 | 22 | 2.7464 | 2.3851 | 1.205x | 22 | 0 | 1.114x |
| screen-R2 | RTX 4060 Ti | 32 | 6.3665 | 4.7847 | 1.270x | 30 | 0 | 1.022x |
| screen-R2 | RTX 5080 | 34 | 3.4786 | 2.9717 | 1.183x | 34 | 0 | 1.053x |
| screen-R2 | RTX 5090 | 34 | 2.4606 | 2.1169 | 1.154x | 34 | 0 | 1.112x |
| confirm-R1 | RTX 3080 | 24 | 2.9903 | 2.4206 | 1.216x | 24 | 0 | 1.119x |
| confirm-R1 | RTX 4060 Ti | 36 | 7.4366 | 5.5827 | 1.267x | 34 | 0 | 1.020x |
| confirm-R1 | RTX 5080 | 38 | 4.0818 | 3.3530 | 1.187x | 38 | 0 | 1.116x |
| confirm-R1 | RTX 5090 | 38 | 3.0056 | 2.4514 | 1.170x | 38 | 0 | 1.091x |
| confirm-R2 | RTX 3060 | 14 | 3.0703 | 2.4466 | 1.276x | 14 | 0 | 1.168x |
| confirm-R2 | RTX 3080 | 24 | 2.8077 | 2.3488 | 1.216x | 24 | 0 | 1.123x |
| confirm-R2 | RTX 4060 Ti | 36 | 7.2624 | 5.4547 | 1.268x | 34 | 0 | 1.020x |
| confirm-R2 | RTX 5080 | 38 | 4.1231 | 3.3709 | 1.194x | 38 | 0 | 1.134x |
| confirm-R2 | RTX 5090 | 38 | 2.8968 | 2.4373 | 1.160x | 38 | 0 | 1.096x |

Of 548 target cases, 540 gained at least 5% and 0 measured slower. The worst paired ratio was 1.020x. The 108 control cases reached 1.000x overall with 58 slower, worst 0.991x.

- screen-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162877, samples=7
- screen-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162877, samples=7
- screen-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162877, samples=7
- screen-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162877, samples=7
- screen-R2-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162877, samples=7
- screen-R2-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162877, samples=7
- screen-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162877, samples=7
- screen-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162877, samples=7
- screen-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162877, samples=7
- confirm-R1-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162878, samples=9
- confirm-R1-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162878, samples=9
- confirm-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162878, samples=9
- confirm-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162878, samples=9
- confirm-R2-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=162878, samples=9
- confirm-R2-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=162878, samples=9
- confirm-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=162878, samples=9
- confirm-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=162878, samples=9
- confirm-R2-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=162878, samples=9
