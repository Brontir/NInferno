# Feed DFlash context projections directly from compressed panels

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width is physical width, batch counts requests and heads is eight. arg is the envelope prefix bound. The packed count equals batch times arg. kind 0 uses full contiguous rows, 1 padded and mixed counts with reversed slots, 2 shifted scales, 3 inputs from a wider range of exponents. Every case uses ten independent signed-byte matrices including -128, FP16 scales, separate key norms, and long positions crossing the ring boundary. K host comparison uses 0.000003 plus 0.004 times magnitude. kind 3 is a full GPU byte comparison only. kind 2 is excluded from all headline measurements. The device stage includes context_kv_key_post_kernel unless the packed count is in 97 to 256.

Time all five K and V pairs, postprocessing and cache writes. Compare every FP32 scratch byte and both complete rings, including untouched regions. For dyadic activations, independently reproduce one whole head per layer with host integer dots and scaled float FMAs. Check V and raw scratch exactly, then compare normalized and rotated K to FP64. Also run a GPU differential sweep with varying exponents. The 4-byte shift checks use the legal shifted scale base on the candidate and an equivalent aligned copy on the baseline. They are reported only as controls. Compile the production object for SM70, SM75 and SM89. The two older targets use synchronous copies, with a shallower tile if required by the existing capacity check. GPU validation here covers SM86, SM89 and SM120 only.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v47f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 22 | 977.7386 | 836.1520 | 1.532x | 22 | 0 | 1.148x |
| screen | RTX 3080 | 22 | 448.0720 | 377.5147 | 1.513x | 22 | 0 | 1.155x |
| screen | RTX 4060 Ti | 22 | 517.5467 | 455.8507 | 1.428x | 22 | 0 | 1.088x |
| screen | RTX 5080 | 22 | 202.1813 | 172.9147 | 1.143x | 22 | 0 | 1.112x |
| screen | RTX 5090 | 22 | 105.5760 | 89.2453 | 1.140x | 22 | 0 | 1.079x |
| confirm | RTX 3060 | 22 | 995.0533 | 831.2747 | 1.547x | 22 | 0 | 1.157x |
| confirm | RTX 3080 | 22 | 450.0480 | 377.9413 | 1.521x | 22 | 0 | 1.159x |
| confirm | RTX 4060 Ti | 22 | 521.8827 | 457.3867 | 1.435x | 22 | 0 | 1.088x |
| confirm | RTX 5080 | 22 | 200.8027 | 173.4240 | 1.146x | 22 | 0 | 1.117x |
| confirm | RTX 5090 | 22 | 103.4907 | 89.0000 | 1.139x | 22 | 0 | 1.075x |

Of 220 target cases, 220 gained at least 5% and 0 measured slower. The worst paired ratio was 1.075x. The 50 control cases reached 1.325x overall with 0 slower, worst 1.083x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=302356, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302356, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302356, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=302356, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302356, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=302357, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302357, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302357, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=302357, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302357, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.
