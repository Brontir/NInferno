# Remove repeated divisions from grouped DFlash projections

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width is physical width, batch counts requests and heads is eight. arg is the envelope prefix bound d. The packed count equals batch times d. kind 0 uses full contiguous rows, 1 padded and mixed counts with reversed slots. Every case uses ten independent signed-byte matrices including -128, FP16 scales, separate key norms, and long positions crossing the ring boundary. K host comparison uses 0.000003 plus 0.004 times magnitude. The reference checks one full head in the first request of every layer. The byte comparison checks every output. The repeated screening GPU has its own CSV and is counted once.

Time all ten projections and the separate K post kernel on aligned inputs. Compare complete FP32 scratch, K and V rings including untouched regions. For one head per layer reproduce integer dot products with dyadic activations on the CPU, then apply FP16 scales in FP32 and the same eight-part pair tree. Check scratch and V exactly and the normalized rotated K against an FP64 reference. Both sets cover all three tile regimes, full and padded prefixes, empty requests and reversed slots. In confirmation, padded inputs gained 1.062x to 1.299x per GPU, contiguous inputs 1.025x to 1.080x. The RTX 4060 Ti fell short of 5% overall. The shifted-scale fallback in #2935 was outside these timing runs.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v65f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen-R1 | RTX 5080 | 28 | 57.1733 | 49.7547 | 1.146x | 21 | 0 | 1.022x |
| screen-R1 | RTX 5090 | 28 | 38.0293 | 35.3813 | 1.096x | 18 | 0 | 1.019x |
| screen-R2 | RTX 3060 | 28 | 283.3867 | 219.0373 | 1.217x | 26 | 0 | 1.017x |
| screen-R2 | RTX 4060 Ti | 28 | 222.2587 | 215.5467 | 1.041x | 8 | 0 | 1.011x |
| confirm | RTX 3060 | 28 | 403.2000 | 345.7520 | 1.207x | 24 | 0 | 1.032x |
| confirm | RTX 3080 | 28 | 129.9627 | 110.9333 | 1.176x | 26 | 0 | 1.037x |
| confirm | RTX 4060 Ti | 28 | 223.9947 | 216.6613 | 1.047x | 8 | 0 | 1.011x |
| confirm | RTX 5090 | 28 | 39.2107 | 36.9840 | 1.096x | 17 | 0 | 1.013x |

Of 224 target cases, 148 gained at least 5% and 0 measured slower. The worst paired ratio was 1.011x.

- screen-R1-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=302361, samples=7
- screen-R1-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302361, samples=7
- screen-R2-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=302361, samples=7
- screen-R2-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302361, samples=7
- repeat-screen-R2-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=302361, samples=7, 28 target cases 1.144x worst 1.024x. Repeated GPU excluded from aggregate.
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=302362, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302362, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302362, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302362, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.
