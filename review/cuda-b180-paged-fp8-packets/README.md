# Overlap native e4m3 packet writes for paged batch prefill

Base 4f786813b44c4d2a890b03721daef0129a9a54c7. Cuda compilation tools, release 12.8, V12.8.93.

Width counts token columns. Arg is warp count on native E4M3 or a negative marker for the software fallback. Arg 0 is the single-request page tile. Kind 1 masks requests. Primary cells have width >= 128, batch > 1 and arg 8. Misaligned calls are checked outside timing.

Every byte of both code planes and both FP16 scale planes matched a CPU reference, including page permutations, inactive suffixes, zero and tiny rows, displaced views and the untouched regions. The reference uses a scalar Hadamard butterfly, host FP16 rounding and the toolkit host E4M3 conversion. The production translation unit also compiled for SM86. In the second sweep some small control grids used the stricter BF16 grid cutoff in both arms. Every target grid has at least 512 token-heads and uses the production eight-warp launch under either cutoff. The screen uses the unchanged production cutoff for all controls.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only ac11g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 5060 Ti | 100 | 4.7835 | 3.5608 | 1.348x | 100 | 0 | 1.150x |
| screen | RTX 5070 Ti | 100 | 6.2860 | 4.9067 | 1.286x | 100 | 0 | 1.119x |
| screen | RTX 5090 | 100 | 2.1855 | 1.8023 | 1.187x | 100 | 0 | 1.091x |
| screen | RTX 4070 Ti | 100 | 4.2347 | 3.1147 | 1.317x | 100 | 0 | 1.156x |
| screen | RTX 4090 | 100 | 2.9223 | 2.3863 | 1.227x | 100 | 0 | 1.143x |
| confirm | RTX 4070 Ti | 100 | 4.2978 | 3.1727 | 1.317x | 100 | 0 | 1.167x |
| confirm | RTX 4090 | 100 | 3.0718 | 2.5653 | 1.217x | 100 | 0 | 1.132x |
| confirm | RTX 5070 Ti | 100 | 6.9637 | 5.3715 | 1.282x | 100 | 0 | 1.141x |
| confirm | RTX 5080 | 100 | 2.9988 | 2.3240 | 1.262x | 100 | 0 | 1.131x |
| confirm | RTX 4060 Ti | 100 | 5.6425 | 4.2072 | 1.357x | 100 | 0 | 1.169x |
| confirm | RTX 5060 Ti | 100 | 4.8723 | 3.5583 | 1.349x | 100 | 0 | 1.183x |
| confirm | RTX 5090 | 100 | 2.3093 | 1.9297 | 1.186x | 100 | 0 | 1.113x |

Of 1200 target cases, 1200 gained at least 5% and 0 measured slower. The worst paired ratio was 1.091x. The 1744 control cases reached 1.000x overall with 592 slower, worst 0.970x.

- screen-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=125571, samples=9
- screen-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=125571, samples=9
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=125571, samples=9
- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=125571, samples=9 (fallback only)
- screen-RTX_3090 device=NVIDIA GeForce RTX 3090, cc=86, sms=82, seed=125571, samples=9 (fallback only)
- screen-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=125571, samples=9
- screen-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=125571, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=227116, samples=9 (fallback only)
- confirm-RTX_4070_Ti device=NVIDIA GeForce RTX 4070 Ti, cc=89, sms=60, seed=227116, samples=9
- confirm-RTX_4090 device=NVIDIA GeForce RTX 4090, cc=89, sms=128, seed=227116, samples=9
- confirm-RTX_5070_Ti device=NVIDIA GeForce RTX 5070 Ti, cc=120, sms=70, seed=227116, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=227116, samples=9
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=227116, samples=9 (fallback only)
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=227116, samples=9
- confirm-RTX_5060_Ti device=NVIDIA GeForce RTX 5060 Ti, cc=120, sms=36, seed=227116, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=227116, samples=9
