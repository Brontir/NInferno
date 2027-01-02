# Process 32 in-place Inkling output columns in parallel

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width is the token count, batch the number of sequences, heads the number of channels and arg the dispatch flag. kind 0 uses a four-row direct ring, 1 uses a full ring and a stored prefix, 2 and 3 use a wrapped ring with explicit bindings. The FP64 sample tolerance is 0.000001 plus 0.004 times the reference magnitude. Three or seven graph nodes reuse the mutable state within an interval. Device copies restore it before each new interval.

Compare every output byte with the master kernel and verify the whole ring and padding against a host state update. Compare seven channels of every token with an independent FP64 convolution. Include reversed slots, unaligned state strides, wrapped history, inactive stores and edge lengths. The engine fixture follows a 31-, 32- or 67-column call with shorter calls that consume the updated history. Timing covers only this static filter. The input and ring are restored on device before each timed interval and outside the events.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v40f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 4060 Ti | 56 | 9.3863 | 3.6766 | 2.678x | 56 | 0 | 1.562x |
| screen | RTX 5080 | 77 | 15.2137 | 4.2354 | 3.471x | 77 | 0 | 1.779x |
| screen | RTX 5090 | 84 | 50.3623 | 11.6583 | 4.123x | 84 | 0 | 2.051x |
| confirm | RTX 4060 Ti | 56 | 9.9474 | 3.6937 | 2.887x | 56 | 0 | 1.719x |
| confirm | RTX 5080 | 84 | 12.2274 | 3.2514 | 3.568x | 84 | 0 | 1.628x |
| confirm | RTX 5090 | 84 | 53.7554 | 11.7029 | 4.379x | 84 | 0 | 2.210x |

Of 441 target cases, 441 gained at least 5% and 0 measured slower. The worst paired ratio was 1.562x. The 231 control cases reached 1.000x overall with 65 slower, worst 0.968x.

- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302342, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=302342, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302342, samples=7
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=302343, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=302343, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302343, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.
