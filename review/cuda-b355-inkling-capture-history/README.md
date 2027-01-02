# Reconstruct Inkling residual histories without a filter launch per checkpoint

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width is total prompt length, batch is the number of pieces, heads is the channel count, arg is the history length. kind sets bit 16 when active. Its low bytes encode 256 times the middle segment length plus the last segment length, zero for an absent third segment. Even total lengths use the native 6656-channel stride. Odd totals add padding. A copy restores rings before each timed interval and is excluded from that interval. Both arms use preselected slots. The production per-piece arm additionally reads its slot index from device memory. The benchmark includes all boundary copies. No projection, cache allocation or model execution is measured.

Compare every output bit with the prior per-piece residual kernel and every ring cell including stale rows and padding with a host simulation of all state moves and stores. Check six channels of each output column against an independent double sum with allowance for both BF16 roundings. Vary origin, tight and padded strides, retained suffixes from one to 255 columns and two or three pieces. Check 64-row, small first piece, alternate width and long-span fallbacks. The engine fixture also rejects an alias and checks both histories and output. Both CUDA translation units compiled for SM89.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w27f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 120 | 17.9627 | 13.5467 | 1.614x | 112 | 0 | 1.024x |
| screen | RTX 3080 | 120 | 10.6547 | 4.9247 | 2.012x | 120 | 0 | 1.088x |
| screen | RTX 4060 Ti | 120 | 9.6840 | 5.5040 | 1.959x | 120 | 0 | 1.373x |
| screen | RTX 5080 | 120 | 7.5093 | 2.7733 | 2.334x | 120 | 0 | 1.364x |
| confirm | RTX 3060 | 212 | 18.7520 | 13.5253 | 1.519x | 199 | 0 | 1.019x |
| confirm | RTX 3080 | 212 | 11.0933 | 4.9427 | 1.852x | 212 | 0 | 1.074x |
| confirm | RTX 4060 Ti | 212 | 10.6867 | 5.5253 | 1.865x | 212 | 0 | 1.347x |
| confirm | RTX 5080 | 212 | 7.3387 | 2.7307 | 2.124x | 212 | 0 | 1.272x |

Of 1328 target cases, 1307 gained at least 5% and 0 measured slower. The worst paired ratio was 1.019x. The 176 control cases reached 1.000x overall with 32 slower, worst 0.987x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355026, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355026, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355026, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355026, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355027, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355027, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355027, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355027, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Short prompts across two capture frontiers

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 66 | 10.4107 | 4.3307 | 2.186x | 66 | 0 | 1.320x |
| RTX 3080 | 66 | 9.3227 | 3.1573 | 2.785x | 66 | 0 | 2.049x |
| RTX 4060 Ti | 66 | 8.0640 | 3.0293 | 2.462x | 66 | 0 | 1.800x |
| RTX 5080 | 66 | 6.6560 | 2.2187 | 2.889x | 66 | 0 | 2.500x |
| Combined | 264 | 8.5053 | 2.9867 | 2.565x | 264 | 0 | 1.320x |

The complete confirmation sweep spans 848 active shapes (10.2400 to 5.2480 us, 1.827x, 0 slower, minimum 1.019x).
