# Give Inkling retained residuals their final planes at the producer

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens times batch. arg=13, kind=0 isolates the thirteen D2D copies plus one five-state, one-query terminal mix. The capture uses distinct producer snapshots for the unmeasured layers and real inter-copy dependencies for the saved prelude and banks. The new graph directly reads the snapshot planes. arg=2, kind=1 checks a contiguous restart, including the first four-message and one-attention-query consumers. In this second graph both arms run the paired mix at up to 16 columns. Above that they call separate kernels including #2955 in both arms when eligible. Each FP64 check covers all outputs at sampled token positions. Widths and seeds change between screen and confirm. These timings omit the rest of the model, including its convolutions and the writes that create the inputs. The change eliminates 13 saves with zero launches added.

Two isolated timings use the Inkling 2 Mini schedule. The primary graph extracts the 13 saves from different points in the pass and includes the actual terminal five-state depth mix on each side. Its inputs are distinct producer snapshots. The timing excludes the intervening layers and estimates only the eliminated work plus that reader. It does not time contiguous layers. The second graph tests a contiguous restart with the two bank copies and both immediate depth readers, including the #2955 register kernel where applicable. That narrower result is smaller. Both readers match byte for byte and independently pass a sampled FP64 depth-mix check. A host test tracks immutable IDs at every visit across 90 schedules with 1 to 5 passes, empty or nonempty prefixes and suffixes, and 1, 3 or 6 layers per block. The test ran inside the GPU harness. The full model and callbacks were not executed.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w24f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 12 | 64.7753 | 24.0113 | 3.144x | 12 | 0 | 2.510x |
| screen | RTX 3080 | 12 | 36.3733 | 15.2900 | 3.139x | 12 | 0 | 2.363x |
| screen | RTX 4060 Ti | 12 | 33.2587 | 15.6373 | 3.027x | 12 | 0 | 1.775x |
| screen | RTX 5080 | 12 | 28.9587 | 11.6180 | 3.128x | 12 | 0 | 1.851x |
| confirm | RTX 3060 | 14 | 121.0653 | 45.3740 | 3.071x | 14 | 0 | 2.422x |
| confirm | RTX 3080 | 14 | 59.5627 | 21.7600 | 3.192x | 14 | 0 | 2.350x |
| confirm | RTX 4060 Ti | 14 | 53.6093 | 27.6480 | 3.128x | 14 | 0 | 1.878x |
| confirm | RTX 5080 | 14 | 42.5587 | 18.3907 | 3.067x | 14 | 0 | 1.998x |

Of 104 target cases, 104 gained at least 5% and 0 measured slower. The worst paired ratio was 1.775x. The 104 control cases reached 1.247x overall with 0 slower, worst 1.067x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355019, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355019, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355019, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355019, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=355020, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355020, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355020, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355020, samples=9

## Wide prompts from 512 columns

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 6 | 1012.1387 | 367.4160 | 2.789x | 6 | 0 | 2.705x |
| RTX 3080 | 6 | 460.0320 | 145.1147 | 3.041x | 6 | 0 | 2.875x |
| RTX 4060 Ti | 6 | 873.2960 | 225.5360 | 3.602x | 6 | 0 | 2.639x |
| RTX 5080 | 6 | 254.2080 | 107.5387 | 2.381x | 6 | 0 | 1.998x |
| Combined | 24 | 547.8053 | 176.7093 | 2.920x | 24 | 0 | 1.998x |

The complete confirmation sweep spans 56 active shapes (59.4953 to 23.2000 us, 3.114x, 0 slower, minimum 1.878x).

## Adjacent bank saves and both immediate readers

Confirmation only. These rows correspond to kind=1 in the raw files. They are separate from the primary copy plus final mix sequence.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 14 | 80.7107 | 68.3687 | 1.232x | 14 | 0 | 1.154x |
| RTX 3080 | 14 | 44.4967 | 37.4820 | 1.257x | 14 | 0 | 1.141x |
| RTX 4060 Ti | 14 | 48.5547 | 44.6033 | 1.245x | 14 | 0 | 1.080x |
| RTX 5080 | 14 | 33.8120 | 30.1133 | 1.244x | 14 | 0 | 1.102x |
| Combined | 56 | 49.5020 | 42.9880 | 1.244x | 56 | 0 | 1.080x |
