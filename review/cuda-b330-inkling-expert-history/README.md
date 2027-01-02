# Stage the Inkling expert filter history beside routed rows

Base 016320005cffdffbe23c87a0277f0f85c59404f3. Cuda compilation tools, release 12.8, V12.8.93.

width is tokens per sequence, batch counts sequences and heads counts channels. arg indicates a consumer hit. kind 0 uses a short wrapped ring and identity slot order, kind 1 a large ring and partial writes, kind 2 a batch of three with independent wrapped rings. Kind 1 and 2 randomize the assignment order. A copy restores the original rings before each timed interval. The CPU check allows 0.000002 plus 0.0041 times the sum of absolute pre-add and post-add values for two BF16 roundings. All GPU bytes must agree. An initial run of the optional comparison caught a missing scratch reset between two tests. Both sweeps below ran anew with the reset.

Compare both current combine launch forms followed by the four-time-row residual grid against the new single launch. Check all output and ring bytes and the unused intermediate buffer. Recompute the rank sum with eight CPU FMAs, validate each ring store independently and compare the four-tap output with a double reference. Include shuffled expert slots and storage limits, nontrivial pitches and ring wraps. The added engine cases compare the combined operator to MoE plus convolution at 9, 12, 16 and 17. Timings omit Down and PDL overlap.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only v44f rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 48 | 3.9253 | 2.4107 | 1.655x | 48 | 0 | 1.293x |
| screen | RTX 3080 | 48 | 3.9433 | 2.2613 | 1.726x | 48 | 0 | 1.519x |
| screen | RTX 5090 | 48 | 11.6033 | 6.4853 | 1.768x | 48 | 0 | 1.163x |
| confirm | RTX 3060 | 48 | 4.0933 | 2.6200 | 1.623x | 48 | 0 | 1.281x |
| confirm | RTX 3080 | 48 | 3.9467 | 2.2400 | 1.731x | 48 | 0 | 1.588x |
| confirm | RTX 5090 | 48 | 11.6053 | 6.5480 | 1.779x | 48 | 0 | 1.595x |

Of 288 target cases, 288 gained at least 5% and 0 measured slower. The worst paired ratio was 1.163x. The 72 control cases reached 1.002x overall with 15 slower, worst 0.996x.

- screen-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=302351, samples=7
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302351, samples=7
- screen-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302351, samples=7
- confirm-RTX_3060 device=NVIDIA GeForce RTX 3060, cc=86, sms=28, seed=302352, samples=9
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=302352, samples=9
- confirm-RTX_5090 device=NVIDIA GeForce RTX 5090, cc=120, sms=170, seed=302352, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Additional comparison

Increasing the original eight-row shared buffer alone would allow an alternative implementation of the new interval with the old history reads and barriers. In the exact same sweeps, the new implementation was compared separately with that hypothetical sixteen-row variant. The table above compares to deployed kernels only. The table below isolates the history change.

| Sweep | GPU | Cases | Enlarged us | Staged us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3060 | 48 | 2.6027 | 2.4107 | 1.100x | 47 | 0 | 1.043x |
| screen | RTX 3080 | 48 | 2.4320 | 2.2613 | 1.095x | 45 | 0 | 1.038x |
| screen | RTX 5090 | 48 | 6.8893 | 6.4853 | 1.048x | 20 | 2 | 0.971x |
| confirm | RTX 3060 | 48 | 2.8373 | 2.6027 | 1.105x | 48 | 0 | 1.056x |
| confirm | RTX 3080 | 48 | 2.4747 | 2.2613 | 1.082x | 44 | 0 | 1.016x |
| confirm | RTX 5090 | 48 | 6.6780 | 6.5273 | 1.032x | 6 | 1 | 0.993x |

For these CSVs substitute enlarged for v44f in the awk filter of the two scripts.
