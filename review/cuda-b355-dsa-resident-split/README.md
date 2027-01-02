# Replace five DSA split passes with one resident select through 16K

Base 5860d1f0203847c7fbde28cd0f57d7e5bf802da5. Cuda compilation tools, release 12.8, V12.8.93.

width is max_keys, batch the column count, heads the prior split count and arg is top_k. kind has bit 2 set on changed calls. Values 0,1,2,3 in its low bits correspond to continuous scores, repeated values, a constant and signed zeros. Single-block rows that would select #2919 are outside the comparison. Replaying a captured selector does not measure scoring, downstream attention or policy overhead.

Check the indices and counts against CPU nth_element, with sign-aware zero and position tie breaks, followed by sorting the retained positions. Include continuous values, few-valued scores, all-equal rows, signed zeros and rows below top_k. Test 1 to 16 columns at 2048 retained keys and a small rank or all but one in single-column calls. Include adjacent 12288/16385 controls and a fallback-only SM75 sweep. A rejected exploratory bank-striped histogram failed a correctness check. It is absent from both final sweeps. The engine fixture adds exact boundary cases and checks the graph node count. The planner and test passed host syntax checks.

CUDA events time captured graphs with repeated warm-cache launches. Each sample randomizes ABBA or BAAB. Average the two intervals per arm, then take the median paired ratio per shape and the geometric mean across shapes. Before and after are separate medians of the per-shape median microseconds. The two estimates need not divide to the reported speedup.

The GPU harness runs extracted kernels on generated inputs. These are isolated stage timings. Model throughput, cold-cache behavior and end-to-end effects remain unmeasured. The production CUDA translation unit compiled locally for SM75 and SM89. The additional engine test cases passed host syntax checks only.

## Replay

Run from this directory. Replace 89 with the native target, for example 86 or 120a. The sources keep the original benchmark batch to consume the same random draws in the same order. Only w19g rows appear on stdout. A check failure exits nonzero. No engine checkout is needed.

~~~bash
bash screen.sh 89 > screen.csv
bash confirm.sh 89 > confirm.csv
python3 summarize.py *.csv
~~~

| Sweep | GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| screen | RTX 3080 | 96 | 18.1090 | 10.6880 | 1.734x | 96 | 0 | 1.466x |
| screen | RTX 4060 Ti | 80 | 12.6720 | 7.3860 | 1.752x | 80 | 0 | 1.481x |
| screen | RTX 5080 | 96 | 12.0950 | 8.7420 | 1.448x | 96 | 0 | 1.275x |
| confirm | RTX 3080 | 96 | 16.6940 | 9.9160 | 1.718x | 96 | 0 | 1.500x |
| confirm | RTX 4060 Ti | 80 | 12.5440 | 7.2290 | 1.745x | 80 | 0 | 1.533x |
| confirm | RTX 5080 | 96 | 12.0720 | 8.5010 | 1.428x | 96 | 0 | 1.231x |

Of 544 target cases, 544 gained at least 5% and 0 measured slower. The worst paired ratio was 1.231x. The 320 control cases reached 1.012x overall with 44 slower, worst 0.992x.

- screen-RTX_2080_Ti device=NVIDIA GeForce RTX 2080 Ti, cc=75, sms=68, seed=355023, samples=7 (fallback only)
- screen-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355023, samples=7
- screen-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355023, samples=7
- screen-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355023, samples=7
- confirm-RTX_2080_Ti device=NVIDIA GeForce RTX 2080 Ti, cc=75, sms=68, seed=355024, samples=9 (fallback only)
- confirm-RTX_3080 device=NVIDIA GeForce RTX 3080, cc=86, sms=68, seed=355024, samples=9
- confirm-RTX_4060_Ti device=NVIDIA GeForce RTX 4060 Ti, cc=89, sms=34, seed=355024, samples=9
- confirm-RTX_5080 device=NVIDIA GeForce RTX 5080, cc=120, sms=84, seed=355024, samples=9

See [explore](explore/README.md) for early variants and their raw timings. These are separate from the two final sweeps.

## Top 2048 keys

Confirmation only. All other rows are retained in the overall result above.

| GPU | Cases | Before us | After us | Speedup | >=5% | Slower | Worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 64 | 16.9890 | 9.9840 | 1.716x | 64 | 0 | 1.563x |
| RTX 4060 Ti | 48 | 12.7340 | 7.3570 | 1.748x | 48 | 0 | 1.602x |
| RTX 5080 | 64 | 12.0990 | 8.9820 | 1.379x | 64 | 0 | 1.231x |
| Combined | 176 | 12.8110 | 9.0210 | 1.593x | 176 | 0 | 1.231x |

The complete confirmation sweep spans 272 active shapes (12.6040 to 8.5360 us, 1.617x, 0 slower, minimum 1.231x).
