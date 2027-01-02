# Speculative group finalization after #2778

Baseline db862efbeede8ae8f0748396842a24928414847f. Every arm uses those sources and headers.
narrow is #2783 (short group merge), direct is #2784 (singleton commit) and pairgroup applies
both proposals. Each proposal and the combination get their own interleaved measurement of the
same baseline.

The baseline changed inside the speculative sampling code, so these checks rebuild the
complete non-sparse finalization kernel. The support-one commit and the two-to-eight group
merge are disjoint at runtime. Both can still change compiler decisions for the rest of the
kernel.

Short contains supports 2, 5 and 8. Singleton is support 1. These match the original primary
splits. Wide includes all tested supports above eight. This grid reaches supports 33 and 64 as
non-sparse controls. It does not exercise the sparse-proposal acceptance branch. The launch
uses 512 threads at 256 or more group CTAs and 1024 below that threshold.

## Same cases on each GPU

### narrow on short

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 12.8.93 | 10.835 | 8.889 | 1.219x | 1.211x | 192/192 | 0 | 1.125x |
| RTX 4070 Ti | 12.8.93 | 9.432 | 7.770 | 1.215x | 1.203x | 189/192 | 2 | 0.978x |
| RTX 4090 | 12.8.93 | 6.665 | 5.653 | 1.180x | 1.167x | 192/192 | 0 | 1.100x |
| RTX 5080 | 12.8.93 | 9.763 | 7.689 | 1.269x | 1.258x | 192/192 | 0 | 1.134x |
| RTX 5090 | 12.8.93 | 7.073 | 5.642 | 1.253x | 1.243x | 192/192 | 0 | 1.133x |
| Pooled | - | 8.600 | 7.011 | 1.227x | 1.216x | 957/960 | 2 | 0.978x |

Lowest strict ratio at RTX 4070 Ti case `262144_1_1_1_5`.

### direct on singleton

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 12.8.93 | 5.559 | 4.978 | 1.113x | 1.103x | 79/80 | 0 | 1.043x |
| RTX 4070 Ti | 12.8.93 | 4.543 | 4.076 | 1.111x | 1.097x | 78/80 | 0 | 1.046x |
| RTX 4090 | 12.8.93 | 3.938 | 3.504 | 1.124x | 1.107x | 80/80 | 0 | 1.050x |
| RTX 5080 | 12.8.93 | 5.172 | 4.657 | 1.110x | 1.095x | 78/80 | 0 | 1.024x |
| RTX 5090 | 12.8.93 | 3.969 | 3.461 | 1.145x | 1.133x | 80/80 | 0 | 1.085x |
| Pooled | - | 4.592 | 4.091 | 1.121x | 1.107x | 395/400 | 0 | 1.024x |

Lowest strict ratio at RTX 5080 case `131072_4_15_3_1`.

### pairgroup on short

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 12.8.93 | 10.813 | 8.917 | 1.212x | 1.204x | 192/192 | 0 | 1.120x |
| RTX 4070 Ti | 12.8.93 | 9.441 | 7.807 | 1.209x | 1.199x | 191/192 | 1 | 0.926x |
| RTX 4090 | 12.8.93 | 6.650 | 5.672 | 1.171x | 1.160x | 192/192 | 0 | 1.100x |
| RTX 5080 | 12.8.93 | 9.748 | 7.700 | 1.265x | 1.255x | 192/192 | 0 | 1.131x |
| RTX 5090 | 12.8.93 | 7.065 | 5.643 | 1.251x | 1.242x | 192/192 | 0 | 1.126x |
| Pooled | - | 8.589 | 7.029 | 1.221x | 1.211x | 959/960 | 1 | 0.926x |

Lowest strict ratio at RTX 4070 Ti case `248320_4_1_3_5`.

### pairgroup on singleton

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3080 | 12.8.93 | 5.551 | 5.020 | 1.106x | 1.095x | 70/80 | 0 | 1.037x |
| RTX 4070 Ti | 12.8.93 | 4.537 | 4.108 | 1.104x | 1.087x | 73/80 | 0 | 1.023x |
| RTX 4090 | 12.8.93 | 3.932 | 3.507 | 1.121x | 1.107x | 78/80 | 0 | 1.024x |
| RTX 5080 | 12.8.93 | 5.173 | 4.663 | 1.110x | 1.095x | 75/80 | 0 | 1.033x |
| RTX 5090 | 12.8.93 | 3.966 | 3.467 | 1.142x | 1.132x | 80/80 | 0 | 1.088x |
| Pooled | - | 4.587 | 4.108 | 1.116x | 1.103x | 376/400 | 0 | 1.023x |

Lowest strict ratio at RTX 4070 Ti case `248320_4_15_0_1`.

## All regimes

| Variant | Regime | Paired | Strict | >=1.05x | <1x | Floor | Lowest paired GPU |
|---|---|---:|---:|---:|---:|---:|---|
| narrow | short | 1.227x | 1.216x | 957/960 | 2 | 0.978x | RTX 4090 1.180x |
| narrow | singleton | 0.997x | 0.984x | 0/400 | 299 | 0.933x | RTX 4070 Ti 0.994x |
| narrow | wide | 0.996x | 0.989x | 0/1520 | 1082 | 0.905x | RTX 5090 0.988x |
| direct | short | 0.997x | 0.990x | 0/960 | 763 | 0.920x | RTX 4090 0.993x |
| direct | singleton | 1.121x | 1.107x | 395/400 | 0 | 1.024x | RTX 5080 1.110x |
| direct | wide | 0.998x | 0.991x | 0/1520 | 1245 | 0.886x | RTX 3080 0.995x |
| pairgroup | short | 1.221x | 1.211x | 959/960 | 1 | 0.926x | RTX 4090 1.171x |
| pairgroup | singleton | 1.116x | 1.103x | 376/400 | 0 | 1.023x | RTX 4070 Ti 1.104x |
| pairgroup | wide | 0.995x | 0.989x | 0/1520 | 1124 | 0.887x | RTX 5090 0.990x |

For direct the original control combines the short and wide sets. Keeping them separate makes
any change on the short-list path visible. Narrow already has a distinct singleton control.
Pairgroup retains support 9 and higher as its control.


## Sensitivity to the new baseline

- narrow on short has 1.283x strict on 512 and 1.166x strict on 1024.
- direct on singleton has 1.090x strict on 512 and 1.120x strict on 1024.
- pairgroup on short has 1.279x strict on 512 and 1.162x strict on 1024.
- pairgroup on singleton has 1.082x strict on 512 and 1.118x strict on 1024.
- narrow at supports 33 and 64 has 0.990x paired and 0.996x paired respectively.
- direct at supports 33 and 64 has 0.999x paired and 0.999x paired respectively.
- pairgroup at supports 33 and 64 has 0.990x paired and 0.996x paired respectively.

The table gives paired speedups for the wide controls and register counts per thread for the 1024-thread instantiation. The 512-thread counts are in ptxas.csv.

| GPU | Support | narrow | direct | pairgroup | Stock / narrow / direct / pairgroup registers |
|---|---|---:|---:|---:|---|
| RTX 3080 | 33 | 0.998x | 0.998x | 0.999x | 52 / 54 / 52 / 54 |
| RTX 3080 | 64 | 1.001x | 0.998x | 1.000x | 52 / 54 / 52 / 54 |
| RTX 4070 Ti | 33 | 0.998x | 0.998x | 0.997x | 52 / 54 / 52 / 54 |
| RTX 4070 Ti | 64 | 1.001x | 0.999x | 0.999x | 52 / 54 / 52 / 54 |
| RTX 4090 | 33 | 0.998x | 0.997x | 0.996x | 52 / 54 / 52 / 54 |
| RTX 4090 | 64 | 1.001x | 0.999x | 0.998x | 52 / 54 / 52 / 54 |
| RTX 5080 | 33 | 0.989x | 1.002x | 0.990x | 63 / 59 / 61 / 58 |
| RTX 5080 | 64 | 0.988x | 1.001x | 0.990x | 63 / 59 / 61 / 58 |
| RTX 5090 | 33 | 0.966x | 1.001x | 0.968x | 63 / 59 / 61 / 58 |
| RTX 5090 | 64 | 0.990x | 1.000x | 0.991x | 63 / 59 / 61 / 58 |

Support 33 is a weaker case on the RTX 5090. The short-merge change and its combination both
lose time there despite using fewer registers and spilling none. The wide path retains its
baseline algorithm. The timings alone cannot distinguish scheduling, branch layout or other
compiler effects.

For 1024 the compiler reported these registers per thread, stock 52 to 63, narrow 54 to 59,
direct 52 to 61, pairgroup 54 to 58. No spills were reported.

For 512 the compiler reported these registers per thread, stock 52 to 63, narrow 54 to 59,
direct 52 to 61, pairgroup 54 to 58. No spills were reported.

## Separate control repeat

Seed 16547 and 19 randomized pairs were run on the full 576-case grid. Each device passed the
group audits. These results remain separate from the seed 937 tables. Only the two
wide controls are shown. Each entry gives the paired ratio and then the lowest strict ratio
across 32 cases at support 33 or 80 at support 64.

| GPU | Support | narrow paired / floor | direct paired / floor | pairgroup paired / floor |
|---|---|---:|---:|---:|
| RTX 3080 | 33 | 0.999x / 0.986x | 0.999x / 0.986x | 0.999x / 0.977x |
| RTX 3080 | 64 | 1.001x / 0.988x | 1.000x / 0.984x | 1.001x / 0.976x |
| RTX 5080 | 33 | 0.987x / 0.950x | 1.001x / 0.985x | 0.989x / 0.958x |
| RTX 5080 | 64 | 0.987x / 0.944x | 1.002x / 0.975x | 0.991x / 0.955x |
| RTX 5090 | 33 | 0.964x / 0.929x | 1.002x / 0.965x | 0.972x / 0.937x |
| RTX 5090 | 64 | 0.990x / 0.929x | 1.002x / 0.974x | 0.991x / 0.943x |

At support 33 on the RTX 5090, all 32 cases were slower under the strict metric for narrow and
for pairgroup in both runs. The paired ratios also moved in the same direction. Direct alone
remained close to baseline on this control. This cost can matter for workloads dominated by
wide lists on that GPU.

See repeat-controls.csv for paired and strict means, loss counts and worst cases. To
regenerate one device, use replay.py with seed 16547 and 19 pairs. Pass the GPU label,
compiler version and resulting CSV file to summarize.py, for example python3 summarize.py
RTX_5090 12.8.93 repeat.csv.

## Protocol and limits

Cases encode token domain, batch rows, draft count, score mode, support. Domains are 131072,
151936, 248320, 262144 and 524288. Batches have one or four rows, draft count is 1, 7 or 15
and support is 1, 2, 5, 8, 9, 20, 32, 33 or 64. Support 2, 9 and 33 run with seven drafts. The
largest domain and all-tie mode each use one row and seven drafts. Modes 0 through 3 are a
dominant partial, repeated negative scores, all ties and adjusted scores.

The CPU ranks the complete synthetic input lists, including ties above 65536. For supports
above one it checks every active group rank, untouched padding and original partials. Each
selected token must be in the CPU support. The four variants agree on emitted state and the
workspace tail, including reset counters. These measurements exclude partial generation,
sparse proposals and model inference.

Seed 937, 576 timed cases per GPU per variant, eleven randomized ABBA or BAAB pairs per case.
CUDA events time graph replay of four launches and the sample is divided by four. The order of
the three variants within a case is fixed. Each has a fresh baseline arm. The same seed as the
initial confirmation is intentional for the regression check. All inputs are synthetic.

Stock and proposed times are geometric means of per-case median microseconds. Paired uses the
median pair ratio of the two arm means per case. Strict uses the faster stock repeat in each
pair divided by the proposed mean, then takes the median. Both ratios use an equal-weight
geometric mean across cases. Counts and floors are strict. Control regression checks use
paired ratios to avoid charging stock repeat noise as kernel cost. Slower individual cells
remain in every summary.

Only the standalone harness ran on the GPUs. The updated repository tests passed local MSVC
syntax checking with a test-only shim for two existing GNU atomic builtins. No full CTest or
end-to-end inference run is claimed.

## Reproduce

The arguments are a local NInferno repository containing the baseline commit, a CUDA target
such as 86, 89 or 120a, the seed and the number of pairs. Running with the repository argument
alone verifies all input hashes. Patches contain only the measured source files. The script
creates an isolated temporary directory and leaves the checkout unchanged.

~~~sh
python3 replay.py /path/to/NInferno 89 937 11 > repeat.csv
python3 summarize.py > check.csv
diff -u summary.csv check.csv
~~~

The first command prints the raw pairs for one GPU. The second recomputes the archived summary
from results.csv, which adds GPU, CUDA and phase columns to all archived pairs. See audits.csv
for completed runs, ptxas.csv for compiled resource counts and summary.csv for per-GPU path,
support and mode splits.
