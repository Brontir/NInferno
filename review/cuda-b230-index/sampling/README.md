# Masked partial top-k after #2778

Baseline db862efbeede8ae8f0748396842a24928414847f. Every arm uses those sources and headers.
blank is #2793 (skip empty tiles), maskall is #2796 (compact BF16 keys) and maskjoin applies
both proposals. Each proposal and the combination get their own interleaved measurement of the
same baseline.

The new baseline replaces the adjusted top-eight warp sort in the speculative path and changes
the shared compact tile merge. Ordinary adjusted lists still use the FP32 tile merge above
support one. A three-way merge first votes for an empty tile, then uses the compact sort only
for pure masks on nonempty tiles. Bias or count penalties keep the adjusted ordering on those
tiles. This preserves the staged-mask acquire and the distinct singleton layouts.

Sparse is modes 0, 1, 2 and 5 with support above one. Dense is 3 and 4 above one. These match
the original primary splits. Controls isolate singleton, unmasked and bias-only launches. The
support split at eight separates the range of the new speculative warp sort. A mask populated
everywhere cannot skip a tile and exercises the cost of the empty vote.

## Same cases on each GPU

### blank on sparse

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 12.8.93 | 83.071 | 23.207 | 3.581x | 3.576x | 360/360 | 0 | 1.643x |
| RTX 3080 | 12.8.93 | 38.398 | 13.668 | 2.812x | 2.804x | 360/360 | 0 | 1.171x |
| RTX 4060 Ti | 12.8.93 | 48.367 | 14.975 | 3.230x | 3.223x | 360/360 | 0 | 1.442x |
| RTX 4070 Ti | 12.8.93 | 27.840 | 9.810 | 2.839x | 2.827x | 360/360 | 0 | 1.085x |
| RTX 4090 | 12.8.93 | 15.502 | 7.166 | 2.164x | 2.154x | 351/360 | 1 | 0.981x |
| RTX 5070 Ti | 12.8.93 | 43.180 | 17.354 | 2.488x | 2.483x | 360/360 | 0 | 1.137x |
| RTX 5090 | 12.8.93 | 10.755 | 5.737 | 1.877x | 1.862x | 343/360 | 7 | 0.971x |
| Pooled | - | 31.522 | 11.872 | 2.656x | 2.647x | 2494/2520 | 8 | 0.971x |

Lowest strict ratio at RTX 5090 case `151936_0_1_1_5`.

### maskall on dense

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 12.8.93 | 85.850 | 50.476 | 1.701x | 1.699x | 180/180 | 0 | 1.277x |
| RTX 3080 | 12.8.93 | 39.247 | 23.511 | 1.669x | 1.665x | 180/180 | 0 | 1.252x |
| RTX 4060 Ti | 12.8.93 | 49.426 | 28.810 | 1.716x | 1.712x | 180/180 | 0 | 1.293x |
| RTX 4070 Ti | 12.8.93 | 28.379 | 16.811 | 1.688x | 1.684x | 180/180 | 0 | 1.282x |
| RTX 4090 | 12.8.93 | 15.772 | 9.983 | 1.581x | 1.575x | 180/180 | 0 | 1.167x |
| RTX 5070 Ti | 12.8.93 | 43.783 | 30.847 | 1.420x | 1.417x | 180/180 | 0 | 1.159x |
| RTX 5090 | 12.8.93 | 10.900 | 8.174 | 1.333x | 1.321x | 180/180 | 0 | 1.054x |
| Pooled | - | 32.159 | 20.353 | 1.580x | 1.575x | 1260/1260 | 0 | 1.054x |

Lowest strict ratio at RTX 5090 case `131072_1_4_4_5`.

### maskjoin on sparse

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 12.8.93 | 83.510 | 20.671 | 4.040x | 4.035x | 360/360 | 0 | 1.664x |
| RTX 3080 | 12.8.93 | 38.385 | 11.784 | 3.258x | 3.250x | 360/360 | 0 | 1.160x |
| RTX 4060 Ti | 12.8.93 | 48.395 | 13.429 | 3.605x | 3.597x | 360/360 | 0 | 1.351x |
| RTX 4070 Ti | 12.8.93 | 27.835 | 8.582 | 3.244x | 3.233x | 360/360 | 0 | 1.111x |
| RTX 4090 | 12.8.93 | 15.502 | 6.146 | 2.523x | 2.511x | 354/360 | 3 | 0.977x |
| RTX 5070 Ti | 12.8.93 | 43.173 | 15.996 | 2.699x | 2.693x | 360/360 | 0 | 1.140x |
| RTX 5090 | 12.8.93 | 10.740 | 5.259 | 2.043x | 2.027x | 348/360 | 6 | 0.968x |
| Pooled | - | 31.538 | 10.547 | 2.991x | 2.981x | 2502/2520 | 9 | 0.968x |

Lowest strict ratio at RTX 5090 case `151936_0_1_1_5`.

### maskjoin on dense

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 12.8.93 | 86.146 | 50.183 | 1.716x | 1.714x | 180/180 | 0 | 1.282x |
| RTX 3080 | 12.8.93 | 39.257 | 23.359 | 1.681x | 1.677x | 180/180 | 0 | 1.273x |
| RTX 4060 Ti | 12.8.93 | 49.401 | 28.590 | 1.728x | 1.725x | 180/180 | 0 | 1.278x |
| RTX 4070 Ti | 12.8.93 | 28.394 | 16.724 | 1.698x | 1.694x | 180/180 | 0 | 1.282x |
| RTX 4090 | 12.8.93 | 15.776 | 9.924 | 1.590x | 1.583x | 180/180 | 0 | 1.176x |
| RTX 5070 Ti | 12.8.93 | 43.793 | 30.906 | 1.417x | 1.413x | 180/180 | 0 | 1.151x |
| RTX 5090 | 12.8.93 | 10.901 | 8.205 | 1.329x | 1.316x | 178/180 | 0 | 1.000x |
| Pooled | - | 32.179 | 20.279 | 1.587x | 1.581x | 1258/1260 | 0 | 1.000x |

Lowest strict ratio at RTX 5090 case `131072_1_4_3_5`.

## All regimes

| Variant | Regime | Paired | Strict | >=1.05x | <1x | Floor | Lowest paired GPU |
|---|---|---:|---:|---:|---:|---:|---|
| blank | sparse | 2.656x | 2.647x | 2494/2520 | 8 | 0.971x | RTX 5090 1.877x |
| blank | dense | 0.997x | 0.993x | 0/1260 | 1012 | 0.882x | RTX 5090 0.993x |
| blank | singleton | 1.205x | 1.196x | 649/1344 | 409 | 0.896x | RTX 5090 1.117x |
| blank | unmasked | 1.004x | 0.999x | 0/630 | 414 | 0.947x | RTX 5090 1.000x |
| blank | bias_only | 0.985x | 0.981x | 0/630 | 626 | 0.892x | RTX 3060 0.981x |
| maskall | sparse | 1.467x | 1.463x | 1890/2520 | 447 | 0.961x | RTX 5090 1.299x |
| maskall | dense | 1.580x | 1.575x | 1260/1260 | 0 | 1.054x | RTX 5090 1.333x |
| maskall | singleton | 1.101x | 1.094x | 788/1344 | 312 | 0.902x | RTX 4090 1.064x |
| maskall | unmasked | 1.005x | 1.000x | 0/630 | 334 | 0.929x | RTX 5070 Ti 1.001x |
| maskall | bias_only | 0.999x | 0.996x | 0/630 | 406 | 0.921x | RTX 4090 0.998x |
| maskjoin | sparse | 2.991x | 2.981x | 2502/2520 | 9 | 0.968x | RTX 5090 2.043x |
| maskjoin | dense | 1.587x | 1.581x | 1258/1260 | 0 | 1.000x | RTX 5090 1.329x |
| maskjoin | singleton | 1.264x | 1.255x | 994/1344 | 186 | 0.905x | RTX 5090 1.179x |
| maskjoin | unmasked | 1.006x | 1.002x | 1/630 | 311 | 0.963x | RTX 5070 Ti 1.002x |
| maskjoin | bias_only | 0.986x | 0.982x | 0/630 | 620 | 0.897x | RTX 3060 0.981x |

## Original controls and bias-only cost

- blank paired controls include full 0.997x, plain 0.994x, singleton 1.205x.
- maskall paired controls include sparse 1.669x, biased 0.998x, plain 1.005x, singleton 1.101x.

The original blank plain control pools unmasked and bias-only modes. The original maskall
biased control pools bias with and without a mask. Both include supports above one. The table
above splits out bias without a mask. The empty-tile vote never runs in that case, yet its
presence changes the generated kernel. Treat the observed cost on this control as a tradeoff
for bias-heavy traffic. The measurements do not identify a single compiler cause.


## Sensitivity to the new baseline

- blank on sparse has 2.528x strict on ordinary and 2.771x strict on spec.
- maskall on dense has 1.615x strict on ordinary and 1.536x strict on spec.
- maskjoin on sparse has 2.939x strict on ordinary and 3.023x strict on spec.
- maskjoin on dense has 1.627x strict on ordinary and 1.537x strict on spec.
- blank on sparse at supports 5 and 8 has 2.386x strict for ordinary and 2.305x for speculative.
- maskall on dense at supports 5 and 8 has 1.537x strict for ordinary and 1.259x for speculative.
- maskjoin on sparse at supports 5 and 8 has 2.686x strict for ordinary and 2.403x for speculative.
- maskjoin on dense at supports 5 and 8 has 1.546x strict for ordinary and 1.259x for speculative.

The RTX 5090 loses several individual sparse cases. The lowest ratios include a one-column
ordinary draw at support five with both a scattered mask and a bias. At that size the kernel
already has very little work. All such cases remain in the primary groups.

For ordinary the compiler reported these registers per thread, stock 40, blank 38 to 40,
maskall 40, maskjoin 38. No spills were reported.

For speculative the compiler reported these registers per thread, stock 40, blank 36, maskall
40, maskjoin 36. No spills were reported.

## Protocol and limits

Cases encode token domain, speculative flag, columns, mask mode, support. Domains are 131072,
151936, 248077 and 262144. Ordinary batches use 1, 4 and 8 columns. One speculative row uses
4, 8 and 16 columns. Support is 1, 5, 20 or 64 with 8, 32 and 33 added at 248077. Modes 0 and
1 scatter 64 random allowed ids plus the last id. Mode 1 also uses bias. Mode 2 admits a
1024-token interval plus the last id. Modes 3, 4 and 5 allow roughly half, all or the first
token. Modes 6 and 7 remove the mask, with bias for 7.

A host partial sort checks every active key. Full workspace, canaries, counters and release
flags agree with the baseline for each variant, including masks with nonzero padding, both NaN
signs and signed zeros. Additional untimed domains are 257, 513, 1539 and 16385. Inputs use
device-resident masks with the release epoch already visible. No mapped-memory latency or
final selection is measured.

Seed 937, 912 timed cases per GPU per variant, eleven randomized ABBA or BAAB pairs per case.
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
