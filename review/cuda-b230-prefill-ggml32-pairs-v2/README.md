# Share Q4 and Q5 GGML embedding metadata across both nibble planes

Use a Linux checkout at the individual proposed commit, its base
81784a18b6d77000548888f20103f237a53e0a9a, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the combined comparison.

Cases encode width, codec index, token count, id pattern and output offset. Widths are 1536,
2048, 2816, 4096, 5120 and 6144, with 1 to 1025 tokens. Indices 4 through 7 denote Q4_0, Q4_1,
Q5_0 and Q5_1. The 256 initialized ids span both ends of a 248320 or 262144 row table. Modes 0
and 1 choose random and repeated rows after forcing the final and first row. Mode 2 offsets
the output by two BF16 beyond sixteen guard words. Primary means 512 or more fully populated
paired blocks. Transition covers aligned shapes with at least 262144 outputs below that grid.
Test one token count on each side of the 262144, 524288 and 1048576 output boundaries and the
256, 512 and 1024 full-block boundaries. Graphs repeat the production packed launcher 32 times
below 32 tokens, eight below 256 and four beyond.

The result CSV keeps both individual times in each arm, their means, pair order and the cold
flag. A flip of zero gives ABBA and one gives BAAB. The oracles column is a count of checked
positions or keys in a case, recorded once per timing pair. The companion audit file lists
successful numerical checks by GPU. Python versions can differ in the last printed decimal
of a geometric mean.

CUDA events bracket graph replay. Before and after are geometric means of per-cell median
microseconds. The paired column uses the median ratio of the two arm means per cell. Strict
substitutes the faster of the two stock times in every pair. Ratios are then geometrically
averaged with equal weight per cell. Counts and floors use the strict metric. The 2% control
regression check uses paired time to avoid charging stock measurement variation as kernel
cost.

Both arms match every independently decoded host BF16 value. The CPU reads each bit field
separately, reconstructs the stored FP16 scale from its exponent and mantissa and checks
output guards and unchanged ids. The public embedding test adds both sides of the launch
threshold, partial row-end blocks and offset output for every affected format.

This is an isolated gather with random payloads, sampled positive normal scales and a working
set that can remain cached. The timing build instantiates the original packed dispatcher for
eight GGML codecs including both IQ3 and IQ4 layouts and the four 32-value Q4 and Q5 layouts.
Unrelated codecs were excluded from the timing build. The minimum in the synthetic affine
blocks is fixed at 1/32. The two versions were timed separately against the same base with
identical inputs. The revised grid is denser near the boundaries than the initial screen. The
follow-up results on the 3080 are recorded in prior-3080.csv. Separate 1024-block and
short-grid alternatives guided the choice of 512 full blocks. The combined generic launcher
with all seven embedding proposals also compiled under NVCC for SM89. The Q5_0 and Q5_1 high
plane still requires four-byte alignment, as in the existing scalar decode in generic_gemm.cuh
at line 3072 of the measured base. The tests use aligned weight planes. Arbitrarily offset
external weight storage is outside this comparison.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

## Grid boundaries

Each version is measured against the original master. Ratios and losses use the faster
stock repeat. The first row includes every eligible shape of the original proposal on the
expanded grid. Transition also includes partial rows with fewer than 256 full blocks. The
limit is the first token count giving 512 complete blocks. The last three rows focus on
the RTX 3080 when available.

| Confirmation subset | First proposal | Slower | Revised | Slower | Revised floor |
|---|---:|---:|---:|---:|---:|
| all original grids | 1.193x | 286/4704 | 1.114x | 1517/4704 | 0.870x |
| transition grid | 1.174x | 136/1824 | 0.983x | 1401/1824 | 0.870x |
| full grid | 1.206x | 150/2880 | 1.205x | 116/2880 | 0.906x |
| below 256 | 1.143x | 37/336 | 0.984x | 266/336 | 0.889x |
| 256 to 511 | 1.181x | 99/1488 | 0.983x | 1135/1488 | 0.870x |
| 512 to 1023 | 1.204x | 85/1632 | 1.203x | 65/1632 | 0.906x |
| 1024 or more | 1.207x | 65/1248 | 1.208x | 51/1248 | 0.932x |
| below limit | 1.204x | 17/288 | 0.987x | 224/288 | 0.916x |
| at limit | 1.199x | 20/288 | 1.198x | 16/288 | 0.906x |
| above limit | 1.202x | 17/288 | 1.201x | 11/288 | 0.948x |
| Q4_0 | 1.145x | 64/720 | 1.143x | 56/720 | 0.932x |
| Q4_1 | 1.160x | 42/720 | 1.159x | 32/720 | 0.962x |
| Q5_0 | 1.226x | 31/720 | 1.227x | 24/720 | 0.906x |
| Q5_1 | 1.298x | 13/720 | 1.296x | 4/720 | 0.911x |
| 2048 x 128 | 1.039x | 4/8 | 0.987x | 8/8 | 0.973x |
| scattered 2048 x 128 | 1.200x | 0/4 | 0.986x | 4/4 | 0.973x |
| repeated 2048 x 128 | 0.899x | 4/4 | 0.989x | 4/4 | 0.979x |

Across all previously eligible shapes the paired ratio moves from 1.212x to 1.131x. In the 256
to 511 full-block band the first proposal reduced stock time from 2.264 to 1.882 us, 1.203x
paired. The new guard restores stock execution, 2.252 to 2.252 us, 1.000x paired. This trades
away the old gain in 1235/1488 cells that reached 1.05x strict in that band. This also returns
99 previously slower cells to stock execution. The original strict minimum in that band was
0.833x. In the 512 to 1023 block band the paired gain is 1.223x versus 1.223x before the
guard. The paired metric is particularly relevant where the two arms launch the same stock
kernel. Selecting the faster stock repeat depresses the strict ratio even for two identical
paths.

In a separate screen, changing the short path to one quartet per lane or halving block size
also cleared the 3080 issue. In the region below 1024 blocks those versions made 281 and 252
of 2080 cells slower respectively, compared with 148 before the change. The final gate retains
the original paired kernel above its cutoff.

For repeated ids at 2048 by 128 on the RTX 3080 the paired ratio moved from 0.910x to 1.000x,
with the strict floor moving from 0.833x to 0.979x.

| RTX 3080, 2048 by 128, repeated ids | Initial us | Revised us | Initial paired | Revised paired |
|---|---:|---:|---:|---:|
| Q4_0 | 2.228 | 1.920 | 0.971x | 1.000x |
| Q4_1 | 2.048 | 1.882 | 0.929x | 0.999x |
| Q5_0 | 2.396 | 1.984 | 0.841x | 1.000x |
| Q5_1 | 2.364 | 2.168 | 0.902x | 0.999x |

To recompute both versions from the two result files, run python recompute.py.

The earlier short-grid screen is summarized in pilot-comparison.csv. It used seed 17 and
five pairs per cell below the earlier 1024-block pilot cutoff, restricted to aligned shapes
that qualified for the original proposal. simple is the original pair, simplefour uses four
outputs per lane below that cutoff, and simplesmall retains the paired kernel with half as
many threads per short block. The independent 3080 follow-up used seed 91837 and 15 pairs
per cell. Its 2048 by 128 cases are preserved in prior-3080.csv.
