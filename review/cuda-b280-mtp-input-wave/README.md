# Remove a block barrier from short MTP input packing

Use a Linux checkout at the individual proposed commit, its base
09c65fda636638937e784fccb1ca8e9cc5f32faa, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode feature width, physical SM count, token count, data mode and BF16 offset. Test
widths 1024, 1026, 1536, 2048, 2560, 2816, 3072, 3074, 3584, 4096, 4608, 5120, 5376, 6144,
7168, 8190 and 8192. Columns are powers of two up to 1024 plus floor(SM count / 2) and both
neighbors. Primary cells cover widths 1024, 2048, 4096 and 8192 inside the first wave. Larger
grids and other widths are controls. Two BF16 input scales, epsilons 1e-6 and 1e-5, an
all-zero row and both 32-byte and four-byte-aligned views are included. Graphs repeat 32 calls
through 64 tokens and 8 calls thereafter.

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

Every output word and guard has to match the current launcher exactly. The CPU independently
sums squares in FP64, normalizes and checks both gain applications and interleaving within
0.4% plus a tiny absolute floor. The public Op tests compare both sides of the wave boundary
with separate offset RMSNorm calls followed by concatenation.

The isolated comparison uses the production dispatch and kernels, with a tensor view carrying
addresses and dimensions and the physical SM count supplied from CUDA in place of the host
device registry. The measurement excludes host lookup and wrapper validation. An initial
unconditional all-width experiment averaged under 5% on the broad grid and slowed some long
calls. This narrower forecast was recorded before retesting. The broader complete-pass
specialization was also screened but had a lower minimum and more losses.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

### Additional confirmation

A separate same-seed run used 937 and eleven pairs with the same wave-boundary grid. It
includes a further machine sample and can repeat GPU types. Keep it separate from the primary
table to avoid giving repeated GPU types extra weight. Recompute the file with `python3
repeat-summary.py > verify-repeat.csv` and compare against repeat-summary.csv.

| GPU | CUDA | Stock us | Proposed us | Paired | Strict | >=1.05x | <1x | Floor |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3060 | 12.8.93 | 1.778 | 1.550 | 1.147x | 1.142x | 45/48 | 0 | 1.040x |
| RTX 3080 | 12.8.93 | 2.132 | 1.863 | 1.144x | 1.140x | 64/64 | 0 | 1.054x |
| RTX 4060 Ti | 12.8.93 | 1.513 | 1.337 | 1.133x | 1.125x | 47/48 | 0 | 1.041x |
| RTX 5080 | 12.8.93 | 1.403 | 1.287 | 1.091x | 1.081x | 39/64 | 5 | 0.953x |
| Pooled | - | 1.691 | 1.501 | 1.127x | 1.120x | 195/224 | 5 | 0.953x |
