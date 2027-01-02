# Copy selected MTP hidden columns in aligned packets on covered grids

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

Cases encode hidden width (2048, 2560, 2816, 3072, 4096, 4608, 5120, 6144, 8192 or 4097),
verification columns (2, 4, 8, 16 or 32), batch, selector mode and 100 times the device SM
count plus the BF16 offset. Batches cover 1, 2, 4, 8, 16, 32, 64, 96, 128, 160, 192 and both
neighbors of the dispatch threshold when in range. Mode 0 mixes choices, 1 selects the last
column, 2 offsets buffers by 17 BF16 words and 3 uses negative and past-end selectors. Width
4097 and modes 2 and 3 run at eight columns for batches of 4 and 16. The primary group uses
modes 0 and 1 on packet grids. Graphs repeat the launch 32 times through batch 8 and 12 times
thereafter.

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

Both arms must reproduce every BF16 word of a CPU selection on arbitrary bit patterns. Guard
regions, inputs and selectors must remain unchanged, and invalid selectors must leave the
corresponding output row untouched. Public Op tests cross both sides of the device-dependent
threshold with width 4096 and a 4097-feature scalar control.

Measured the actual selector kernel and extracted launch policy with minimal tensor views and
an SM count supplied by the CUDA runtime. The graph comparison excludes the host device_class
lookup, validation, neighboring operations and any scatter. Small decode batches retain the
original path. This gain applies only where the standalone operation reaches sufficient
coverage.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Tradeoff in one-wave-summary.csv. An earlier one-wave experiment exercised a different GPU
pool and a shorter batch grid through 128, with the same two seeds. The removed interval
between one and two complete waves averaged 1.113x strict across 1100 confirmation cells but
67 slowed. On RTX 5080 this interval had 67/270 regressions and a 0.964x floor. The higher
threshold leaves both wins and losses in that interval on stock. This diagnostic is outside
the proposed measurements.
