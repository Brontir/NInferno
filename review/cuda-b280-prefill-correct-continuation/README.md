# Fuse selected hidden correction and scatter after a partial commit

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
verification columns (2, 4, 8, 16 or 32), batch (powers of two through 64), selector pattern
and BF16 offset. Pattern 0 mixes choices, pattern 1 always selects the final column, and
pattern 2 offsets buffers by 17 BF16 words. Width 4097 and offset views run at eight columns
for batches of 4 and 16. Include every timed cell. Graphs repeat the correction 32 times
through batch 8 and 12 times thereafter.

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

Each arm must reproduce a CPU copy on every selected word, each touched or untouched store
slot, guard and both index vectors. Verify the unchanged hidden input at the end of each
width. The public Op tests add short and longer windows with mixed selectors, non-monotone
destination slots and offset storage.

This is an isolated GPU comparison of the two launch sequences, with minimal tensor views and
launcher dispatch from the same base. It excludes the preceding host copy, wrapper validation,
the rest of the commit and model execution. The caller changes only when a terminal partial
commit needs correction. Normal decode and completed chains do not benefit. The full model
integration was not run.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation also checked a faster split baseline that vectorizes the standalone select in
aligned batches of four or more, then launches the unchanged scatter. The single fused call
still measured 1.676x strict across 3270 cells with a 1.066x minimum. This experimental
comparator patch is separate from the proposed caller change. Run packet-replay.py with the
same arguments to produce both comparisons. Recompute the alternative summary by passing
packet-baseline.csv to summarize.py.
