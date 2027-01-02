# Split wide DFlash2 ranking columns into bounded top-16 ranges

Use a Linux checkout at the individual proposed commit, its base
016320005cffdffbe23c87a0277f0f85c59404f3, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode valid rows, physical pitch, columns, pattern and zero. Use domains from 32769 to
262144 including odd lengths. Confirmation adds 202048 and intermediate column counts 3, 5, 7,
9 and 13. The active domain starts at 65536 through 32 columns. Smaller domains and larger
batches up to 120 columns are controls. Patterns 0 and 1 use random values and periodic tied
maxima. Small batches add arbitrary BF16 payloads, signed zeros, displacement by one element
with extra pitch and a final cluster of winners. Each captured graph repeats five times.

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

For every column compare sixteen ids with an independent host insertion sort on ordered pairs
of score and negated row index, mapping NaNs to negative infinity. Compare the returned score
bits and unchanged input and check the scratch boundary in confirmation. The added Op tests
exercise both a one-byte arena and sufficient workspace at the range count transitions.

Measures direct ranking against both GPU launches together. Arena bookkeeping and the head and
selector on either side are outside timing. The screen also tried larger budgets. Limiting the
grid to 64 lists avoids the late crossover on small domains at high column counts. The replay
uses the same fixed choice in isolation. No whole-model speedup is inferred.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
