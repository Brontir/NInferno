# Finish up to 256 projected top-sixteen lists on chip

Use a Linux checkout at the individual proposed commit, its base
81784a18b6d77000548888f20103f237a53e0a9a, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode rows, columns, rows per producer, score mode and valid rows. Projected rows are
131072, 151936, 248320 and 262144. Columns are 1, 8, 16, 32, 64 and 128. Modes use ordinary
scores, a reversed id map, and tied scores with an all-NaN column. The producer list width is
1024 rows. Controls cover smaller projected heads, unsorted Q4 and sorted FP32 list inputs at
64 or 128 rows per producer. Graphs repeat the entire production merge dispatcher eight times
through 16 columns or three times above that.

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

A CPU partial sort compares scores and local ids directly before any vocabulary remap. It also
checks every normalized score bit, id, unchanged source key and output and scratch guards. The
repository test adds reversed-map ties in a 65-list head and an incomplete 151936-row head
under graph replay.

This is the merge only. Producers are synthetic and use up to four input patterns across
columns. A projected producer supplies a host-sorted BF16 list with up to 16 live entries.
Inputs include signed zero, NaN and minus infinity normalized at the producer boundary.
Neither the projection nor end-to-end inference is timed. The existing scratch capacity is
unchanged. Earlier two-level packed merging reached 1.076x strict but left 64/360 cells below
stock.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
