# Merge short ordinary sampler lists before the position-dependent draw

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

Cases encode token domain, partial count, columns, mode and support. Timed domains are 131072,
151936, 248077 and 262144. Modes 0 and 1 use raw and biased logits, with 1, 4 and 16 columns.
Mode 2 uses min-p and top-p filtering with 1 and 4 columns. Primary supports 2, 4, 5, 8, 9, 13
and 16 span both subgroup widths. Controls cover singleton and 20, 32, 33 and 64. Each graph
repeats the entire grouping and draw kernel six times after the original partial launch.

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

Check all active partial and group keys against an independent CPU partial sort and require
the picked id to belong to the CPU top list. The stock and proposed arms must agree on every
workspace byte, picked id and counter. Guards and separate untimed probes cover tails from 257
to 524288, signed-zero ties and NaN mixtures. The public Op tests extend the uneven-group
distribution checks across both subgroup boundaries.

The measurement starts after partial sorting and ends at the published token. It covers the
ordinary sampler. The speculative group caller retains its 32- and 64-way template
instantiations and is outside this timing. In an earlier screen the subgroup change alone cost
about 1 to 2% on wider supports. Loading the draw position earlier addressed that cost. Both
positive and negative cells are retained. The position handoff alone also screened below the
5% threshold.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The first successful sample of each GPU type at each seed participates in the main table.
Further successful same-seed repeats are recorded in repeat.csv and repeat-summary.csv.
Reproduce the latter by passing repeat.csv to summarize.py. These repeats include screen RTX
3080 repeat 045 primary at 1.178x strict, screen RTX 4060 Ti repeat 045 primary at 1.174x
strict, screen RTX 5080 repeat 045 primary at 1.215x strict.

Confirmation by route in by-route.csv covers Adjusted at 1.256x strict (0/420 slower, minimum
1.094x), Filtered at 1.142x strict (0/280 slower, minimum 1.056x), Raw at 1.153x strict (0/420
slower, minimum 1.051x).
