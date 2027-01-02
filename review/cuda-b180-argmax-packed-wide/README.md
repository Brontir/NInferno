# Reduce contention on large BF16 argmax grids

Use a Linux checkout at the individual proposed commit, its base
4f786813b44c4d2a890b03721daef0129a9a54c7, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks both source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.
The compile flags in the driver include the library's device-link mode for each architecture.

The case fields are valid rows, physical rows, number of columns, mode and offset. Timed
vocabularies are 131072, 151936, 248320 and 262144 with 1, 2, 4, 8, 16 or 32 columns. Mode 0
uses seeded BF16 logits with ties and cycles initial ids through -1, a row past the domain,
the final row and zero. The primary group is mode 0 on eligible grids. Modes 1 and 2 force
cross-tile ties and keep the previous winner respectively. Confirmation adds all-valid
starting ids at 4 through 32 columns on the same input family and on Gaussian logits (modes 6
and 7).

The five case fields are rows, stride or hidden width, columns, mode and auxiliary option.
The result CSV keeps both individual times in each arm, their means, pair order and the cold
flag. A flip of zero gives ABBA and one gives BAAB. The oracles column is the number of
checked positions or ids in a case, recorded once per timing pair. The companion audit file
lists successful numerical checks by GPU. The summary script recomputes all reported groups
from results.csv. Python versions can differ in the last printed decimal of a geometric mean.

CUDA events bracket graph replay. Before and after are geometric means of per-cell median
microseconds. The paired column uses the median ratio of the two arm means per cell. Strict
substitutes the faster of the two stock times in every pair. Ratios are then geometrically
averaged with equal weight per cell. Counts and floors use the strict metric.

Compare every output id to an independent host scan. Extra untimed checks cover arbitrary BF16
patterns, all NaN or negative infinity, opposite signed zeros, odd tails, offset pointers and
poisoned padding. The C++ extension tests both sides of the grid threshold, every partial
eight-wide vector and stale output ids.

The screen compared 1,024, 2,048 and 4,096 rows at eight values per lane and 2,048 at four.
Pooled paired speedups were 1.326x, 1.454x, 1.461x and 1.257x. I froze 2,048 by eight before
confirmation to retain more parallelism and avoid the larger tile’s losses on already correct
winners. Confirmation extracts the actual launch decision for a single token slice. The timed
graph includes one full device kernel. A device copy restores the original ids before every
event pair. The benchmark excludes host validation, model inference and upstream logits.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

For mode 0 across all grid sizes, confirmation gave 1-column 0.944x, 2-column 0.947x, 4-column
1.044x, 8-column 1.226x, 16-column 1.395x, 32-column 1.527x on the strict measure. This
breakdown includes calls that kept the original route.

The companion columns.csv groups confirmation and screening separately by mode 0 column count, regardless of regime. Use check_columns.py to regenerate it. The isolated screen replay skips three rejected timing arms and advances the RNG in their place. The same dispatch code as confirmation is used for both replays. The screen exercised the same conditions in a local wrapper. The numerical arrays are generated on the host. A different C++ standard library may produce a different Gaussian control sample.
