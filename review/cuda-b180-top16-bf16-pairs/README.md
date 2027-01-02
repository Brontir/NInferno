# Read adjacent BF16 pairs in the top-16 proposal search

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

Valid rows are 131072, 151936, 248320 and 262144. Columns are 1, 4, 8, 15 and 32. The second
field is the physical pitch. Mode 0 uses seeded BF16 logits with ties and is primary. Mode 1
also puts equal maxima at every 1024th row plus three. Five complete launches per graph.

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

An independent host ordering checks all sixteen ids and the original FP32 score bits of both
arms. Audit inputs include repeated values, signed zero, arbitrary BF16 patterns including
NaNs, collisions, odd lengths and unaligned addresses. The CTest addition crosses a pair
boundary with a poisoned padded row, dense ties and clustered winners.

Paired reads change which rows compete in a stripe. An individual collision pattern can
require additional rescans, so the results include every slow cell. The benchmark isolates the
complete top-16 kernel and excludes the upstream projection and subsequent selector.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
