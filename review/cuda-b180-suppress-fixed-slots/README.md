# Map token suppression to fixed slots per column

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

Cases encode vocabulary, columns, id count and two unused zeros. Sweep 131072, 248077 and
262144 tokens, 1, 4, 8, 16, 32, 64 and 128 columns and 1, 2, 4, 5, 8, 16, 17 and 33 ids. At 8
or more columns the one-packet lists form the primary group. The multi-packet control includes
one duplicate across packets. A graph replays 24 complete calls, each containing one or more
kernels.

The result CSV keeps both individual times in each arm, their means, pair order and the cold
flag. A flip of zero gives ABBA and one gives BAAB. The oracles column is the number of
checked words, keys or ids in a case, recorded once per timing pair. The companion audit file
lists successful numerical checks by GPU. The summary script recomputes all reported groups
from results.csv. Python versions can differ in the last printed decimal of a geometric mean.

CUDA events bracket graph replay. Before and after are geometric means of per-cell median
microseconds. The paired column uses the median ratio of the two arm means per cell. Strict
substitutes the faster of the two stock times in every pair. Ratios are then geometrically
averaged with equal weight per cell. Counts and floors use the strict metric.

A host oracle applies all edits to a distinct initial fill. Compare the entire logits
allocation including unchanged cells and two 16-word guards. Empty and odd-length lists,
repeated ids in different packets and both row boundaries are included. Added repository cases
straddle four and five slots and incomplete CTA tails.

The result depends strongly on the list length and number of columns. A short list on one or a
few columns can see little benefit or a regression. The operation has no cost when there are
no suppressed ids. The graph repeats idempotent writes and keeps touched lines hot. The timing
excludes host list validation, projection and model throughput.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
