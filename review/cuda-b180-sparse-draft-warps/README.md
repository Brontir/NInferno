# Look up sparse acceptance probabilities with one warp per draft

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

Cases encode rows, batch, draft count, mode and support. Rows are 131072, 248320 and 262144.
Batches are 1 and 8, plus 4 at 248320, omitting 8 at one step. The draft grid is 1, 4, 7, 10
and 15. Mode 0 picks a reproducible rank among sixteen equally probable proposals, with target
scores decreasing by 0.125 per rank at temperature 0.8. The primary group uses mode 0 at 7, 10
and 15 steps with support 20 or 32. Supports 1 and 5 are controls. At 248320 and seven steps,
modes 1 through 3 add immediate rejection, all accepted and filtered partial extents. Empty
and adjusted greedy checks are untimed. One launch per graph with lengths reset outside
events.

The isolated replay replaces a rejected timing arm with the same RNG advance.
The result CSV keeps both individual times in each arm, their means, pair order and the cold
flag. A flip of zero gives ABBA and one gives BAAB. The oracles column is the number of
input columns in a case, recorded once per timing pair. The companion audit file
lists successful numerical checks by GPU. The summary script recomputes all reported groups
from results.csv. Python versions can differ in the last printed decimal of a geometric mean.

CUDA events bracket graph replay. Before and after are geometric means of per-cell median
microseconds. The paired column uses the median ratio of the two arm means per cell. Strict
substitutes the faster of the two stock times in every pair. Ratios are then geometrically
averaged with equal weight per cell. Counts and floors use the strict metric.

Compare all licensed tokens, lengths, anchors, acceptance and their counts, target support, id
and probability bits, padding and reset counters. An independent host audit checks prefix
equality, the terminal support, rank ordering and forced accept and reject outcomes. The C++
regression covers rank 19 of the target and the final proposal rank with several failure
locations.

The fixed score profile and proposal ranks affect how much work the original scan performs.
Fast early matches can regress. Timing excludes the partial kernel, projection, proposal
generation and model throughput. Sparse supports above 32 are outside this comparison. The
pre-existing missing upper half of the terminal draw has its own correctness patch in #2747.
The wider lookup here supports all 64 entries but leaves the terminal draw untouched.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
