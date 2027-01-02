# Ballot draft ids that affect a warp’s token stripes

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

Cases encode valid rows, batch, number of drafts, mode and support. Rows are 131072, 248077
and 262144. Batches are 1 and 4. Use 7 and 15 drafts, adding 1, 4 and 10 at 248077. Sweep 1,
5, 8 and 20 candidates, adding 2, 9 and 64 at 248077. Mode 0 includes committed counts and
presence and frequency penalties. Mode 1 uses bias alone. Modes 2 and 3 use repeated ids and
unadjusted logits at support one and on seven drafts at 248077. Mode 4 is adjusted greedy at
support one. Truncated extents in mode 5 are untimed. Each graph contains three partial
launches with the same inputs. Count resets precede the events. Mode 0 with seven or more
drafts is primary.

The result CSV keeps both individual times in each arm, their means, pair order and the cold
flag. A flip of zero gives ABBA and one gives BAAB. The oracles column is the number of
checked words, keys or ids in a case, recorded once per timing pair. The companion audit file
lists successful numerical checks by GPU. The summary script recomputes all reported groups
from results.csv. Python versions can differ in the last printed decimal of a geometric mean.

CUDA events bracket graph replay. Before and after are geometric means of per-cell median
microseconds. The paired column uses the median ratio of the two arm means per cell. Strict
substitutes the faster of the two stock times in every pair. Ratios are then geometrically
averaged with equal weight per cell. Counts and floors use the strict metric.

Compare every legal partial key with stock including untouched inactive columns. A separate
host calculation ranks the first and final tiles plus every tile containing a preceding draft.
It adds repeated history counts before applying penalties. Both versions also run the grouped
finalizer outside timing and compare every emitted token, anchor, count, length, acceptance
decision, distribution scratch word and ticket. Check token count updates on the host. The
benchmark uses non-sparse finalization with no side columns. The C++ regression exercises the
shared partial kernel through sparse verification. Batch regression cases repeat ids on both
sides of stripe and tile boundaries.

Repeated ids in a single stripe make that warp do more work. Other warps avoid the walk. The
individual speedups depend on support size and prefix length. Excludes emitted token selection
from timing and makes no inference throughput claim. The isolated replay advances the RNG in
place of two other timing arms.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
