# Stage two lattice transitions per warp in the draft walk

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

Case fields denote 16 candidates, 256 transition entries per step, path length, batch and an
unused zero. Lengths 5 through 15 form the primary group. Batches are 1, 2, 4 and 8. Each
graph contains 25 complete walks. The replay omits rejected comparison arms and advances the
RNG in their place.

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

A serial CPU walk checks every selected id and all sixteen corresponding transition
probabilities for lengths 1 through 15. Unused ranks are filled with NaNs. The new selector
CTest cases cover the first even pair boundary, odd and even intermediate lengths and a
complete final pair for both BF16 and Q4_0 codebooks.

The direct selector handles short paths. The separately reported 1 to 4 step controls
deliberately force this kernel in the harness, where staging can cost time. The transition
scorer and other draft stages are outside the timing. A streamed implementation which read
each pair on demand was slower than staging across every screening board.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
