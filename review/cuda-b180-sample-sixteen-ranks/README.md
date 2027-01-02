# Prune sampler tiles at sixteen winners for narrow supports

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

Rows are 131072, 151936, 248077 and 262144. The remaining fields encode partial count, batch,
mode and top-k. Mode 0 is plain BF16 and mode 1 adds a bias, both with 1, 4 and 16 columns.
Mode 2 sets top-p and min-p at 1 and 4 columns. All three are included at caps 2, 4, 8 and 16.
Caps 1, 20, 32, 33 and 64 are reported separately.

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

Independently sort every partial tile and group on the CPU. Compare all retained keys, every
output id, counters, unused workspace and guard regions across arms. Verify each token against
the global host top-k set. The audit includes odd and incomplete tiles, signed zeros, NaNs,
bias, filtered distributions and the full 524288-token limit. The CTest adds 2, 15, 16 and 17
to the padded tie fixture.

Timing isolates the complete ordinary partial kernel. Both arms also feed the stock finalizer
for correctness. This shared helper is also used during speculative verification, which has
separate overhead and is outside these timing claims. The existing singleton branch and
supports above sixteen are controls. The repeated graph contains six partial launches.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
