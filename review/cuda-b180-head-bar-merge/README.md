# Merge sampled head seeds in eight warps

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

Rows and hidden widths are (248320, 2048), (262144, 3840), (262144, 2816) and (196608, 4096).
Columns are 1, 4, 8, 16, 24 and 32. Mode 0 is greedy, 1 samples 20, 2 samples 64, 3 samples 64
with counts, suppression and a soft cap. The primary group uses modes 1 through 3 with five
launches per graph. Cold tests use one launch at 4 and 16 columns including greedy. Synthetic
per-turn keys, BF16 weights and activations isolate ranking and the dot products. The isolated
replay omits rejected timing arms and advances the RNG in their place.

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

The independent CPU check scores the within-thread lists and stable-sorts all 1,024 keys.
Separately instrumented copies of both kernels must return the same seed at every rank. The
uninstrumented kernels must agree on every bar and norm bit. Coverage includes odd caps,
signed and equal keys, suppression, count penalties, partial domains, exhausted lists and K
tails. The CTest extension exercises caps immediately around 32 and 64.

An initial preflight stopped at two equal keys in the same thread. The CPU insertion shifted a
whole suffix while the shipping shortlist displaces only strictly smaller keys. I corrected
that input-order assumption and added direct GPU-to-GPU seed capture before screening. The
measured kernel did not change. The cap-one control shares code generation and has its own
cost. The cold control evicts with a 128 MiB write before every graph.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
