# Bound raw log probability leaders with warp champions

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

Valid counts are 131072, 151936, 248077 and 262144. The case fields encode valid count, padded
physical stride, columns, mode and requested alternatives. Mode 0 is Gaussian BF16 with
standard deviation 3.75 at 1, 4 and 16 columns. At 1 and 4 columns the controls also include
mode 1 signed zero, 2 rising ramps, 3 tied high logits 1024 ids apart, 4 sparse peaks. Four
full launches per graph. Mode 0 with five or twenty requested alternatives is primary. The
isolated replay omits the rejected comparator and advances its RNG draws.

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

Every result byte must match stock, including disabled rows and unused fields. A separate
serial FP64 log-softmax and descending CPU order check all ids, sampled values and reported
alternatives. The finite reference tolerance is 0.00015 plus 0.000003 times the absolute
reference, in addition to strict bit equality with stock. The audit includes short domains,
tails, ties, NaNs, signed zero, infinities, out-of-range samples, disabled reporting, a cap
above 20 and the maximum 2^20 token domain. The added CTest places twenty equal leaders in one
lane, one warp or distinct warps.

The main risk is an adversarial set of top logits concentrated on a single 1,024-stride lane.
A failed certificate performs an additional scan before radix refinement. The collision
controls quantify that cost. The earlier attempt using only the discarded-key ceiling often
overflowed the short list at 20 alternatives. This version limits the list with an
independent, provably attainable floor. This measures raw probability reporting only.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
