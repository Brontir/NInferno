# Share the exponential in target log probability updates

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

Valid row counts are 131072, 151936, 248077 and 262144. Physical rows round up to eight, with
sentinel padding. The first two case fields both encode the valid count. Mode 0 is Gaussian
BF16 with standard deviation 3.75, measured at 1, 4, 16 and 64 columns. The controls use 1 and
4 columns. Mode 1 mixes zero signs, 2 is a rising ramp, 3 is near zero and 4 adds sparse
peaks. Four launches per graph.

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

Compare every output bit with the prior kernel. Independently compute each target log
probability by serial FP64 log-softmax over the unpadded BF16 inputs. The host tolerance is
0.00015 plus 0.000003 times the absolute reference, in addition to the required GPU bit
identity. The CTest extension drives alternating rises and falls within each lane across whole
tiles and a partial tail.

This is the known-target operation with finite logits. No gain is inferred for token selection
or end-to-end generation. Inputs of fewer than eight full rounds per lane use only the scalar
tail.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
