# Reuse BF16 bits and reduce warp-local alternative ranks

Use a Linux checkout at the individual proposed commit, its base
09c65fda636638937e784fccb1ca8e9cc5f32faa, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode logical rows, physical pitch, column count, distribution and requested
alternatives. Time 131072, 151936, 248077 and 262144 tokens at ranks 2, 5, 10 and 20. Include
Gaussian logits, signed-zero ties, a monotonic ramp, peaks concentrated on one stripe and
widely spaced equal peaks. Run one and four columns plus sixteen on the Gaussian grid.
Sampled-only and single-leader columns are controls.

The result CSV keeps both individual times in each arm, their means, pair order and the cold
flag. A flip of zero gives ABBA and one gives BAAB. The oracles column is a count of checked
positions or keys in a case, recorded once per timing pair. The companion audit file lists
successful numerical checks by GPU. Python versions can differ in the last printed decimal
of a geometric mean.

CUDA events bracket graph replay. Before and after are geometric means of per-cell median
microseconds. The paired column uses the median ratio of the two arm means per cell. Strict
substitutes the faster of the two stock times in every pair. Ratios are then geometrically
averaged with equal weight per cell. Counts and floors use the strict metric. The 2% control
regression check uses paired time to avoid charging stock measurement variation as kernel
cost.

Both arms have to match the FP64 host log-softmax within the tolerance in the attached driver
and the independent CPU top list exactly. Compare every result byte with stock, including
disabled rows and unused fields. Untimed checks include a one-element row, nonfinite logits,
padded tails, the maximum token domain and requests beyond the rank limit.

These times cover the complete token_logprobs kernel. The logits projection, text generation
and host serialization are outside the measurement. The code only applies when the request
actually asks for multiple alternatives. The screen also included strip lengths 8 and 16 and
alternative key conversions. The confirmation binary contains the selected pair only.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
