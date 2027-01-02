# Map the winning row inside ranked-head argmax

Use a Linux checkout at the individual proposed commit, its base
016320005cffdffbe23c87a0277f0f85c59404f3, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode valid rows, physical stride, columns, data mode and BF16 displacement. The
primary set covers 256 through 8192 aligned rows, including both sides of 1024 and 4096, and 1
to 32 columns. Controls cover displaced and incomplete packets, 8200 through 32768 and 65536
through 131072 rows. Screening brackets one invocation. Confirmation brackets 16 independent
output slots per graph and reports time per invocation to reduce launch and event noise. The
kernel and grid are identical across phases.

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

Require the vocabulary winner from an independent host scan followed by a nonmonotone id map.
Check random values, cutoff ties, both stale and already winning outputs, signed zeros,
arbitrary BF16 payloads and rows of NaNs or negative infinity. Verify unchanged logits and
map. The added Op cases reverse head order and cover tails and padded strides.

The isolated comparison includes stock remapping. No projection or model timings. The map
points to valid device storage under the existing proposal contract. Full vocabulary, unmapped
heads and paths returning candidate distributions receive no claim. The first experiment also
tried multistep reads to 32768 and lost on wide heads. Only a single packet per lane is used
here. The kernel definition moved below the existing tiled implementation to leave that
definition independently editable.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Single-invocation screen: 5.005 to 3.938 us, 1.223x strict, 715/1008 cleared 1.05x, 60 slower
and floor 0.750x. Do not compare absolute timings across replay lengths.
