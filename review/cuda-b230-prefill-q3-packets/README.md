# Decode eight signed Q3 embedding codes per packet

Use a Linux checkout at the individual proposed commit, its base
81784a18b6d77000548888f20103f237a53e0a9a, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode width, codec index, token count, id pattern and output offset. Widths are 2048,
2816, 4096, 5120 and 6144, with 1 to 1024 tokens. Codec indices are 0 for Q3 G64, 1 for Q3
G128. The 256 initialized ids span both ends of a 248320 or 262144 row table. Modes 0 and 1
choose random and repeated rows after forcing the final and first row. Mode 2 offsets the
output by two BF16 beyond sixteen guard words. Primary means aligned gathers with 262144 or
more outputs. Graphs repeat the production packed launcher 32 times below 32 tokens, eight
below 256 and four beyond.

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

Both arms match every independently decoded host BF16 value. The CPU reconstructs the FP16
scale from exponent and integer mantissa and expands each code separately. It checks output
guards and unchanged ids. The public embedding test adds both sides of the launch threshold, a
non-power-of-two width and two offsets for every affected format.

This is an isolated gather with random payloads, sampled positive normal scales and a working
set that can remain cached. The timing build instantiates the original packed dispatcher for
the seven Q3, Q4, Q5 and U4 layouts and excludes unrelated formats. The direct screen also
includes a 64-thread alternative. The 128-thread launch was selected in the preceding
exploratory run and is constant across GPUs. The weakest screen was the RTX 5090 at 1.046x
strict, with 29 of 140 cells slower and a minimum of 0.851x. The separate confirmation set
uses other GPUs.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The strict confirmation ratios by codec are Q3 G128 1.268x, Q3 G64 1.268x.
