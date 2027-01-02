# Unpack signed and asymmetric nibble embeddings in half pairs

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
2816, 4096, 5120 and 6144, with 1 to 2048 tokens. Codec indices are 2 for Q4 G64, 3 for Q5
G64, 4 for U4 G32, 5 for U4 G64, 6 for U4 G128. The 256 initialized ids span both ends of a
248320 or 262144 row table. Modes 0 and 1 choose random and repeated rows after forcing the
final and first row. Mode 2 offsets the output by two BF16 beyond sixteen guard words. Primary
means aligned gathers with 1048576 or more outputs. Graphs repeat the production packed
launcher 32 times below 32 tokens, eight below 256 and four beyond.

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

Both arms match every independently decoded host BF16 value. The CPU reads each bit field
separately, reconstructs the scale and checks output guards and unchanged ids. The public
embedding test adds both sides of the launch threshold, a non-power-of-two width and offset
output for every affected format.

This is an isolated gather with random payloads and a working set that can remain cached. The
timing build instantiates the packed dispatcher for the seven Q3, Q4, Q5 and U4 layouts and
excludes unrelated formats. Stored scales are sampled positive normal numbers. The
262144-output prototype was marginal on a 4090 at 0.993x strict. This version keeps at least
1024 full blocks and uses 128 threads, selected over 64 on the screen. The same threshold and
schedule apply across GPUs and codecs.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The strict confirmation ratios by codec are Q4 G64 1.075x, Q5 G64 1.187x, U4 G128 1.095x, U4
G32 1.096x, U4 G64 1.092x.
