# Unpack complete IQ2 grid entries for prefill embeddings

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
2816, 4096, 5120 and 6144, with 1 to 2048 tokens. Indices 5, 6 and 7 denote IQ2_XXS, IQ2_XS
and IQ2_S respectively. The 256 initialized ids span both ends of a 248320 or 262144 row
table. Modes 0 and 1 choose random and repeated rows after forcing the final and first row.
Mode 2 offsets the output by two BF16. Primary means aligned gathers with 262144 or more
outputs. Graphs repeat the production packed launcher 32 times below 32 tokens, eight below
256 and four beyond.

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

Both arms match every independently decoded host BF16 value. The CPU reads the canonical
magnitude tables, separately parses each bit plane and computes sign parity bit by bit. It
also checks guards and immutable ids. New public Op cases exercise each format at the
threshold, on a non-power-of-two width and at an output offset.

This is an isolated gather with random payloads and positive powers of two for stored scales.
It measures the original packed dispatcher and competing kernels instantiated for the five
K-quant and three IQ2 codecs. Unrelated formats were excluded from the timing build. Replayed
rows can remain cached. The scalar eight-value attempt had a 0.999x strict ratio, including
slower Blackwell cases. In a separate screen of packed signs the 64-thread variant gave the
better floor (0.983x against 0.928x) and qualified for confirmation.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The strict confirmation ratios by codec are IQ2_S 1.496x, IQ2_XS 1.374x, IQ2_XXS 1.366x.
