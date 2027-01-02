# Unpack eight signed Q6 codes in bulk embedding gathers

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

Cases encode width, codec index 1, token count, id pattern and gain flag 0. Widths are 2048,
2816, 3072, 4096, 5120, 5376 and 6144, with 1 to 3072 tokens and explicit neighbors of 256 and
512. The 512 initialized ids span both ends of a 248320 or 262144 row table. Modes 0 and 1
choose random and repeated rows after forcing the final and first row. Mode 2 offsets the
output by one BF16. Primary means aligned gathers with at least 1048576 outputs. Graphs repeat
the production launcher 64 times up to 32 tokens, 12 through 256 and four beyond.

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

Both arms match every independently decoded host BF16 value. The CPU extracts each low nibble,
recovers two upper bits, subtracts 64 above code 31 and reconstructs FP16 scales using integer
fields and ldexp. Check output guards and ids. Added public Op cases straddle the threshold at
D 5120 and cover a graph and a misaligned output.

This measures embedding lookup only. Random scales are positive normal half values. Repeated
graph input can favor cache-resident rows. A preliminary 262144-output cutover gave 1.078x
strict but a 0.794x floor on seven GPUs. This motivated the 2 MiB cutover, frozen before
rerunning both phases with a larger grid.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Across the entire aligned grid from 262144 outputs upward, including the stock-only interval
below the revised threshold, confirmation was 1.073x paired and 1.065x strict on 980 cells.
The prior-size-grid.csv file aggregates modes 0 and 1 for width times tokens at least 262144.
