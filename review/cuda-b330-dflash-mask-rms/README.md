# Produce DFlash residual and normalized layer input in one lookup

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

Cases encode features, codec (0 BF16, 1 Q6_G64_FP16, 2 Q8_G32_FP16, 3 FP8), columns per
request, clipped or full mode and batch. Test widths 2, 4, 8, 12 and 16 for 1, 2, 4 and 8
requests across eleven feature widths between 2048 and 8192. Primary cells cover dense rows
throughout and Q6/Q8 through 4096. FP8 and wider quantized rows use the original two launches
as controls. Each graph repeats 12 times.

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

Require exact BF16 residual and RMS outputs, unchanged guards and correct ids, positions and
extents. A host decoder and FP64 RMS check the reference at BF16 tolerance. Check all repeated
masks against the same masked token. The added Op tests cover clipped and full extents, output
alias rejection and declined wide quantization.

Isolated lookup and normalization, no following attention or wall-clock inference. Stock
includes the plain RMS dispatcher with programmatic dependent launch enabled on capable
devices. A version sharing one CTA over four mask columns lost parallelism. Retaining paired
quartets in registers put pressure on wide quantized rows. The selected CTA stages a single
column and limits quantized rows to at most four quartet passes. FP8 conversion was left alone
after losses on that route.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers BF16 at 1.283x strict (14/1760 slower, minimum
0.925x), Q6 at 1.174x strict (10/1120 slower, minimum 0.875x), Q8 at 1.193x strict (2/1120
slower, minimum 0.888x).
