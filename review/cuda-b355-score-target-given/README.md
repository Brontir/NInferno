# Normalize target and reference ids together for causal scoring

Use a Linux checkout at the individual proposed commit, its base
5860d1f0203847c7fbde28cd0f57d7e5bf802da5, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode valid rows, padded pitch, columns, pattern and K. The primary set represents
scoring slabs with 128 or 1024 columns, 131072 through 262144 finite rows and K=32, plus
K=1,8,64 at 131072 rows on tails and 248077 on full slabs. Eight independently generated
columns repeat throughout a slab. Modes cover Gaussian logits, signed zeros, monotonically
increasing logits, near-flat values and periodic peaks. Given rows include missing ids,
duplicates of the target and random ids. Short controls use 1 and 16 columns. Small controls
cover 1,17,255,256,257 and 32768 valid rows. Timings compare the two production kernels
against one fused kernel per replay.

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

Both output arrays must match the independent kernels byte for byte, including negative
infinity. Check every slot against CPU FP64 log-softmax with absolute tolerance 0.00015 plus
0.000003 times magnitude. Check target and supplied ids, the first eight input columns,
padding and canaries. The added test calls all three public operations on an explicit stream
with a padded domain, compares FP32 bit patterns and rejects mismatched or overlapping
outputs.

This is an isolated score-detail optimization. It does not reach the 3x goal on the complete
pair. The benchmark excludes id uploads, forward, CPU validation, any optional additional
reference top K and host transfers. Production submits both outputs after uploading the
supplied ids. A caller requesting both reference extraction and a supplied distribution will
now get the target after reference extraction.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers full at 2.034x strict (0/116 slower, minimum
1.996x), tail at 2.154x strict (0/180 slower, minimum 1.971x).
