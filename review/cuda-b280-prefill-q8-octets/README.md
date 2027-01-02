# Unpack Q8 prefill words into four exact half pairs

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

Cases encode feature width, native codec index 2, token count, id pattern and a zero gain
flag. Widths 2560, 2816, 3072, 3584, 4096, 5376 and 6144 are primary at 2048 or more full
blocks. Widths 2048 and 5120 are bypass controls. Counts range from 1 to 3072 and include both
neighbors of the 1024- and 2048-block thresholds. Patterns 0 and 1 choose random and repeated
rows from 512 initialized ids spanning a 248320- or 262144-row table, forcing the final and
first row. Pattern 2 offsets output by one BF16, or two at 2048. Graphs capture 64, 12 or 4
launcher calls up to 32, 256 or more tokens respectively.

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

Both arms have to match every BF16 word of a scalar host unpack. The CPU sign-extends each
code and reconstructs FP16 scales as powers of two times integer significands. Verify
untouched ids and guard regions. The Op tests cover 2816, 4096 and 5376 features around the
cut-over, graph replay with reversed ids and an 8-byte output offset.

These tests call the production embedding launchers directly. Timings cover CUDA graph
execution of the gather. They exclude validation, loading and subsequent layers. The synthetic
rows use valid unpadded widths and normal positive scales. The full results include isolated
slower primary cells even at the higher grid requirement. A smaller CTA and a direct halfword
scale load were also screened.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The previous 2 MiB version scored 1.107x strict over 540 primary cells with 62 losses and a
0.897x floor. In the 1024 to 2047 full-block interval it scored 1.072x strict across 240 cells
with 51 losses, including 15/48 slower cells on the 3080. The proposed path leaves that entire
interval unchanged. The new grid adds points around the higher threshold and extends to 3072
tokens. See previous-threshold.csv for the original confirmation broken down by interval.
