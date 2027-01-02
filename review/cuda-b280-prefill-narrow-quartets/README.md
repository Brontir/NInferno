# Reuse Q6 and Q8 quartets on narrow prefill tables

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

Cases encode feature width, native codec (1 for Q6, 2 for Q8), token count, id pattern and a
zero gain flag. Widths 512, 768, 1024, 1152, 1280, 1536, 1792 and 1920 are primary when the
grid supplies at least 512 full blocks. Width 2048 is a bypass control. Counts cover 1 to 2048
with boundary and both neighbors. Patterns 0 and 1 choose random and repeated rows from 512
initialized ids spanning a 248320-row table, forcing the final and first row. Pattern 2
offsets output by one BF16, or two BF16 at 2048. Graphs capture 64, 12 or 4 launcher calls up
to 32, 256 or more tokens respectively.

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

Both arms have to match every BF16 word of a scalar host unpack. The CPU reads each low
nibble, high plane or signed byte independently and reconstructs FP16 scales as powers of two
times integer significands. Check output guards and unchanged ids. The public Op tests cover
1024, 1152 and 1536 features on both sides of the crossover and graph replay with reversed
ids.

Tests call the production embedding launchers directly. Measurements cover CUDA graph
execution of the gather, excluding host validation, model loading and subsequent layers. The
synthetic rows use valid unpadded widths and normal positive scales. The data for narrower
tensors do not imply a gain for wide tables or end-to-end inference.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmed separately by codec. Q6 2.435x strict across 630 primary cells, Q8 2.385x strict
across 630 primary cells.
