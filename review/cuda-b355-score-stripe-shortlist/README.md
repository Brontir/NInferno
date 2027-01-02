# Bound the causal score shortlist by exact stripe winners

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

Cases encode valid rows, padded pitch, columns, logit pattern and K. The primary set covers
131072 through 262144 finite BF16 rows and 128 or 1024 score columns. K=32 is the CLI default.
Include K=1,8,64 at 131072 rows and 128 columns, and for ordinary full tiles at 248077. Eight
independently generated columns repeat throughout each tile. Modes 0 and 4 are Gaussian and
periodic peaks. Mode 1 is flat, mode 2 concentrates the leaders in one lane, mode 3 places
very few leaders above the 30-logit window. Short controls include 1 and 16 columns. Time the
entire logprob_topk kernel once per replay.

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

Require FP32 score bytes to agree with the baseline. Compare every selected id to independent
CPU ordering by represented BF16 value and ascending id, and every probability to FP64
log-softmax with absolute tolerance 0.00015 plus 0.000003 times the magnitude. For an
oversubscribed flat tie the old path can pick arbitrary tied ids. Check output guards and high
scoring padding. The repository test adds signed zeros, exact and excluded window boundaries,
257 and 2049 survivors and ties. The latter two survivor counts exercise radix selection and
the original fallback respectively.

This is an isolated score-detail kernel measurement. It excludes forward, target scoring, I/O
and transfers. Input correlation differs from real columns. Large warp-local peaks and columns
almost completely removed by the window can still lose on Ampere and Ada. The short and given
controls measure equivalent implementations to expose noise. The initial prototype with
separate list and radix buffers was rejected after slower tail cases. Sharing those buffers
reduces SM89 static shared memory from 35376 to 25136 bytes with 64 registers per thread.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers full at 4.870x strict (0/44 slower, minimum
1.104x), tail at 4.161x strict (2/72 slower, minimum 0.997x).

At K=32 the confirmation gives 1844.923 to 373.928 us, 4.867x strict (80/80 at least 1.05x).
The unchanged given-id gather has 1.000x paired and 0.980x strict. The earlier separate-buffer
trial used a different mix of GPUs and gave 3.754x strict with a 0.734x primary floor. Its
results are excluded from the final table. See by-k.csv, given-summary.csv and
prior-summary.csv. Pass given.csv and prior.csv to summarize.py separately for the latter two.
