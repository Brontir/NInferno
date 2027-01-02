# Read speculative token log probabilities in one verified window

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

Cases encode vocabulary (131072, 151936, 248077 or 262144), request count (1, 2, 4 or 8),
columns per request (4, 8 or 16), layout and number of alternatives (0, 1, 5 or 20). Layouts 2
and 3 use a terminal side column on every or every other request, respectively. Layout 4 mixes
0, 20, disabled and 5, and needs multiple launches. Those are the primary grid. Layouts 0 and
1 retain a single contiguous launch for full or truncated chains. Graphs repeat the relevant
kernel sequence twice.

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

Compare every consumed record bit with the staged baseline and compare each sampled score and
ordered alternative against CPU FP64 log-softmax. Verify disabled and unused records, red
zones and an additional 257-token special-value grid. The Op tests check a mapped terminal id,
an untouched row, a rejected column and an out-of-range map.

The baseline on both sides includes the pending per-lane ranking optimization. pending.patch
recreates that baseline. This is GPU time for the launch sequences only. Host grouping, record
readback, commit and model execution are outside the measurement. The initial always-mapped
approach gained about 2.9x on the primary set but lost about 9% on full homogeneous windows.
Retaining the contiguous launch for all homogeneous chains addresses this control.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers Alternating at 2.428x strict (0/768 slower,
minimum 1.617x), Mixed at 2.490x strict (0/144 slower, minimum 1.434x), Side at 3.458x strict
(0/768 slower, minimum 1.618x).
