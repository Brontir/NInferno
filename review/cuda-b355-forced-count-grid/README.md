# Scatter forced-token counts in a single grid across active lanes

Use a Linux checkout at the individual proposed commit, its base
5860d1f0203847c7fbde28cd0f57d7e5bf802da5, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the unchanged scalar and new batched
kernel from the proposed launcher with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode span, vocabulary, active rows, value pattern and zero. The primary set uses four
through eight active lanes and spans 1 through 64, including 31, 32 and 33. Domains are
131072, 151936, 248077 and 262144. Odd multi-lane counts use 248077. Longer spans up to 4096
use 131072 and 248077. Rows are permuted into reversed destinations. Modes 0, 1 and 2 use
uniform random ids, the last id on every update and a collision-heavy five-id alphabet. Solo
and short mean exactly one and two to three active lanes. Each graph contains 32 repeats,
divided out.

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

For each input use an independent CPU histogram starting from nonzero counters, then compare
every counter, all unused lanes, guards and the input ids exactly after a full graph. The
repository test adds the prompt marker bit, a zero-row no-op, duplicate and out-of-range
membership failures, singleton fallback and accumulated repeated updates for a 257-id tail on
an explicit stream.

This isolates count updates in the forced-token append path. It excludes the upload, CPU list
preparation, wrapper checks, model execution and host scheduling. Real workloads only use the
step when forced ids are appended and one or more slots need token counts. Production submits
on the device stream. Graph replay here isolates the GPU cost of the same sequence.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers 4-lanes at 3.209x strict (0/672 slower, minimum
3.028x), 5-lanes at 3.983x strict (0/168 slower, minimum 3.765x), 6-lanes at 4.738x strict
(0/672 slower, minimum 4.334x), 7-lanes at 5.501x strict (0/168 slower, minimum 5.074x),
8-lanes at 6.286x strict (0/672 slower, minimum 5.724x).
