# Finish single-tile draft choices without publishing a tile record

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

Cases encode rows, zero, columns, draw mode and eight choices. There are fourteen active row
counts from 8 through 4096. Wider controls range from 4097 through 262144. Modes are plain,
weighted noise, noise with bias and noise with both bias and remapping. The 255-row set has
tied winners and NaN. Test 1, 2, 4, 8, 16 and 24 columns, with the largest domains limited to
eight. Each capture repeats six times.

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

Require exact next ids, candidate arrays and all probability bits against the original. Check
the eight winners against a host ordering, unweighted probabilities against FP64, weighted
membership and mass bounds, and zero counters after replay. The Op test adds repeated mapped
and weighted runs, including odd pitch and the first two-tile case.

Only the draft_choices operation at the stated shortlist sizes. It is an opt-in benefit when a
sufficiently narrow head is configured. No claim for a dense full-vocabulary proposal or the
argmax-only route. The arena reservation is unchanged and outside the timings. Both 5090
confirmation samples ran both arms much more slowly than the screen. The first is retained as
primary, with the second reported separately. Use the paired ratios for that comparison.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The first successful sample of each GPU type at each seed participates in the main table.
Further successful same-seed repeats are recorded in repeat.csv and repeat-summary.csv.
Reproduce the latter by passing repeat.csv to summarize.py. These repeats include confirm RTX
5090 repeat 068 primary at 1.328x strict.

Confirmation by route in by-route.csv covers bias at 1.258x strict (0/336 slower, minimum
1.209x), mapped at 1.258x strict (0/336 slower, minimum 1.201x), noise at 1.289x strict (0/336
slower, minimum 1.240x), plain at 1.387x strict (0/336 slower, minimum 1.282x).
