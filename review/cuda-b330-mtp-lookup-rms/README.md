# Gather the token and pack offset RMS in the same MTP launch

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

Cases encode features, codec (0 BF16, 1 Q6, 2 Q8), columns, ids and output offset. Across 15
widths from 1024 through 8192, test 1, 2, 3, 4, 8, 12 and 16 columns with mixed and repeated
token ids, two positive epsilon values and two BF16 offsets. Above the 16-column limit, 17 and
32 are unchanged controls. Each graph contains 32 calls. The screen used the same
specialization in an MTP-only launcher. Confirmation uses the joint direct/offset dispatcher
in the patch.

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

Require exact BF16 outputs and guards against the original embedding and packed offset RMS. A
separate host unpack and FP64 RMS checks every element at BF16 tolerance. Verify ids and
hidden storage are unchanged. The Op tests cover all three codecs across dispatcher boundaries
and exercise alias and epsilon rejection.

This is an isolated graph pair against the pending Q6/Q8 gather and packed MTP work in both
arms. pending.patch reproduces those earlier changes. No projection, model trace or allocator
saving is counted. Hot rows can be cached. A single benchmark shape does not establish a
model-level gain.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The first successful sample of each GPU type at each seed participates in the main table.
Further successful same-seed repeats are recorded in repeat.csv and repeat-summary.csv.
Reproduce the latter by passing repeat.csv to summarize.py. These repeats include confirm RTX
3080 repeat 030 primary at 1.285x strict, confirm RTX 5090 repeat 030 primary at 1.251x
strict.

Confirmation by route in by-route.csv covers BF16 at 1.423x strict (0/1050 slower, minimum
1.230x), Q6 at 1.203x strict (6/1050 slower, minimum 0.979x), Q8 at 1.242x strict (7/1050
slower, minimum 0.998x).
