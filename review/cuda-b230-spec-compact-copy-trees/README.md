# Evaluate competing draft trees in compact warp workspaces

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

Cases encode drafts, ranks, columns, mode and batch. Drafts are 1, 3, 7, 10 or 15, ranks 2, 4,
8 or 16, columns 2, 4, 8, 12, 16, 24 or 32, batches 1, 4 or 8. Two ranks, one draft or two
columns use batch four. Widths over two up to half the draft count are skipped. Modes 0
through 3 are no copy, divergent copy at zero or halfway, and a matching copy. At 16 columns
and batch four, modes 4 to 10 add whole-chain bypass, clipped budgets, ties, zeros, NaNs, a
non-leading draft and clipped extents. Primary means a copy with at least four columns,
including mode 10. The bypass group is the whole-chain shortcut. Two columns are the small
control and all other non-copy cases form the remaining control. Each graph has twelve
launches with one warp per draft and one block per row.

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

Both arms match all nine output fields bitwise. Every unambiguous row is also compared to the
separate FP64 oracle from test_speculative_draft_columns.cpp. As in that test the generator
retries near ties up to 100 times. Any remaining near tie skips the FP64 decision and still
requires an exact match to stock. The oracle count includes only non-ambiguous output
positions. The repository test adds explicit graph cases around the affected behavior.

This isolates speculative tree construction with stock law coefficients, synthetic choice
probabilities and copy misses. There is no model throughput claim. An earlier prototype screen
halted because the generator required a non-ambiguous FP64 comparison for every row after only
50 attempts. Earlier separate evaluations showed 4 to 5% slower no-copy controls. A direct
publication path was added before starting these runs. The current screen and confirmation
keep the full shape grid and report the numerical coverage separately.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The reruns checked 40076 of 40384 rows against FP64, with 308 ambiguity flags. See
coverage.csv.

The strict confirmation ratios by copy mode are first 1.446x, halfway 1.463x, matching 1.102x,
truncated 1.078x.
