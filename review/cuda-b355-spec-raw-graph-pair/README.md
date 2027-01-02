# Skip empty speculative ranks and replay only live greedy acceptance blocks

Use a Linux checkout at the individual proposed commit, its base
5860d1f0203847c7fbde28cd0f57d7e5bf802da5, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, uses identical kernel bodies for both
captures with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode vocabulary, requests, columns, mode and side path. Cross four domains (131072,
151936, 248077 and 262144), one to eight requests and four to sixteen columns. The predeclared
primary grid contains at least 8192 partial tiles. Modes 0 through 2 exercise raw acceptance
with partial progress, full progress and count updates. Modes 3 through 5 exercise one top-4
sampled row, all top-20 sampled rows and a non-null bias. The short control uses modes 0
through 3. The timings cover one replay of the exact two captured acceptance kernels,
including the production group layout. Both arms include pending sampler edits via
pending.patch.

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

Compare tokens including untouched slots, lengths, anchors, accepted counts and optional side
movement fields to full replay, plus independent CPU checks for raw accepted prefixes,
terminal positions, moved slots and complete count histograms. Preserve target ids and output
canaries. Exercise alternating modes and CUDA graph updates in both directions. The added
repository test uses distinguishable kernels to detect stale grid sizes or arguments across
replay, profile replacement and definition destruction.

The benchmark directly reproduces the CUDA node edits with the production kernels. It excludes
the C++ eligibility loop, metadata capture, the rest of the graph, logits production and model
execution. A topology used with another profile receives no benefit. The first accepted
profile of each batch topology is the one installed after construction in graphs.cpp. Real
savings depend on profile residency and how often the batch switches modes. The two kernels
and scratch allocation are unchanged.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers counts at 6.265x strict (0/356 slower, minimum
1.372x), full at 6.575x strict (0/356 slower, minimum 1.715x), raw at 6.721x strict (0/356
slower, minimum 1.739x).

Switching modes costs time. In switch.csv both CUDA node edits are submitted after the start
event in the candidate arm. This estimates the resulting replay delay, not the CPU time of the
calls. On confirmation, entering raw mode took 29.980 to 6.288 us (4.771x paired, 4.723x
strict, floor 1.330x) and returning to sampling took 161.829 to 164.987 us (0.981x paired,
0.979x strict, floor 0.893x). See switch-summary.csv, reproduced by passing switch.csv to
summarize.py.

The production-linked check also passed on RTX 3060, RTX 4070 Ti, RTX 5080, RTX 5090. Each run
executes test_decode_graph_parts.cu and 45 full-vs-selected comparisons using the actual
run_prepared template, DecodeGraphExecutable and speculative_accept_greedy_drafts_launch. A
four-request batch switches from the original profile to another and back, alternating raw
greedy replay with presence, frequency, repetition, bias, mask, positive temperature and a
missing count buffer on the final row. An unused row is sampled to detect a wrong bound. The
launcher test checks every licensed id, anchor, length, accepted and licensed count and full
histogram. This production-linked check uses the proposal against the stated base, distinct
from the pending sampler overlay used by the timing harness.

    bash production/verify.sh /path/to/checkout 89
