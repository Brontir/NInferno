# Sort packed BF16 keys for pure mask constraints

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

Cases encode token domain, speculative flag, columns, mask mode and support. Timed domains are
131072, 151936, 248077 and 262144. Columns are 1, 4 and 8 for ordinary batches, 4, 8 and 16
for a speculative row. Supports are 1, 5, 20 and 64 plus 8, 32 and 33 at 248077. Modes 0 and 1
allow 64 random ids plus the last id, with added bias for 1. Mode 2 admits a 1024-token
interval plus the last id. Modes 3, 4 and 5 allow roughly half, all or the first token. Modes
6 and 7 remove the mask, with added bias for 7. The primary grid uses modes 3 and 4 above
singleton support. It measures the sort on populated tiles independently of any skip for empty
columns. Four partial launches per timed graph.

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

Each stored key matches a host partial sort at every active rank. Both arms also match across
the complete workspace, sentinels, counters and release flags. Extra untimed domains include
257, 513, 1539 and 16385. The public Op regression compares masked and ordinary results at
several wide supports. The isolated harness adds both NaN signs and signed zeros in the masked
inputs.

These are isolated partial launches with device-resident masks and the release epoch already
visible. They exclude mapped-memory latency, graph setup, final selection, serving throughput
and model inference.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The same suite also checked a combined build with the empty-tile optimization against stock.
The primary confirmation ratio in that build was 1.716x strict. This extra control is
summarized in joint.csv and excluded from the standalone result and replay.
