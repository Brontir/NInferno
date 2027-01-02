# Prove compact adjusted ranks per sampler tile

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

Cases encode token domain, speculative flag, columns, adjustment and support. Timed domains
are 131072, 151936, 248077 and 262144. Columns are 1, 4 and 8 for ordinary batches, 4, 8 and
16 for a speculative row. Supports are 1, 5, 16, 20 and 64 plus 8, 9, 32 and 33 at 248077.
Primary cases use modes 8, 9 and 10 above singleton support. They cover one irregular bias, 64
scattered biases including a ban, and a 64-entry history with repeated draft id 9 and presence
and frequency penalties. Controls cover masks with quantized biases (mode 1), half masks (3),
plain input (6), dense quantized bias (7), arbitrary dense bias (11) and all singletons. Four
partial launches per timed graph.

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
257, 513, 1539 and 16385. Inputs include NaNs, signed zeros, empty tiles and irregular tails.
The public Op regression distinguishes an exact tie, a tiny FP32 lead at a larger id, and a
winner in the final tile.

These are isolated partial launches with device-resident masks and the release epoch already
visible. They exclude mapped-memory latency, graph setup, final selection, serving throughput
and model inference. A rejected vote can add cost on dense arbitrary FP32 inputs. The earlier
prototype showed a 2 to 4% penalty there. This revision forms compact keys only after a
successful vote, using pre-ordering residues.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers Ordinary at 1.455x strict (4/900 slower, minimum
0.939x), Speculative at 1.366x strict (170/900 slower, minimum 0.952x), primary at 1.410x
strict (174/1800 slower, minimum 0.939x).
