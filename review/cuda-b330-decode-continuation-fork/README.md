# Write frame and continuation from one ordinary decode tile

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

Cases encode hidden width, zero, batch, identity or reversed spaced destinations and BF16
displacement. The primary grid covers 15 widths from 1024 through 8192 and batches 1, 2, 4, 8,
16 and 32. Controls are 4095 and displaced 2048 or 5376 rows. Each captured graph repeats the
transfer 24 times. The stock graph contains the original device-to-device copy and the
dispatcher-selected scatter per repetition.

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

For both arms compare the full frame and whole continuation store against a host byte copy,
including unselected rows and guards. Use arbitrary BF16 payloads and verify unchanged source
and index bytes. The Op tests cover permuted slots, a partial tile, output alias rejection and
declined nonpacket widths.

Transfer subgraph only. To isolate the copy pair the benchmark omits head and suppression
between the two stock nodes. Their cache and scheduling effects can change whole-round
timings. It uses disjoint slots, contiguous buffers and the program contract for device
indices. It does not measure a full model.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers identity at 1.631x strict (0/360 slower, minimum
1.430x), permuted at 1.631x strict (0/360 slower, minimum 1.444x).
