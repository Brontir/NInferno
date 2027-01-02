# Merge speculative supports 9 through 16 in two joins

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

Cases encode vocabulary, batch, draft count, mode and support. Primary supports are 9, 10, 12,
15 and 16. Controls are 1, 5, 8, 17, 20, 32, 33 and 64. Supports 5, 15, 17 and 33 use seven
drafts. Time 131072, 151936, 248320, 262144 and 524288 tokens with batches 1 and 4 and draft
counts 1, 7 and 15. The maximum row count uses only 1 by 7. Modes 0, 1, 2 and 3 supply peaked
columns, negatives, equal logits and adjusted FP32 keys. Equal logits run at 1 by 7. Use the
existing 256-CTA crossover between the two block geometries. Four complete group launches per
timed graph advance positions from zero. State resets precede events.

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

Independently rank 64 keys per group on CPU. Check published ranks, untouched upper slots,
immutable inputs, emitted id membership, licensed tokens, lengths, counts, anchors, acceptance
and counters. Each confirmation GPU also passed 9737 untimed checks with both partial and
group launches, including all caps 9 through 17 on sparse and non-sparse cases. These include
a separate sparse correction/bonus oracle. The Op test adds the corresponding rank range on
the 524285-token tail with and without penalties.

Timings cover the complete non-sparse group launch through token commitment, beginning at
precomputed partial lists. The additional sparse, history and side-column checks are numerical
only. No projection, partial launch or model throughput is included in the reported times. The
independent alternative using a second hand-written network had comparable screen timing. This
proposal shares the common subnetwork instead.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
