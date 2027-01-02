# Keep four survivors per warp for short sampling tiles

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

Cases encode token domain, ordinary (0) or speculative (1), columns, input mode and support.
Timed domains are 131072, 151936, 248077 and 262144. Columns are 1, 4 and 8 for ordinary and
4, 8 and 16 for speculative. Modes 1, 3, 6, 7, 10 and 11 cover a sparse biased mask, random
mask, raw scores, dyadic bias, token counts with a draft prefix, and fractional bias. The
primary set covers caps 2 to 4 in the shared helper. Sparse masks, singleton, larger widths
and the separate short adjusted speculative branch are controls. Each graph repeats the
partial launch four times.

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

Both arms must agree on every workspace byte. An independent host sort checks every live key,
including NaNs, signed zeros, cutoff ties, padding and partial tiles. Verify completion
counters and guards as well. The Op tests extend tied and deterministic shortlist coverage
across the four-to-five boundary.

Isolated partial stage. The input baseline includes the pending adjusted-rank and sampler work
on top of master in both arms. pending.patch and the replay script reproduce this setup. No
later group merges, draw or model execution are timed. A combined four-and-eight variant
improved the target set but lost about 2.6% on the singleton control and was rejected. An
eight-only variant improved a broader set less. The retained four-only specialization omits
dead code for eight survivors from the screening template.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers Ordinary at 1.298x strict (0/540 slower, minimum
1.097x), Speculative at 1.285x strict (0/216 slower, minimum 1.098x).
