# Fold DFlash logit soft-capping into the draft tile load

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

Cases encode rows, transform, columns, draw mode and eight choices. Use 131072, 151936,
202048, 248077, 248320 and 262144 rows. Test cap 30 at scale 1 or cap 20 at scale 0.19611614.
Transform zero is the uncapped control. Confirmation uses 1 through 56 columns, with the
largest two batches on 248077 and 262144. Plain selection runs through 16 columns. Noise with
bias spans the grid. Remapping is covered on capped cases through 12 columns. Every graph
sample contains a single execution of the subgraph, with fresh data restored via device copy
outside timing for both arms.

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

Require exact next ids, candidate arrays and all probability bits. Check the original input,
reset counters, top-eight set against a host ordering of the separately transformed BF16
scores, FP64 plain probabilities and mass bounds. Include NaN, negative infinity and tied
maxima. The repository test compares directly against the two original operations at and near
the grid threshold.

This measures the terminal draft subgraph under the given synthetic conditions. A first
version slowed some small grids and affected uncapped code generation. Both were reasons to
introduce the minimum tile budget and static specialization. The RTX 5080 aggregate did not
meet 1.05x. Its slower cells are retained. The complete model, including target projection, is
outside timing. Device-side gain depends on the number of draft columns, cache state and the
opportunity to prune the head.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The first successful sample of each GPU type at each seed participates in the main table.
Further successful same-seed repeats are recorded in repeat.csv and repeat-summary.csv.
Reproduce the latter by passing repeat.csv to summarize.py. These repeats include confirm RTX
3060 repeat 087 primary at 1.532x strict, confirm RTX 4060 Ti repeat 087 primary at 1.113x
strict.

Confirmation by route in by-route.csv covers cap30 at 1.185x strict (5/272 slower, minimum
0.955x), scaled20 at 1.185x strict (7/272 slower, minimum 0.955x).

On the 5080 the eleven slower primary cells all had 24 or more columns. At 48 to 56 columns,
the 5080 moved from 46.972 to 49.022 us (0.958x strict). Those same shapes were 1.611x on the
3060, 1.447x on the 4060 Ti and 1.163x on the 5090. Their pooled ratio was 1.270x. The
dispatch keeps the wider grids across devices and does not use a model or GPU name.
