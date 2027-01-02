# Write Qwen decode continuations from the final offset RMS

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

Cases encode width, zero, batch, identity or reversed spaced destinations and a BF16
displacement. Test 17 even widths from 512 to 8192 at every ordinary batch size 1 through 8,
including ragged 2816 and 5376. Exercise both epsilon settings and hold out the odd 4095 and
displaced 2048 and 5376 views as controls. Graphs repeat 24 calls. The stock graph includes
offset RMS followed by the dispatcher-selected scatter. The device reports its SM count and
PDL capability to the harness.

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

Compare all BF16 frame bytes and the complete slot store, including untouched rows and guards,
against stock and a host permutation. A double-precision RMS checks every value to BF16
tolerance. Check input and indices for writes. Repository tests cover sparse slots, the 5120
specialization, raw bit equality and alias refusal.

Isolated RMS and continuation update. The intervening stock head projection is omitted. Its
scheduling and cache effects can change whole-round timings. The head reads the frame, never
the continuation bank. The device slot indices must satisfy the scatter contract. No estimate
of end-to-end throughput.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The first successful sample of each GPU type at each seed participates in the main table.
Further successful same-seed repeats are recorded in repeat.csv and repeat-summary.csv.
Reproduce the latter by passing repeat.csv to summarize.py. These repeats include screen RTX
5080 repeat 087 primary at 1.527x strict.

Confirmation by route in by-route.csv covers identity at 1.407x strict (0/544 slower, minimum
1.071x), permuted at 1.406x strict (0/544 slower, minimum 1.073x).

The first exploratory screen left the SM count at zero, selecting the general offset RMS
instead of the short CTA for width 5120. Both stages of the main comparison were rerun with
the actual SM count. Preliminary results are provided separately for transparency. To
reproduce those superseded data only, use preliminary.py in place of replay.py with seed 17
and five pairs. The primary table always uses replay.py.
