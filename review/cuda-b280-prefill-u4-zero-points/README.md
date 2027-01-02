# Subtract unsigned INT4 embedding zero points in exact half pairs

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

Cases encode feature width (2048, 2816, 3072, 4096, 5120, 5376 or 6144), group index (4 for
32, 5 for 64, 6 for 128), tokens, id pattern and BF16 offset. Counts span 1 to 2048, including
both neighbors of the complete-block threshold. Pattern zero samples 256 initialized ids
spanning a 248320- or 262144-row table. Pattern one repeats id 31. Both force the last and
first id when possible. Pattern two offsets the output by 18 instead of 16 BF16 elements.
Primary means aligned and at or above the complete-tile threshold. Short and transition
controls straddle 262144 values. Graphs repeat 32, 8 or 4 launches for fewer than 32, fewer
than 256 or more tokens respectively.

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

The CPU unpacks unsigned codes, subtracts a byte in integer arithmetic and reconstructs FP16
scales from integer mantissas and powers of two. Both kernels must match every BF16 word and
preserve ids and guards. Zero points span 0 to 15 with additional full-byte stress entries.
The public Op tests exercise all three group sizes at the threshold and its lower neighbor, a
partial tile and a misaligned destination.

Measured the actual launch_packed paths with unrelated codec instantiations and host
validation omitted. These isolated gathers use unpadded synthetic weights, finite positive
scales and a working set of 256 initialized ids. The screen rejected sixteen values per lane.
The 128-lane version was retained over a smaller CTA to keep the original launch size and a
stronger fraction of cells over the target.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The first successful sample of each GPU type at each seed participates in the main table.
Further successful same-seed repeats are recorded in repeat.csv and repeat-summary.csv.
Reproduce the latter by passing repeat.csv to summarize.py. These repeats include confirm RTX
3080 repeat 047 primary at 1.158x strict, confirm RTX 5080 repeat 047 primary at 1.217x
strict.

Confirmation by route in by-route.csv covers G128 at 1.198x strict (19/588 slower, minimum
0.947x), G32 at 1.201x strict (20/588 slower, minimum 0.949x), G64 at 1.196x strict (19/588
slower, minimum 0.963x).
