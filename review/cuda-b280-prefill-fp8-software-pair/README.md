# Widen paired E4M3 input codes before native FP8 support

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

Cases encode width (2048, 2816, 3072, 4096, 5120, 5376 or 6144), codec (2 row-F32 or 3
B128-F32), tokens, id pattern and 100 times the compute capability plus the BF16 offset.
Counts span 1 to 2048 and include both sides of vector dispatch thresholds. Pattern zero
samples the first and last 128 rows of a 248320- or 262144-row table. Pattern one repeats id
31. Both force the last and first id when possible. Pattern two offsets the output by 18
instead of 16 BF16 elements. On devices without the hardware conversion, the primary set
covers aligned outputs of at least 262144 values. Short requests and offsets are separate.
Newer architectures form the native control in full. Graphs repeat 32, 8 or 4 launches for
fewer than 32, fewer than 256 or more tokens respectively.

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

Both arms have to match every BF16 word from an independent host E4M3 decoder with sign,
exponent and significand logic. Include both NaN codes, subnormals and signed zeros in the
random byte domain. Check all ids and output guards. The public Op tests cross the
pair-to-quartet transition for each format and include a misaligned wide destination.

Measured the actual launch_packed paths with unrelated instantiations and host validation
omitted. These are isolated gathers on synthetic, unpadded packed weights with positive
scales. The table covers the software path. All measured native-path devices are reported
separately in the controls. Performance on earlier hardware beyond the named GPUs is
unmeasured.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The first successful sample of each GPU type at each seed participates in the main table.
Further successful same-seed repeats are recorded in repeat.csv and repeat-summary.csv.
Reproduce the latter by passing repeat.csv to summarize.py. These repeats include screen RTX
4060 Ti repeat 044 native at 0.990x strict, screen RTX 5080 repeat 044 native at 0.978x
strict, screen RTX 3080 repeat 044 primary at 1.728x strict.

Confirmation by route in by-route.csv covers B128-F32 at 1.555x strict (0/774 slower, minimum
1.028x), Row-F32 at 1.564x strict (0/774 slower, minimum 1.028x).

Native FP8 controls cover RTX 5080 1.000x paired, 0.982x strict on 632 cases.
