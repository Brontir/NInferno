# Gather eight E2M1 input weights per aligned lane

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

Cases encode width (2048, 2816, 3072, 4096, 5120, 5376 or 6144), codec (0 NVFP4, 1 MXFP4),
token count, id pattern and output offset. Token counts from 1 to 1536 include the neighboring
points at 1 MiB and at 1024 full tiles. Pattern 0 samples 256 initialized ids spanning a
248320- or 262144-row table. Pattern 1 repeats id 31. Both force the last and first id when
possible. Pattern 2 offsets output by 18 BF16 instead of 16. The primary set consists of
aligned outputs above or at the tile threshold. Short and transition controls straddle 1 MiB.
Graphs repeat 32, 8 or 4 launches for fewer than 32, fewer than 256 or more tokens
respectively.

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

Both arms have to match every BF16 word of a scalar host decode including signed zeros. Check
ids and both output guards. The host decoder uses the E2M1 value table, explicit NVFP4 scale
permutations, stacked divisors of 2 and 1.25, and MXFP4 exponents drawn from 0 to 254. The
public Op tests cover both codecs at 255 and 256 tokens for width 4096, a partial tile at
width 2816 and an offset destination.

Measured the actual launch_packed paths with unrelated codec instantiations and host
validation omitted. These are isolated gathers on synthetic, unpadded packed weights. Model
loading, subsequent layers and cold tables with uniformly random ids across the full
vocabulary are outside the measurement. Earlier experiments at a lower threshold had
repeatable MXFP4 losses close to that threshold.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers MXFP4 at 1.271x strict (21/480 slower, minimum
0.911x), NVFP4 at 2.477x strict (0/480 slower, minimum 1.318x), primary at 1.774x strict
(21/960 slower, minimum 0.911x).
