# Prefetch successor codebooks for direct quantized DFlash2 walks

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

Cases encode steps, codec (0 Q8, 1 GGML Q4_0), batch, mode and zero. Exercise both codecs for
one through eight requests, one through four steps and seven modes. Cover greedy, tied, capped
and biased, temperature draws, noised, noised with bias and temperature with soft cap. Each
benchmark replays twelve direct selector calls in a captured graph. The one-step route is a
control.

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

Compare all chosen ids and all sixteen FP32 probability bit patterns per position, output
guards, candidate membership and mass. A host decoder with double precision products
recomputes probabilities for modes without noise and checks the greedy winner and complete
ties. The repository test adds direct quantized walks of each short length, with a
mixed-format control.

This isolates selector work. Synthetic books have 131072 rows per side and rank 256. Codes and
ids vary with the seed. Per-group scales use both signs at one magnitude. Repeated graph
replay can reuse cache lines. No model or end-to-end gain is inferred. Other codebook formats
are outside the measured regime.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers Q4_0 at 1.277x strict (0/672 slower, minimum
1.171x), Q8 at 1.275x strict (0/672 slower, minimum 1.150x).
