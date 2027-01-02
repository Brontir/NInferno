# Reuse DFlash2 lattice successors from the first quantized pair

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

Cases encode steps, codec (0 Q8, 1 GGML Q4_0, 2 BF16), requests, draw mode and zero. Exercise
all eleven step counts from 5 through 15, every batch from 1 through 8 and modes greedy, tied,
capped and biased, temperature, noised, noised with bias and capped temperature. Each graph
repeats the transition kernel and lattice walk together five times. Count 8 × (steps minus
one) × requests predecessor pairs. Changed cells have fewer than 128 pairs on matched
quantized books or 128 through 383 on BF16. Smaller BF16 and larger already-paired lattices
are separate controls.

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

Require exact draft ids, all sixteen probability bit patterns per step and unmodified guards
around drafts, probabilities and the lattice. Check mass and candidate membership. A
double-precision host decoder recomputes probabilities on all non-noised modes and checks the
greedy winner and ties. Repository tests add graph replay and compacted batches of five and
eight steps.

Synthetic selector timing with two 131072-row codebooks at rank 256. Codes and ids vary with
the seed. Per-group scales use both signs at one magnitude. A prior experiment with universal
pairing regressed on tiny native tables, reaching 0.909x on the 5090. That motivated an
explicit control for native tables below 128 pairs. Clustering four or more predecessors could
reduce occupancy even on previously paired grids, so those variants were discarded. No
whole-model speedup is inferred.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers BF16 at 1.262x strict (0/819 slower, minimum
1.097x), Q4_0 at 1.264x strict (0/357 slower, minimum 1.021x), Q8 at 1.236x strict (0/357
slower, minimum 1.028x).

The screen included a Blackwell 5090, absent from the confirmation set. It improved by 1.151x
strict on that board, with 460/511 cells above the 5% threshold and five cells below parity,
the lowest 0.987x. Reported confirmation zeros for slower active cells apply only to the
independently measured 3070, 3090 and 4070 Ti.
