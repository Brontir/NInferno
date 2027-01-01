# DFlash tail RMSNorm and mask packing

Run python3 verify.py at the root and compare the result to cells.csv. Unpack each kit separately and run bash run.sh 86 7 73111 for pilot and bash run.sh 86 11 73163 for confirm, substituting 75 for Turing, 89 for Ada or 120a for Blackwell. Ampere, Turing and Ada used CUDA 12.8.93, Blackwell CUDA 13.4.59.

Pilot arm 0 is master. Arms 1–3 keep one BF16 pair per lane per pass, 4–6 take two pairs and 7–9 four. For each width in that order, the final partials are combined by a down reduction and broadcast, an XOR reduction, or a register add of the two halves followed by an 8-lane XOR reduction. Pilot timings include exploratory dimensions outside the wrapper. The 5120 case is deliberately left alone. Its arm 6 median was 0.9374. At 2048 arm 2 has a similar median to 6 but 16 losses in 140 cells vs one. Arm 5 had no losses but fewer wins of 5% or more. Arm 6 is the coverage choice.

Confirm compares stock arm 0 against the final 2048 path as arm 1 across every valid width 2–16 and batch 1–8. The 864 exact comparisons per board count both arms and include guard regions and anchor NaNs. See bench.cu for the signed zeros, arbitrary bit patterns and extra dynamic range. The 24-call warm graphs and single calls after a 192 MiB scrub are separate populations. The latter can be dominated by event resolution. All inputs are generated, no inference trace is replayed.

Each trial uses a shuffled and then reversed order. Per row we report the median times of each arm in microseconds and the median and median absolute deviation of the paired speedups. A speedup is the stock time divided by the candidate time after averaging the two directions for each. The two median times need not divide to the median speedup.
