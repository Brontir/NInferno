# Load four features per lane for image patch bias and position

Use a Linux checkout at the individual proposed commit, its base
4f786813b44c4d2a890b03721daef0129a9a54c7, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks both source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.
The compile flags in the driver include the library's device-link mode for each architecture.

Cases encode features, grid height, width, mode and output shift. Features are 1024, 1152,
1280 and 1536. Use square grids of side 8, 16, 24, 32, 48 and 64 plus rectangular 24 by 48 and
64 by 128. Mode 0 models the two-by-two merged scan and bilinear interpolation on a 48 by 48
position table. Mode 1 keeps the weights and chooses unrelated indices. Mode 2 repeats an id
and is untimed. The primary metric uses mode 0 at or above 256 patches. Each graph contains
one complete launch.

The isolated timing arm advances the RNG in place of three alternative timing arms.
The result CSV keeps both individual times in each arm, their means, pair order and the cold
flag. A flip of zero gives ABBA and one gives BAAB. The oracles column is the number of
checked positions or ids in a case, recorded once per timing pair. The companion audit file
lists successful numerical checks by GPU. The summary script recomputes all reported groups
from results.csv. Python versions can differ in the last printed decimal of a geometric mean.

CUDA events bracket graph replay. Before and after are geometric means of per-cell median
microseconds. The paired column uses the median ratio of the two arm means per cell. Strict
substitutes the faster of the two stock times in every pair. Ratios are then geometrically
averaged with equal weight per cell. Counts and floors use the strict metric.

Check every output BF16 bit against the prior GPU kernel and recompute each position on the
CPU in double precision after rounding the biased row to BF16. The absolute allowance is 1e-5
plus 0.00395 times the absolute reference. Include shifted output alignment, repeated and
arbitrary corners and both narrow and partial rows. Repository cases straddle the patch
threshold with an incomplete CTA and include the 1152-feature production width.

The screen tried two or four pairs and 64 or 128 threads. The two-pair, 128-thread choice was
frozen before confirmation. Smaller grids and cold memory may see different results. Inputs
are synthetic. The benchmark excludes the patch projection, host transfers and downstream
tower. The in-place residual input is restored before each measurement outside the events.
This warms the destination.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
