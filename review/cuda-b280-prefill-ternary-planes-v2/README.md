# Expand the two GGML ternary embedding layouts by digit plane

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

Cases encode width (2048, 2816, 3072, 4096, 5120, 5376 or 6144), codec (0 TQ1 or 1 TQ2),
tokens, id pattern and BF16 offset. Counts span 1 to 2048, including each side of the
respective dispatch threshold. Mode zero samples 256 initialized ids from both ends of a
248320- or 262144-row table. Mode one repeats id 31. Both force the last and first id when
possible. Mode two offsets the output by 18 instead of 16 BF16 elements. Transition covers TQ2
with 512 through 2047 full tiles. Graphs repeat 32, 8 or 4 launches for fewer than 32, fewer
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

A separate CPU decoder uses a power-of-three table or the two-bit coordinate formula for each
output. Both arms must match every BF16 word for random code bytes, including values outside
the ordinary encoder domain, with signed finite half scales. Check every id and both guards.
Public Op tests cover both thresholds, a partial tile and an offset view.

Measured isolated embedding fetches on synthetic, unpadded ternary tables. The harness keeps
the production launch_packed paths for both formats, omits unrelated packed template entries
and reproduces the scalar grid fallback for TQ1. It excludes host weight validation and full
inference. Neither path applies to typical Q4, FP8 or BF16 tables.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The first successful sample of each GPU type at each seed participates in the main table.
Further successful same-seed repeats are recorded in repeat.csv and repeat-summary.csv.
Reproduce the latter by passing repeat.csv to summarize.py. These repeats include confirm RTX
3080 repeat 067 primary at 2.488x strict, confirm RTX 5080 repeat 067 primary at 2.555x
strict.

Confirmation by route in by-route.csv covers TQ1 at 4.325x strict (0/896 slower, minimum
1.628x), TQ2 at 1.258x strict (14/588 slower, minimum 0.974x).

Tradeoff in initial-coverage.csv. The initial screen used 512 complete tiles for both codecs
and lengths through 1024. In the removed TQ2 interval, 512 through 2047 tiles, the strict mean
was 1.220x on 330 cells. RTX 5090 lost 35/66 there with a 0.759x floor. The conservative
dispatch keeps the old quartet in that range on every GPU.

The primary table uses 09c65fda63. The isolated patch also applies to e438689e3. The two tracked files
were unchanged between those bases. To compose with the other embedding proposals, the same
CUDA kernel now resides in an included header and the host check precedes the quartet grid
check. A complete 256-value multiple implies a multiple of four. At least 512 full 1024-value
tiles already exceed the 262144-value wide threshold, so the 8-byte output alignment check and
tile minima preserve the exact dispatch. The test loop uses the existing format enumeration.

## Revision check

A separate revision check used master e438689e3 and seed 16547 with eleven pairs per cell on
RTX 3060, RTX 3080, RTX 4060 Ti, RTX 5080, RTX 5090. Each GPU passed all 407 cases twice, once
against clean master and once against the same staged combination of other embedding proposals
with and without this patch. Isolated measured 19.922 to 7.222 us, 2.742x strict across 1060
primary cells (4 slower, minimum 0.980x). TQ1 was 4.443x and TQ2 1.314x. Combined measured
19.958 to 7.233 us, 2.742x strict across 1060 primary cells (7 slower, minimum 0.930x). TQ1
was 4.430x and TQ2 1.320x. The two comparisons share the same kernel and inputs. They are
separate from the primary table. See smoke/README.md for controls and per-card data.
