# Skip redundant bounded head work for a mandatory full projection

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

Rows and hidden widths are (248320, 2048), (262144, 3840), (262144, 2816) and (196608, 4096).
Columns are 1, 4, 8, 16, 24 and 32. Mode 0 is ordinary, 1 requests five log probabilities, 2
masks the first request and 4 is resting. Modes 1 and 2 form the primary group. One complete
four-kernel call per graph. Copy WK=8 through 16 columns and WK=4 above. Final head WK=8,
ranks=1. The input values are seeded integers divided by 64. Persistent state starts from zero
except for the rest control.

The five case fields are rows, stride or hidden width, columns, mode and auxiliary option.
The result CSV keeps both individual times in each arm, their means, pair order and the cold
flag. A flip of zero gives ABBA and one gives BAAB. The oracles column is the number of
checked positions or ids in a case, recorded once per timing pair. The companion audit file
lists successful numerical checks by GPU. The summary script recomputes all reported groups
from results.csv. Python versions can differ in the last printed decimal of a geometric mean.

CUDA events bracket graph replay. Before and after are geometric means of per-cell median
microseconds. The paired column uses the median ratio of the two arm means per cell. Strict
substitutes the faster of the two stock times in every pair. Ratios are then geometrically
averaged with equal weight per cell. Counts and floors use the strict metric.

The harness builds the Q6 copy with the stock encoder. It compares all BF16 outputs and the
four count, rest, pause and credit words over the four-kernel chain. A serial integer
dot-product oracle independently checks up to 64 output locations per case with exactly
representable inputs. Small-domain, later-only, negative penalty and resting controls run as
well. The CTest addition straddles the full-product cutoff and checks every retained BF16 row
against a full head.

This isolates active calls. The rest schedule reduces the steady-state benefit. The guard adds
work in ordinary rounds, including a measurable regression on some inputs. The timing includes
an identical 16-byte reset in both arms. Weight-walk accounting and graph launch count stay
unchanged. A fixed legal copy and final-product schedule is used, so device policy may select
another tile on a deployed model.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
