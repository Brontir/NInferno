# Merge short exact logprob lists for narrow speculative readback

Use a Linux checkout at the individual proposed commit, its base
5860d1f0203847c7fbde28cd0f57d7e5bf802da5, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in the same namespace with the checkout headers and pending.patch, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Case fields are valid rows, alternatives, columns, pattern and zero. The primary set covers
finite Gaussian logits and K=2..5 at 1,2,4,6,8,12,16 columns. It includes a further 65536-row
dispatch boundary alongside 131072,151936,248077 and 262144. The special set covers signed
zeros, increasing logits, clustered and periodic peaks, NaN and infinity mixtures and all
invalid scores. Controls use 24 and 32 columns, 1024 and 32768 rows or K=6 and 20. Both arms
include the pending logprob changes supplied as pending.patch. The first runs the unmodified
token_logprobs_kernel for every cell. The second runs the list and finish kernels on the
selected shapes and the original elsewhere. Each replay repeats the entire call three times.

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

For every active output compare sampled probability and returned values bitwise against the
existing kernel, compare ids against the sorted CPU ranking with lower id first, and check CPU
FP64 log-softmax within 0.00015 plus 0.000003 times magnitude. Check NaN, infinity and guard
records explicitly. The public wrapper test clusters leaders within one stripe, exercises the
uneven 131073-row domain and covers K=2 through the neighboring K=6 fallback.

Isolated logprob readback only. No gain claimed for prompt processing, transfer to the host,
non-contiguous speculative windows or device-config logprobs. The geometric speedup falls
short of 3x. Further tuning must include the final kernel launch. Defining the threshold at
65536 keeps at least 64 vocabulary visits per original lane and preserves the smaller-row
path.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers k2 at 2.422x strict (0/175 slower, minimum
1.170x), k3 at 1.834x strict (5/175 slower, minimum 0.862x), k4 at 1.836x strict (5/175
slower, minimum 0.867x), k5 at 1.838x strict (5/175 slower, minimum 0.866x).
