# Batch draws and logprobs across adjacent joint prompt slots

Use a Linux checkout at the individual proposed commit, its base
5860d1f0203847c7fbde28cd0f57d7e5bf802da5, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode token domain, slot layout, finishing rows, sampling mode and zero. Rows range
from one through eight. The target set uses four to eight consecutive rows with scratch
headroom. Domains cover 32767 to 262144 including odd vocabulary tails. Modes 0 and 1 are
greedy without and with sampled-token log probability, 2 and 3 use top-20 and top-64 with zero
and five reported alternatives respectively (mode 2 disables the record). Mode 4 mixes
temperatures and record counts. Mode 5 uses allowed-token masks and independent committed
count updates. Mode 6 ties raw logits with top-4 sampling and twenty alternatives. Layout 1
leaves a slot gap after each pair. Layout 2 has room for only one lane. Layout 3 reverses
slots. Layout controls use 131072 and 248077. Graphs repeat the whole kernel sequence six
times for modes 0 and 2, three otherwise.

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

Require exact token ids, raw log probability records including skipped bytes, mask release
state, guard words and count changes. The independent host oracle ranks BF16 values with id
ties, draws using a separately coded counter and FP64 exponential race, then checks raw values
against FP64 log-softmax. The repository test invokes the new wrapper with contiguous and
wrapped configs, three scratch ceilings, disabled rows, a padded tail and deterministic
positive-temperature singletons.

This measures the kernel sequence after the head and position upload, replayed under CUDA
graphs to reduce launch noise. Production joint prefill enqueues on a stream. The benchmark
models run lengths, including the low-memory fallback, and does not time the C++ traversal,
validation, prefill forward or the host scheduler. Real batching depends on simultaneous
prompt completion, address order and spare workspace. It does not improve a one-row call. Both
arms include pending sampler and raw-logprob improvements via pending.patch.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers greedy at 2.984x strict (0/140 slower, minimum
1.868x), greedy-lp at 4.773x strict (0/140 slower, minimum 3.235x), mask at 3.283x strict
(0/140 slower, minimum 2.341x), mixed at 3.151x strict (0/140 slower, minimum 2.219x), ties at
4.781x strict (0/140 slower, minimum 3.060x), top20 at 2.717x strict (0/140 slower, minimum
1.631x), top64-lp at 4.334x strict (0/140 slower, minimum 2.866x).
