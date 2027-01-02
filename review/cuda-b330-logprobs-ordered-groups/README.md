# Parallelize fixed narrow verification logprobs in the original FP32 order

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

Cases encode domain, pitch, columns, pattern and requested alternatives. Test 32767 through
262144, including odd and padded domains. Confirmation adds 73728, batches 3, 7, 12 and 17,
and a dirty-record replay. The primary set starts at 65536 through 16 columns with zero or one
alternative. Smaller domains, larger batches and counts 2 and 20 are controls. Patterns cover
Gaussian inputs, signed zero, a ramp, periodic ties and isolated maxima. Extreme cases also
include NaNs, infinities, invalid sampled ids, a full negative-infinity row and a
1048576-token domain outside timings. Captures contain four repetitions of the original kernel
or both new launches.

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

Check all record bytes from zero initialization and both guard records. Confirmation also
repeats with another sampled id per row and every byte set to 0x55. Account for the exact
scratch range cleared in the finalizer. A CPU sort and FP64 log-sum-exp check every consumed
entry. The repository test compares fixed requests and dynamic counts at the threshold. Both
timed arms include the prior multi-alternative lane ranking patch, provided as pending.patch.

Only entries below count are output. Because count is at most one, the eight partial records
temporarily occupy ids[1..8] and values[1..16]. Every slot is written before reading and then
cleared, so unused entries need not retain their initial bytes. At count zero the first
alternative remains untouched. Device-provided sampling counts and the separate mapped
verification-window overload stay on their original paths. Measures only the operation,
excluding readback and the forward model.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers sampled at 1.520x strict (0/1080 slower, minimum
1.064x), top-one at 1.518x strict (0/1080 slower, minimum 1.064x).
