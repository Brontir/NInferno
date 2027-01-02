# Merge short speculative lists in eight-lane groups

Use a Linux checkout at the individual proposed commit, its base
81784a18b6d77000548888f20103f237a53e0a9a, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Cases encode vocabulary, batch, draft count, mode and support. Primary means supports 2, 5 and
8. Vocabularies are 131072, 151936, 248320, 262144 and 524288. Batches are 1 and 4 and draft
counts 1, 7 and 15, with only 1 by 7 at maximum rows. Supports are 1, 5, 8, 20, 32 and 64 plus
2, 9 and 33 at seven drafts. Modes 0, 1, 2 and 3 supply a peaked column, negative scores,
equal logits and adjusted FP32 keys. Mode 2 runs at batch 1 with seven drafts. The production
256-CTA crossover selects between the two block geometries. Four complete group launches per
graph advance positions from zero. State resets precede events.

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

A host partial sort independently ranks the 64 winners in each group. Check every published
key, untouched ranks above the cap, unmodified inputs and sampled id membership in each
column. Compare licensed tokens, lengths, counts, anchors, acceptance and counters bitwise.
The public Op regression checks each support two through eight on the maximum domain tail,
including count penalties. The timing grid covers the non-sparse verifier. The sparse verifier
uses the same merge and received a separate numerical check.

The measured scope starts at precomputed partial lists and ends at the committed token. It
excludes the partial kernel, projection and model throughput. A separate untimed run applied
both this cohort’s short-group and singleton changes together with the prior four speculative
optimizations and #2747. On each confirmation board 8867 checks passed against the corrected
baseline, including 7936 individual CPU-verified correction and bonus draws. The replay here
contains only the isolated performance comparison.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.
