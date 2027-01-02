# Scan aligned bias vectors in the BF16 head bound

Use a Linux checkout at the individual proposed commit, its base
2a3b0eacc82ef3f482bb0a16819c1a7aa403e0cb, Git, Python 3.10+ and CUDA 12.8 or later.
Select the GPU architecture for the local build, e.g. 86, 89 or 120a.

    python3 replay.py /path/to/checkout 89 17 5 > screen.csv
    python3 replay.py /path/to/checkout 89 937 11 > confirm.csv
    python3 summarize.py > check.csv
    diff -u summary.csv check.csv

The replay driver checks the source hashes, compiles the original and proposed kernel bodies
in separate namespaces with the checkout headers, and runs an isolated comparison. The timing
CSV contains this candidate only. A failed runtime or numerical check stops that run. Rebuilding
a single comparison can change code layout and clock conditions relative to the screening suite.

Case fields are physical rows, hidden width, columns, pattern and zero. Primary cases are
248320 by 2048, 262144 by 3840 or 2816 and 196608 by 4096 heads, at 1,4,8,16,24,32 columns.
Bias is positive at the first (0), middle (1), last visible (2), multiple positions with
counts and softcap (3), or final physical row (9). Except for mode 9 the cases use a seven-row
clipped domain. The negative control includes strictly nonpositive and NaN entries, the offset
control starts one float into the allocation, the mixed control has only the last column
biased and the plain control has no bias. The short head has 4088 rows. Both arms run the
complete bar kernel three times per replay. Synthetic per-column configs share a bias
allocation. A real request can reuse one table across its columns. These are isolated
head-column geometries and do not claim these exact batch sizes in the serving layer.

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

Compare every stored norm and bar bitwise to stock, along with count, rest and padding. Check
every positive-bias bar against a host scan and verify positive finite norms and an unchanged
bias vector. The public test drives the entire pruned projection with mixed requests, all four
displacements relative to float4, a NaN entry and positives at the beginning, middle and last
element of a 32771-entry domain.

Only the bound-selection stage for active BF16 heads is measured. A request using masks or
logprobs can already force a full product and skip this stage. Backoff can also make it
inactive. The control without bias has no intended algorithmic change. Absolute impact depends
on the table usage rate, which has not been measured. Timings use warm replay. No claim is
made for head projection, complete decode, requests per second or real-model throughput.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers aligned at 3.887x strict (0/96 slower, minimum
2.612x), counts at 2.959x strict (0/96 slower, minimum 2.187x), first at 4.538x strict (0/96
slower, minimum 2.670x), middle at 4.380x strict (0/96 slower, minimum 2.981x), tail at 3.918x
strict (0/96 slower, minimum 2.543x).


## Measurement base

The forecast was written while the repository base was 5860d1f02. The timing comparisons
already included the relevant changes later integrated in #2947. The measured kernel and
launcher sources were checked against 2a3b0eacc before publication. The two commits therefore
serve different purposes. The forecast remains unchanged.

## Selection tradeoff

The alternative that also bypassed seed products reached 8.809x on the positive-bias set but
only 0.978x paired with no bias. Several early-exit variants were even faster in isolation
and lost more in that control. The selected version retains all seed work to protect the
common path. exploratory.csv reports those comparisons separately from the measurements
of this patch. The per-location confirmation table includes the slower dense-positive
pattern and displaced pointers are reported separately in summary.csv.
