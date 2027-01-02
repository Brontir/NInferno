# Skip the raw argmax pass for sampled verification rows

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

Cases encode token domain, columns per request, batch, mode and BF16 displacement. Time
domains from 65536 through 262144 including the 131071 to 131072 threshold at eight columns.
Use 1, 2 or 4 requests with widths 2, 4, 8, 13 and 16. Modes are greedy, sampled, mixed and
greedy with presence penalty. Short grids and displaced storage keep the generic dispatcher.
Graphs contain 12 invocations with separate output slots. The primary table is only the
redundant raw winner step on fully sampled batches.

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

Rebind device configurations between replays of each graph. Check every needed winner against
an independent host scan, including ties, arbitrary BF16, signed zero, nonfinite rows, padded
tails and both stale and correct initial winners. Skipped slots must retain their initial
bytes on the measured route. Verify unchanged input. The mixed Op test also checks the
null-config fallback. Source audit at the pinned base confirms that both the direct accept
kernel and the grouped path consume target_tokens only under greedy and unadjusted. No sparse
raw-greedy entry point was modified.

No claim for acceptance, text generation or graph construction. Timings exclude top-k, token
emission and the head itself. An earlier gate that also skipped adjusted greedy was rejected
for greedy overhead. Doubling a tile without a full wave cost smaller greedy grids too much. A
local float max variant was faster on average but had worse greedy and mixed floors. This
version keeps the integer winner path and applies the gate only where it removed a complete
sampled raw pass. Future consumers of the scratch must preserve that contract.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

In confirmation the greedy-only paired ratios were RTX 3060 0.983x (50/62 slower by the strict
comparison), RTX 3080 0.993x (41/62 slower by the strict comparison), RTX 4060 Ti 1.097x (2/62
slower by the strict comparison), RTX 5080 1.103x (8/62 slower by the strict comparison). The
two Ampere boards have a small aggregate greedy cost. The aggregate mixed and greedy controls
include all boards, including those regressions.

The shared MTP frame binds target_argmax as [width,batch]. Both operations use the same stream
and config pointer. The subsequent round reads accepted counts, anchors and verify ids, with
last_columns for side drafts. It does not read raw winners. The non-grouped and grouped
acceptance paths dereference row_targets only for unadjusted greedy requests. Null configs in
the new winner operation call full argmax. Positive and negative zero, negative and NaN
temperatures leave the skip predicate false. If a later replay turns a sampled slot into a
greedy slot, its old cell is just a possible CAS incumbent. The kernel range-checks the id and
evaluates its score against the new logits before comparing. The default temperature is zero.

A separate 94517, 11-pair replay on RTX 5080 and RTX 5090 gave adjusted 1.110x strict (minimum
0.828x), greedy 1.110x strict (minimum 0.839x), mixed 1.397x strict (minimum 0.946x), offset
0.983x strict (minimum 0.950x), primary 5.040x strict (minimum 3.818x), short 0.983x strict
(minimum 0.915x). See extra.csv and extra-summary.csv. Reproduce the latter by passing
extra.csv to summarize.py. These data are kept separate from the primary comparison.
