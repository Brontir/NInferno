# Pass the live raw-winner prefix with each speculative ingress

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

Fields are valid vocabulary, width, requests, config and input offset. Compare 65536, 131072,
151936, 248077 and 262144 visible rows across widths 2,4,8,13,16 and 1,2,4 requests. Add
widths of 8 at 127999 and 131071 to probe grid boundaries. Primary rows use positive presence,
negative frequency, repetition, bias or a mask independently (3..7). All other cases are
reported separately. Controls include all sampled, all raw, neutral counts with minus zero,
transitions back to raw, mixed sampled and mask rows, and prefixes of one, two, half or
varying width. The small-grid and displaced paths stay on the generic kernel. A replay issues
twelve separate output slices. Inputs are synthetic.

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

For every output slot compare to a host exhaustive lower-id maximum or to its original
sentinel when skipped. Include signed zeros, equal maxima, infinities, arbitrary BF16 payloads
and all-invalid columns, plus stale, winning and invalid initial ids. Confirm unchanged
logits. The device mask and bias pointers in this isolated predicate test are presence
sentinels. Neither verifier dereferences them. The repository test adds the public operation
on a clipped prefix alongside adjusted and sampled requests.

This measures the isolated raw-winner operation. It excludes host config preparation, the
additional 32 bytes carried by each ingress, head projection, adjusted scoring and acceptance.
The conservative DFlash limit may include unused columns. A fully raw, full-width request does
the original work. No end-to-end speedup is claimed. No code change from another open PR is
required.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

Confirmation by route in by-route.csv covers bias at 6.494x strict (0/248 slower, minimum
3.718x), frequency at 6.499x strict (0/248 slower, minimum 3.771x), mask at 6.501x strict
(0/248 slower, minimum 3.714x), presence at 6.500x strict (0/248 slower, minimum 3.786x),
repetition at 6.497x strict (0/248 slower, minimum 3.786x).


## Measurement base

The forecast was written while the repository base was 5860d1f02. The timing comparisons
already included the relevant changes later integrated in #2947. The measured kernel and
launcher sources were checked against 2a3b0eacc before publication. The two commits therefore
serve different purposes. The forecast remains unchanged.

## Correctness boundary

Both acceptance implementations inspect raw target ids only for neutral greedy requests.
The per-request prefix must be an upper bound on the consumed columns. MTP sets it to one plus
the chain length and the number of side drafts. For DFlash it covers the complete room passed
to draft selection. Without side selection that room equals the draft extent. The bound is
renewed for every active slot after mask installation. The direct null-config API still
returns all raw winners. Without a prefix pointer it retains the temperature-only path.
Default ingress construction uses INT32_MAX so warmup cannot accidentally skip a live id.

Exploratory device-only guards either slowed positive-temperature rows or reduced throughput
on neutral rows. exploratory.csv records pooled results for each of those trials. The four
final reduced-predicate proposals tested penalties or pointers alone. Their primary sets are
therefore narrower than the complete ingress solution.

### Production graph check

All 120 graph replays passed on each tested GPU (RTX 3080, RTX 4060 Ti, RTX 5080).
The check instantiates
the production round layout for MTP, DFlash and DFlash2. One graph per backend
copies a pinned ingress and calls the production argmax wrapper. It replays 40
times with four slots, width eight, stride 131072 and one excluded padding logit.
The first replay uses the conservative default, then the test cycles temperature,
penalties, bias, mask, signed zero plus counts, and neutral configurations. It checks
field offsets, the live bound, tie order, and sentinel preservation for skipped IDs.
The replay covers ingress and winner generation only. It does not execute the
model, draft selection or acceptance. Two earlier standalone builds lacked a current
kernel header and the remap translation unit respectively. The corrected build checked
changed source bytes before compilation and linked the remap implementation.
All 73 non-generated source and header dependencies in the archive matched the
patched checkout. The graph executable also built locally with CUDA 13.2 for SM89.

Run `bash graph.sh /path/to/proposed/checkout 89` from the evidence directory.
The included generated headers supply the core build metadata. See graph.csv.
