# Evaluate competing draft trees in compact warp workspaces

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

Cases encode drafts, ranks, columns, mode and batch. Drafts are 1, 3, 7, 10 or 15, ranks 2, 4,
8 or 16, columns 2, 4, 8, 12, 16, 24 or 32, batches 1, 4 or 8. Two ranks, one draft or two
columns use batch four. Widths over two up to half the draft count are skipped. Modes 0
through 3 are no copy, divergent copy at zero or halfway, and a matching copy. At 16 columns
and batch four, modes 4 to 10 add whole-chain bypass, clipped budgets, ties, zeros, NaNs, a
non-leading draft and clipped extents. Primary means a copy with at least four columns,
including mode 10. The bypass group is the whole-chain shortcut. Two columns are the small
control and all other non-copy cases form the remaining control. Each graph has twelve
launches with one warp per draft and one block per row.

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

Both arms match all nine output fields bitwise. Every unambiguous row is also compared to the
separate FP64 oracle from test_speculative_draft_columns.cpp. As in that test the generator
retries near ties up to 100 times. Any remaining near tie skips the FP64 decision and still
requires an exact match to stock. The oracle count includes only non-ambiguous output
positions. The repository test adds explicit graph cases around the affected behavior.

This isolates speculative tree construction with stock law coefficients, synthetic choice
probabilities and copy misses. There is no model throughput claim. An earlier prototype screen
halted because the generator required a non-ambiguous FP64 comparison for every row after only
50 attempts. Earlier separate evaluations showed 4 to 5% slower no-copy controls. A direct
publication path was added before starting these runs. The revision keeps the full shape grid.
The first compact implementation also ran on the same inputs, with its own interleaved timing
pairs against master. Both revisions use the original master as their timing denominator. The
repeated comparison of the first implementation is reported separately.

The frozen proposal is in forecast.md. Its JSON holds the timestamp and SHA-256 of the entire
kernel-proposals file with that proposal inserted at the original base.

The reruns checked 45168 of 45432 rows against FP64, with 264 ambiguity flags. See
coverage.csv.

The strict confirmation ratios by copy mode are first 1.461x, halfway 1.535x, matching 1.386x,
truncated 1.248x.

A local CPU-only extraction of the repository test also passed with 419 host planner
comparisons against its FP64 oracle. The extraction omits device calls and only substitutes a
two-float holder for the original law fields. It is included as extract_host.py.

To repeat the supplementary CPU check from a temporary directory, run the following commands.

```sh
python /path/to/extract_host.py "$repo"
c++ -std=c++20 -I"$repo/include" -I"$repo/src" host.cpp -o check_host
./check_host
```

## Matching copies

Both versions ran against the same stock implementation in this confirmation. Ratios are
strict and loss counts compare against the faster stock repeat. The matching-prefix rule applies
at every column count.

| Columns | First proposal | Slower | Revised | Slower | Revised floor |
|---|---:|---:|---:|---:|---:|
| 2 | 0.976x | 74/80 | 1.350x | 0/80 | 1.057x |
| 4 | 0.985x | 83/96 | 1.221x | 0/96 | 1.050x |
| 8 | 0.985x | 111/176 | 1.331x | 0/176 | 1.043x |
| 12 | 1.004x | 82/176 | 1.319x | 0/176 | 1.050x |
| 16 | 1.031x | 54/176 | 1.323x | 0/176 | 1.058x |
| 24 | 1.171x | 21/176 | 1.458x | 0/176 | 1.073x |
| 32 | 1.347x | 0/176 | 1.621x | 0/176 | 1.078x |

The full primary grid went from 1.291x to 1.453x strict in this rerun. Slower cells fell from
526 to 37 of 3008. On mode 0, without a copy, the new result was 1.001x paired and 0.996x
strict, with 717 of 1056 cells below the faster stock repeat. No improvement is claimed for
that control.

The replay harness builds the stock and revised kernel. Two other timings preceded each revised measurement on the same row grid. The isolated
replay skips their random ABBA/BAAB draws with rng.discard(2 * trials), preserving
the input stream and order draws for the revised kernel. The first proposal used the original
branch commit. Its timing samples are retained
in initial-results.csv for comparison against the same stock implementation. check_slots.py exhaustively checks the compact bound
and reciprocal quotient for every supported prefix and slot count on the host.
