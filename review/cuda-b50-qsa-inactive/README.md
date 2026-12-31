Download [qsa-inactive.tgz](qsa-inactive.tgz) and unpack in an empty directory.
Expected SHA-256 `89221edb3c6fdc9da8c2c932aadbf2ef0b9e9f5b1f256101e7d6cb84bd4b023d`.
See [costs by path](prices.md), [clean timing cells](cells.csv) and [initial nonfinite failures](summary.csv).
Inside the archive the same timing cells are named costs.csv.

# A selected pool that extends past the last live QSA row

Reference `20db25429e98769ce86ad090520ecebff774fe8b` (#2449). The separate
kernel overlay `selected.patch` comes from #2456 at
`d21eec0d1667296926a8bb948e5be076f34fef35`. The release fix is in stage-fix.patch. To combine with the kernel part of
#2456 use selected.patch then stage-after-2456.patch, or stage-fix.patch
then stage-2456-after.patch. Both yield identical source. The earlier
stale.patch was the first, slower consumer-side guard and is retained for
auditing. Only the release INT8 guard zero-fills inactive V scales at
transfer time. The FP8 change is identical in both guard revisions.

## Reproduction

In `src/ops/qwen4_qsa/index.cu` the selector always sets the unfinished
pool's bit. At 2,053 keys it has 513 full pools to choose among and
one live key of the next pool. All remaining slots in that pool are
outside the sequence. `kv_cache_append_full_i8_kernel` and
`kv_cache_append_full_fp8_batch_kernel` write only live rows. The
`--debug-poison` behavior in `src/core/paged_kv_cache.cpp` uses byte
0xff in every unwritten plane. This is a NaN in a half scale and
a signed byte of -1 in INT8. A reused page can have other contents.
This reproducer shows a reachable hazard under poison. It does not
estimate the probability of nonfinite data on unpoisoned jobs.

On the automatic INT8-G64 KV route this matters after 2,051 keys in
Qwen4 35B even for a single decode token. The invariant path also
admits the row kernel. The FP8 test concerns the optional FP8
union-sparse route for short calls. The dense masked FP8 path is
outside this test.

Each poison fixture sets up a shuffled table, row masks, generated
finite KV data and live queries. It writes either zeros or 0xff to
the unused part of the final physical page and compares every BF16
output value. No bytes preceding the live endpoint change. The
poison column is a bit mask.

| Bit | Planes receiving 0xff |
|---:|---|
| 1 | K codes and scales |
| 2 | V codes |
| 4 | V scales |
| 7 | All four planes |

An absent poison, K-only poison, and each end divisible by four are
controls. FP8 code 0xff by itself is NaN on hardware E4M3 conversion.
Below sm_89 the bit-based decoder widens it to -480. The V scale
poison is sufficient to trigger the issue on every tested GPU.
For the complete 0xff condition every tested incomplete pool changed
on the uncorrected code. No complete pool changed. The patched
versions stayed identical to their clean references on all cases.

## Check the data

Run from the root of this packet using Python 3.9+ and Git. The local
checkout must contain the reference commit. No network is needed.

```sh
python3 tailcheck.py /path/to/checkout
python3 tailcount.py >out.csv
diff -u summary.csv out.csv
python3 tailprice.py >times.csv
diff -u costs.csv times.csv
```

The source check compares the included reference headers with Git,
applies the overlays in both orders, and checks the renamed row
kernels, sparse producer and merge bodies against the expected
source, ignoring comments and whitespace. The sample checker
recomputes shape coverage, nonfinite output and changed value
counts, verifies complete-pool controls and checks the manifest.
`aborted/` contains the first FP8 attempt's failed shell launches.
The shell expected two trailing arguments even though the FP8
correctness executable does not use them. The identical kit was
rerun with both arguments supplied.

## Rerun a kit on a dedicated GPU

Use CUDA 12.8 with Linux and use 86, 89 or 120a for the target.
Extract each kit in its own empty directory. Example on Ada

```sh
mkdir tail ftail intcost fcost compare
for t in tail ftail intcost fcost compare; do tar -xf kits/$t.tgz -C "$t"; done
(cd tail && bash run.sh 89 1 6547 >run.csv 2>test.log)
(cd ftail && bash run.sh 89 1 6547 >run.csv 2>test.log)
(cd intcost && bash run.sh 89 7 66991 >run.csv 2>test.log)
(cd fcost && bash run.sh 89 7 66991 >run.csv 2>test.log)
(cd compare && bash run.sh 89 7 66997 >run.csv 2>test.log)
```

| Kit | A | B | C | D |
|---|---|---|---|---|
| tail, INT8 poison | #2449 | #2456 | #2456 with first guard | |
| ftail, FP8 poison | #2449 | #2449 with correction | | |
| intcost, INT8 finite | #2449 | #2456 | #2449 with first guard | #2456 with first guard |
| fcost, FP8 finite | #2449 | #2449 with correction | | |

The compare kit covers INT8. A and B are #2449 and #2456. C checks
the scale in the consumer, D masks the packed words, E zero-fills
the 8-byte scale transfer on #2449 and F applies that same correction
on #2456. E is the release kernel. Read the compare / staged and
compare / staged_on_2456 sections of prices.md. The verifier
tailprice.py checks all 64 nonfinite stress cases per GPU directly
from the logs and all 47 timing cases from the event CSV. The
summary.csv file covers the original tail and ftail tests.

In `tail`, #2449 and the patched mechanism use the production
`row_attention_cached` launcher with a borrowed arena shim. The
INT8 poison reference is finite random padding. A separate zero-pad
pass must match it too. Widths 1/4/129/257 and head counts 16/24
cover both split and whole launches. The FTail kit exercises actual
query rotation, producer and merge bodies. Width 128 is an
additional direct producer check with split capacity one. The
other FP8 poison widths 1/4/8 use the ordinary split grids.

The finite pricing kits use CUDA graphs and events with seven
trials of mirrored permutations followed by the opposite order.
Each arm's four observations in a trial are averaged. A per-shape
speedup is the median of the seven paired before/after ratios.
A value below 1 means a slowdown. `loss_pct` uses elapsed time.
The 47 INT8 timings run across four or ten independent layer sets.
The 30 FP8 timings repeat six rotate, produce and merge sequences
at each width. Both check clean output and full scratch. In the
FP8 timing file the last metadata column before the trial index
indicates repetitions. All are isolated GPU tests without a
full model, allocator, server, tokenizer or cache-append timing.

The repository regression cases are collected by
`ninferno_qwen4_qsa_test tail_poison`. They exercise the public
sparse and masked Ops with three live lengths and the existing
CPU oracle. The source compiled locally, but the complete CTest
target has not been run as part of this kit.
