Download [qsa-whole.tgz](qsa-whole.tgz), verify SHA-256
'eda9d326326c39142478dff6cd91553d68cb0e4bd90ede86881c44fa9e4d6e9e',
unpack into an empty working directory and follow the instructions below.
The archive includes source overlays, controls and raw measurements.
[Summary](results.md) and [all cells](cells.csv) are also readable here.

# Qwen4 35B sparse prefill over INT8 KV

The baseline is #2449, commit `20db25429e98769ce86ad090520ecebff774fe8b`.
It includes the earlier split-grid work in #2438. Read `results.md` for the
primary comparisons, `cells.csv` for every individual shape and control,
and `proposal.patch` for the release source, regression test and register
entry. `selected.patch` is the release kernel part alone. The chronological
predictions are in the individual source kits (plan.md through plan8.md).

## Applicability

Automatic KV for `qwen4_moe_text` resolves to INT8-G64 in
`src/runtime/engine/plan_dry_run.cpp` (family table and KV resolution).
`include/ninferno/types.h` sets the engine prefill chunk to 1,024 before
overrides. See decision 163 for the production split. In
`src/models/qwen3_5/execution/text.cpp`, `qwen4_dense_rows` trims the
first 2,051 rows for an eligible fast single-sequence prefill on INT8.
`qwen4_qsa_attention` sends the remaining rows through the masked Op.
`masked_attention.cu` appends KV, then `sparse_attention.cu` takes
`row_attention_cached` over INT8-G64 on sm_80 and up. Ten layers in
the Qwen4 35B trunk have 16 query heads, two KV heads and D256.
A 16-head call with width times batch above floor(22 × SM count / 34)
uses one whole-row block per row and KV head. Both fast and exact
can take this branch. Split grids, 24 heads and cache formats other
than INT8 retain their existing code.

A reviewer observed 80 such kernel calls averaging 1,143 µs on
RTX 5090 at 8K (5.9% of that window). This packet times generated
paged KV and selected pools on production row-attention launchers.
It does not reproduce those 80 model calls. The 8K partition
replay prices only the 6,141 sparse rows in the single-prompt
case above, for 10 independent KV sets per width. The first
sparse calls have widths 509, 1021 or 2045. No weight files,
full inference, index selection, cache append or profiler traces
are included. Savings here are isolated kernel savings.

## Recompute

Use Python 3.9+ with UTF-8 output. The path passed to check.py must
contain the reference commit. None of these commands uses the network.

```sh
python3 check.py /path/to/checkout
python3 verify.py >cells2.csv
diff -u cells.csv cells2.csv
python3 report.py >results2.md
diff -u results.md results2.md
```

The checker verifies kit hashes, release overlays, the original
source and the four-warp launcher control. It enumerates both address
maps for one to eight live pools. The verifier checks the sample
manifest, seeds, trial order, shape list, architecture-specific grid
selection, workspace sizes, completion and byte-test counts. It
derives a median paired ratio from all trials. In the production
runs a trial uses an arm permutation followed by its mirror,
then the opposite permutation and its mirror. The four event
timings per arm are averaged within a trial. The strict comparison
takes the faster of A and B in that same trial. Marginal medians
in microseconds need not divide out to the paired median ratio.
The 8K replay sums layer counts times marginal medians.

## Rebuild or rerun

Use Linux with a compatible CUDA toolkit and GPU. Runs here used
CUDA 12.8 with -O3, -rdc=false and no fast math. Choose 86 for
RTX 30, 89 for RTX 40 or 120a for RTX 50. Supply the seed explicitly.
Each tar contains only source files and its build steps.

```sh
mkdir replay
tar -xf kits/narrow.tgz -C replay
(cd replay && bash run.sh 120a 7 66851 >run.csv 2>test.log)
```

| Kit | Trials | Seed | Arm meanings |
|---|---:|---:|---|
| pilot | 5 | 65263 | C four warps at three resident CTAs, D/E three stages, F/G four stages |
| second | 5 | 65321 | C/D cg + 128 B request, E/F paired scales, G/H early offsets, I/J combined |
| third | 5 | 65331 | C/D KV-head ordering, E/F two-tile hints, G/H both, I/J four-tile hints with ordering |
| fourth | 5 | 65341 | C/D early offsets, E/F early pool, G/H early pair, I/J early pool with scales, K/L issue-time pool |
| confirm | 7 | 66809 | C flattened pool mapping, four warps from sm_89 |
| refined | 7 | 66823 | C explicit pool base, four warps from sm_89 |
| narrow | 7 | 66851 | C isolated loop, four warps from sm_120 |

A is the original two-warp whole kernel. B instantiates the same
source with four warps on that shape. Screen arms in pairs use two
and four warps respectively. The first four screens call the kernel
directly. The 3072/1024 pilot includes three positions before the
single-prompt cutoff. These screens are diagnostics. The final three
kits use the production launcher with a borrowed arena shim, a
renamed reference, a four-warp control, and CUDA graph replay over
disjoint KV sets. In these kits 106 correctness-only shapes and
46 timed shapes per board check outputs, full workspace and guards
in both alternative arms. Every timed shape checks the first and
last generated sets, then times all layers.

Skew 0 samples random pools, 1 selects three quarters consecutively,
2 selects the earliest pools, 3 the latest. Skew 4 tests partial
and empty masks for correctness. Skews 5 and 6 share up to 128
and 384 earlier pools per 128-row group, include 64 recent pools
and draw the balance randomly. Query and gate are generated BF16.
All selected pool IDs map through a shuffled block table. Cases
include empty, partial, padded, gated and ungated rows.

## Release verification

`source.patch`, `refined.patch` and `narrow.patch` are the kernel
overlays for the three successive experiments. Only `proposal.patch`
should be applied. It adds a compile-time eligibility check to the
tested narrow loop, retaining the original loop on excluded chips.

To check the instruction streams with an installed CUDA compiler,
run one architecture at a time in a fresh destination outside any
Git tree. This step only compiles and disassembles CUDA objects.

```sh
bash objects.sh /path/to/checkout 89 /path/to/new-build-dir
```

The script compares the independent row-attention translation units
with cuobjdump. All 15 sibling streams must match the original.
The 16-head whole stream must match the narrow experiment on included
architectures and the original on excluded ones. Local checks used
CUDA 13.4.59 on sm_86, sm_89 and sm_120a. This check is compiler-specific.

For full integration in a built checkout the existing
`ninferno_qwen4_qsa_test` accepts the filters `widths_int8`, `row_pairs`,
`exact_widths`, `int8_prefill_ctx2600_T1920_B1` and the added
`int8_whole_pools`. These full-engine filters have not been run
by the isolated CUDA kits.
