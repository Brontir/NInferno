Download [qsa-4096.tgz](qsa-4096.tgz) and unpack in an empty directory.
Expected SHA-256 `ae3ef11d2b2fc319d8f43e7de990d942a4ffcd7bca3dc67e15f2c5a19a3e1a2b`.
See the [comparison by length](results.md) and [all intervals](cells.csv).
The reproduction commands below run inside the extracted packet.

# #2456 supplementary prompt-window replay

Read results.md for the two requested widths and cells.csv for all windows, including losses.
This isolates the INT8-G64 sparse attention launcher. The reviewer will measure the full model
separately. Do not extrapolate these rates to TTFT or attribute a whole-model change to this test.

## Scope

- A is #2449 at 20db25429e98769ce86ad090520ecebff774fe8b. It already includes #2438.
- B uses that same kernel and forces four warps in the whole 16-head path.
- C uses the exact two source files at #2456 d21eec0d1667296926a8bb948e5be076f34fef35.
  It keeps a pool address across its four keys and uses four warps on SM120.
- The test runs the production row_attention_cached launcher in a standalone CUDA translation
  unit and uses a borrowed workspace. No cache append, dense prefix, selection, indexer,
  sampling, host launch overhead or other model work enters these event times.
- All pages, including invisible slots, contain finite scales. The independent fix for
  poisoned tail slots in #2458 is outside this comparison.

## Production reach on the measured geometry

For the Qwen4 35B expert geometry the widest automatic chunk is 4096 when widening is
enabled and the plan fits. See src/runtime/engine/plan_ladder.h and plan_ladder.cpp.
The target of 128 tokens per expert with 256 routed experts and eight per token gives
128 × 256 / 8 = 4096. Qwen4 is eligible. In plan_dry_run.cpp the choice or an explicit
setting can keep a narrower chunk. The same file resolves automatic Qwen4 MoE KV to INT8-G64.

For fast, eligible, single-sequence prefill, qwen4_dense_rows in
src/models/qwen3_5/execution/text.cpp leaves the first 2051 rows to dense attention.
For the remaining rows qwen4_qsa_attention reaches the masked attention operator.
In src/ops/qwen4_qsa, masked_attention.cu appends KV and sparse_attention.cu takes
row_attention_cached. The whole CTA path in row_attention.cu needs more than
floor(22 × SM count / 34) rows, or 45 and 110 rows here. All windows meet that,
including the 136-row tail. No claim is made for different routing, cache formats,
model families, exact-mode scheduling or a different number of heads.

## Reproduction

The following use Python 3.9+ with UTF-8 output. The first command checks git objects at
the base commit in an existing local checkout, the frozen two-file overlay, the original
two-warp and forced four-warp controls, non-RDC flags and both address maps. No checkout
change is made. The remaining commands verify the samples and reproduce all aggregates.

```sh
python3 check.py /path/to/checkout
python3 verify.py >cells2.csv
diff -u cells.csv cells2.csv
python3 report.py >results2.md
diff -u results.md results2.md
```

To collect another run on a supported SM120 GPU with CUDA 12.8 use an empty directory.

```sh
mkdir replay
tar -xzf kits/prompt.tgz -C replay
cd replay
bash run.sh 120a 7 73337 >run.csv 2>test.log
```

The preregistered expectation is in replay.md inside the kit. Each GPU produced 17 windows
× six arms × seven trials × two orderings = 1428 CSV data rows. Each row has two timings
for the same arm in mirrored order. Each trial reverses the order on the second pass
and averages the four event readings for that arm. Each time includes ten disjoint
layer buffers. Sum window medians to obtain the displayed times. In cells.csv,
min_AB_ms is the median of the two-control minimum by trial. The paired median, range
and count use the trial-wise ratios against that minimum.

## Data and checks

Use a fixed 37,888-token capacity, shuffled 64-token pages, two KV heads with dimension
256, 16 BF16 query heads, a BF16 gate and ten layers. Within a window each arm sees
the same keys, values, scales, positions, queries and masks. The 4096 replay runs one
layer sequence per window. The 2048 replay runs up to two, narrowing the first bitmap
to the earlier endpoint and checking that it contained no selected future pools.
At 8192 tokens this gives 20 vs 30 sparse calls. The 37,000 and 37,888 endpoints each
give 100 vs 180 calls. Both begin at sparse row 2051, zero-based.

Skew 6 generates 384 older pools shared per 128 adjacent rows, 64 recent and 64 random
pools. Skew 0 samples 512 independently per row. Skew 2 always takes the first 512.
All include the live incomplete pool when present. These stress distributions do not
describe measured routing frequencies. For each window the device compares every
output byte in all ten layers against A at 2048 and tests finiteness. It also checks
the entire unused workspace and the guards on the output and workspace for writes.
Each log records all 102 comparisons. Test passes establish agreement on these inputs.
