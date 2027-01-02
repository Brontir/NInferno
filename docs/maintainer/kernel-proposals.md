# Kernel proposals

Every new kernel, or new variant of a kernel, starts here: one entry per proposal, written before
the code. This is the register of #619 (decision K4): a kernel is built only where a counted law
explains the current kernel's time, and its gain is predicted from facts before any micro-bench.
The [gap map](gap-map.md) names the regimes; this page holds what is proposed for them and what
the measurements then said.

## The rule

1. **Regime.** Name it the way the gap map does: the op, the format, the T band, the tile, the
   boards. Cite the gap-map rows or committed measurements that show the gap.
2. **Law.** The counted law that explains the current kernel's time in that regime: which term
   binds (DRAM bytes, tensor-pipe cycles, issue, latency, launch), counted from the kernel-facts
   snapshots (`src/ops/generic/data/kernel_facts/`) and the chip facts
   (`src/core/data/gpu_facts.json`, `src/core/data/isa_facts.json`). A gap no counted law explains
   yet is no proposal yet: the entry records the law that is missing, and the variant waits for it.
3. **Prediction, frozen.** The variant's time per regime cell, from the same facts. Write it as a
   range with its sources, before the micro-bench or A/B, and do not change it after a run.
4. **Acceptance and refutation, frozen.** These are fixed before the A/B:
   - what counts as the predicted gain (for example, at least half of the lower edge);
   - what refutes it;
   - the no-regression bound outside the regime;
   - the byte rule (`exact` bit-identical, or the KLD bound).
5. **A/B.** The A/B runs ABBA on the boards named, with its baseline, workload, GPU and method
   stated. Report predicted against measured, cell by cell. A cell under half its
   predicted gain, or over the upper edge, is a finding: it names the term that was wrong, from ncu
   on that cell, and the law is fixed. A constant is never fitted to close the gap.
6. **Decision.** Record it on the entry: kept (with its price in the cost model), narrowed to the
   cells where it held, or removed. The entry stays, with its numbers, either way.

The entries of the merged drafts of December 2026 are on [their own page](kernel-proposals-2026-12.md).

## Entry template

```
### <id>. <name> (#issue, #PR)
- Regime: <op, format, T band, tile, boards; gap-map rows>
- Weight: <its share of the benchmark mix, where the mix is known for it>
- Law: <the binding term of today's kernel and its count, with the facts it reads; its residual>
- Variant: <what changes in the kernel>
- Prediction (frozen <date>): <time change per cell and arch, with sources>
- Prototype: <the cheap first measurement, as a command>
- Cost: <what this variant costs beyond the cost every new route has (below)>
- Acceptance / refutation (frozen): <bounds>
- A/B: <boards, protocol, predicted vs measured, or "not run">
- Decision: <kept / narrowed / removed / open>
```

Every new route, whatever its family, costs (#619 section 4):
- a conformance point in `test_generic_linear` or the family's `test_*_a16`;
- a `test_route_classes` summation class, and `same_summation` / `route_is_token_invariant`
  entries where the arithmetic differs by tile;
- the selector goldens, regenerated on three stands per arch set;
- `--build-manifest` and `test_prepared_rules`;
- `decision_inputs` where it reads a device fact.

A new family also costs a `Family` enum entry, which every route table parses, and a
`route_resources` branch.

## Register

Entries A-F and M come from the candidates table of #619 (section 4), G from #849, N from #856,
P from #850's plan. A, G, N and P have frozen predictions so far.

### Spread short BF16 batch appends below half a wave

- **Regime.** D256 BF16 batch append, >=8 token heads per sequence and <=1 per SM across the batch. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  kv_cache/append/launch.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** At two rows per SM, two independent tests found losses near
  one full wave of two-warp CTAs. Cap the total rows at the SM count to
  leave at least half the machine for partial final CTAs and uneven warp
  completion. Keep the eight-warp fallback without changing quantized paths.
- **Prediction.** 0.83 to 0.95 of the original kernel time on the short-grid regime. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 986 target cases, median stage time moved from
  1.1708 to 1.0727 us. The geometric mean paired speedup was 1.110x.
  The confirmation ranged from 1.059x to 1.146x per GPU.
  893 cases cleared 1.05x, 0 lost and the weakest reached 1.019x.
  Both arms passed the independent reference and byte checks.

### Use complete rows for Qwen4 GDN fallback gating on filled grids

The 128-thread variant lost on large GPUs. The 256-thread full-row strip was stronger. Retest against the dispatched implementation with a separate seed. Compare a minimal reuse of the short kernel on long inputs with a 64-bit index strip. Admit 16 through 128 heads spaced by eight, for at least 512 outputs per SM. Check neighbors, unknown heads, the existing short route and ragged final stripes. FP32 equality on both outputs, expect 5 to 10% on three GPU generations.

Measured against 81784a18b on generated inputs. All / 3.235 / 2.986 / 1.083× / 987/1380 / 37 / 0.904× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). The simpler alternative reuses the 128-thread path with a 256-thread budget. It scored 1.064× overall with a minimum 0.837×. The strip hoists the two per-head parameters and uses one common 64-bit index. Raw traces contain both experiments. The table covers only the proposed strip and the unchanged control. On RTX 4090 the isolated gain is below 5%.

### Exchange a strip of physical expert results across short rows

- **Regime.** Separate BF16 MoE combine at T2-4, K9-16. Qwen3.8
  Flash-Next calls it on H2560 K10 with a gated shared expert.
  Mistral 5 Nano uses H768 K10 when Down does not fuse it.
- **Law.** Two batches of up to eight slot-dependent gathers
  serialize the short call. The T1 approach in #2140 leaves one
  lane owning a whole column. Here each warp stages K physical rows
  of 64 features. A barrier publishes them to all token warps.
  Keep every FP32 FMA in rank order. Cost 128 bytes per assignment,
  at most 8 KiB shared per CTA, no workspace or extra launch.
- **Prediction before timing.** Expect 25 to 60 percent above the
  shipped loop, 5 to 12 percent above the fixed pair controls.
  Reject any error in the ordered sum, residual or shared branch.
- **Screen.** Asynchronous copies lost ground beyond four tokens.
  Two or four tokens per warp, scalar lanes and packed arithmetic
  failed to beat synchronous strips. Against the fastest control,
  an unbounded exchange gained 7.36 percent at or below 64 KiB
  of physical expert results per token and lost 0.08 percent
  above. Test both sides of that empirical limit at every K.
- **Decision.** Full strips only. On 3090, 4070 Ti, 4080 SUPER,
  5060 Ti and 5080, all 1,200 eligible cells gained at least
  47 percent over the shipped kernel. Median over the fastest
  of four controls 6.67 percent, with a worst loss of 11.76.
  On Flash-Next the Store kernel took 2.219 to 1.067 us,
  13.04 percent above the fastest control. Nano took 2.048
  to 0.981 us, 7.69 percent above it. Generated activations
  and slot permutations, byte equality throughout. The R8
  fused epilogue keeps its previous code.

### Double-buffer unsaturated 64-row Inkling 2 prompt CTAs

- **Regime.** D128/G3 prompt calls where at most one four-warp CTA is needed per SM and two tile buffers fit. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/inkling2/prompt_attention.cu at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The prototype halved residency at over a wave of short CTAs.
  Allocate a second plane only when that residency is not needed.
  The four warps share the prefetch work two lanes per row and bring
  in eight 16-byte segments per lane.
- **Prediction.** 0.76 to 0.94 of the current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 1530 target cases, median stage time moved from
  13.5640 to 11.9760 us. The geometric mean paired speedup was 1.139x.
  The confirmation ranged from 1.125x to 1.164x per GPU.
  1516 cases cleared 1.05x, 0 lost and the weakest reached 1.022x.
  Both arms passed the independent reference and byte checks.

### Send Inkling 2 filtered K and V directly to the prompt cache

- **Where.** At D128 and Dr16, a prompt above 128 total columns puts
  prepared K and V back in the frame and rereads them in a cache copy.
  Without the observer the next consumer reads only the cache.
- **Prediction before timing on 0d77e5400.** Pair each query with its
  relative row and clip both in one warp. Normalize filtered K and V in
  dedicated warps and write each BF16 result just once. Expect over 10%
  above 128 columns through 4096 versus both current launches and a
  forced extension of the short in-place append.
- **Results.** Pairing alone with in-place append lost up to 11.58%
  in the screen. The direct version measured 15.824 to 11.264 us
  on Inkling 2 Mini shapes with two public pairs of clip tables and
  generated activations. Median speedup +37.63% over dispatch,
  +25.49% against the faster control per pair across 6 GPUs.
  236 of 240 cells reached 5%. The 10% forecast missed some short
  prompts. Keep the existing observer boundary and short path.
  This times preparation and append only.

### Emit empty constrained sampling tiles without a sort

- **Regime.** Constrained BF16 sampling during decode and speculative verification, 131072
  through 262144 logits, 512 candidates per tile, SM75 through SM120. Sparse masks admitting at
  most 64 scattered ids per column or a single contiguous interval of up to 1024 ids.
- **Counted law.** One CTA still reads 1024 bytes of BF16 scores plus any bias or counts on
  every fully banned tile. With 64 scattered ids and 256 or more tiles at least 75% of tiles
  admit nothing. The 16 words are already staged. Vote on the four vectors in the publishing
  barrier and emit the first ids at minus infinity when empty.
- **Prediction.** Expect 15 to 45% off the full partial kernel at support 5 to 64, less on
  singletons. Compare uniform allowed, half-dense and unmasked rows separately.
- **Check.** Compare every stored tile rank with stock and a separate host partial sort. Include
  last tiles with padding, released device-resident masks, bias and no-mask controls. Validate
  counters and support-one storage for both samplers. Require exact results and a conservative
  gain of 5% across the primary grid on at least two GPUs. Reject repeatable control regressions
  above 2% in the aggregate. Report slower cells and controls separately.
- **Measured.** Confirmation on 3 GPUs gave 47.264 to 14.354 us, 3.293x paired and 3.286x
  against the faster stock repeat. 1077/1080 primary cells reached 1.05x, 3 were slower. The
  lowest primary ratio was 0.993x on RTX 5070 Ti at `131072_0_1_1_64`. Other confirmation
  groups include full 0.999x paired and 0.997x strict (411/540 slower, minimum 0.965x), plain
  0.999x paired and 0.996x strict (346/540 slower, minimum 0.973x), singleton 1.260x paired
  and 1.253x strict (173/576 slower, minimum 0.945x).

### Let the Inkling 2 prompt warps walk bias, scores and values without meeting

Before measuring at 67c01e161 (#2493 and #2510). A CTA on a wide
Inkling 2 Mini prefill meets four times over 64 keys, including
conversion of both BF16 cache rows where they land. Read a pair
directly and write it once as halves in alternate buffers. The
warps can then score and use the current pair with one meeting at
the turn. A full-width distance strip beside both pairs needs
100 KiB. Try two half strips or omit the columns which the grouped
rows cannot address. Try reading either one or two steps ahead.
Predict a gain of 8 to 20% on global attention with 16K keys,
0 to 10% on the sliding window, for prompt chunks up to 4096.
Large register and shared memory footprints are the risks.

Compare complete D128 calls against #2493 at 24/8, including both
available 64- and 128-row schedules. The rounded products, ordered
FP32 recurrence, bias, sink, mask and output must agree bytewise
before timing. Use the actual 1024x16 FP32 biases from sliding
layer zero and global layer 17 of Mini. Report the 40 sliding
and 8 global visits separately and together. Use a simple split
only if it wins in practice, with no board or model lookup.

Result. Keep two half strips and the extra register read on the
existing eight-warp launch. Shared storage rises by 16 KiB to
84 KiB (88 KiB for one query head per KV head). Converting at the
register-to-shared write removes a second pass over both planes.
The four-warp launch and the invariant reference keep their work.

The first final-source series used RTX 4070 Ti, 4080 SUPER, 5070 Ti
and 5080, 11 shuffled turns and sliding bias 14 held out from the
pilot. Across 72 cells at ratios 1 through 4, every median paired
speedup over the faster current shape exceeded 5%, median +15.29%.
For Mini, global attention gained 6.88 to 16.04% and sliding gained
16.58 to 23.03%, more than expected. On the 5080, 4096 global
queries after 28672 keys took 14649 then 13702 us at the low end.
On the 4070 Ti, 4096 sliding queries from empty took 799 then
649 us at the high end. On the 4080 SUPER the 64-row control won
the sliding baseline for 1024 queries after 5001, 231 to 199 us.
Times are medians. Speedups use paired ratios.

A separate forward then reverse order with both controls gained
7.51 to 23.94% in 24 Mini cells at 4096 queries on RTX 3090,
4060 Ti, 4080 SUPER and 5080. All measured kernels matched the
original output bytes. The timings cover a complete attention
call with generated Q/K/V and public FP32 distance weights.
The 48-visit estimate excludes cache construction and the rest of
the model. The relative cost of global attention grows with prior
length, so the sliding gain alone would overstate the benefit.

### Transpose an eight-token BF16 shared gate to hold two K splits in one MMA

- **Regime.** A generic one-row shared gate at 5–32 tokens still maps
  the weight to the 16-row side of an MMA. Only one row of the fragment
  contributes. Eight or fewer tokens fit in half of that operand.
- **Prediction.** Put the activations into two eight-row groups for
  adjacent K splits and their weights into the first two columns. This
  halves MMA and warp count for a slice, while keeping the two original
  ordered reductions. Eight ranks of eight splits fit one CTA instead of
  a cluster. Expect 10–20% on CTA schedules and 25–45% on clusters.
- **Acceptance.** Compare like for like on each schedule. Require 5%
  or better on multiple GPUs with independent confirmation. Verify
  nonfinite inputs, incomplete turns, dyadic FP64 dots and every width
  from five to 32. Preserve PDL and the earlier short-call paths.
- **Revision.** In the screen, moving the wide DSM schedule into one
  CTA lost on some widths. Leave that schedule entirely alone. For
  the one-CTA schedule, target complete split pairs. Pack the two
  warp results as float2 and omit the partial-pair checks. Compare
  an unrolled loop, complete-round specialization, and a dynamic
  early stop. Require an improvement in the one-CTA regime and
  preserve all odd-split widths.
- **Confirmation.** On native BF16, choose the complete-round
  specialization where it applies, otherwise the dynamic loop for
  even split counts. Check all tokens from 5 to 32 at every K step
  for correctness, including the stock fallback for an odd split
  count. Use a new seed, keep the 5% threshold.
- **Measured.** Final operator comparison across 5 boards in the selected regime,
  1.082x, 1462/1960 at 1.05x or better, 0 below 1.0x, minimum 1.007x. The weakest cell was RTX 5080 CTA K=4096, rows=20.

### Stage an adjacent KV pair before reducing the current pair in Inkling 2 attention

- **Regime.** D128 grouped decode, three Q heads per KV head. Inkling 2
  Mini visits 40 sliding and eight global layers per pass. The prompt tiles
  do not change.
- **Count.** A warp reads 1,024 K/V bytes and up to 128 relative-bias
  bytes per pair. Six dot reductions take 30 XOR shuffles. At T4 on
  82 SMs a 1,024-key window gives six splits and about 21 pairs per warp.
  Issue the next ten raw words per lane before consuming the current pair.
  Reuse the adjacent slot except at a page edge or a ring wrap.
- **Forecast.** 1.10–1.30× on long walks. Require byte identity and at
  least 5% faster on multiple GPUs. Watch the register cost on short walks.
- **Measured.** CUDA graph events for the attention kernel and join. Real
  Inkling 2 Mini UD-IQ3_XXS relative filters and synthetic activations.
  First screen 1.152× over current, minimum 0.957×. New seed and
  layer 14 sliding or 17 global on 3090, 4060 Ti, 4080S and 5080 gave
  1.177× over current, 1.146× over faster stock with or without RDC,
  99/116 cells at least 1.05×. The shared transpose and a non-RDC
  build can beat this on some workloads. Keep the existing shared layout
  and build. No change in checked split or output bytes.

### Share the exponential in each target log-probability update

- **Regime.** BF16 known targets in prefill or scoring over 131072 to 262144 finite logits.
- **Counted law.** On a rising maximum the local update evaluates exp(old - x), followed by an
  exp(0) contribution. Other lanes use exp(x - old) only. Form one exponential of the smaller
  minus the larger, apply the old scaling or the old contribution, and keep the original
  sequence of rounded products and sums.
- **Prediction.** Expect 8 to 20% less time for whole target log-probability kernels with random
  finite logits. Little benefit for a column of ties.
- **Check.** Require identical output bits and FP64 log-softmax agreement on finite rows,
  including long rises, narrow distributions and partial tiles. Require exact results and at
  least 5% paired speedup on multiple GPUs in the stated regime. Report slower cells and
  controls separately.
- **Measured.** Confirmation on 6 GPUs gave 38.658 to 30.006 us, 1.289x paired and 1.286x
  against the faster stock repeat. 96/96 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.086x on RTX 3070 at `248077_248077_64_0_0`. Other confirmation
  groups include flat 1.213x (0/48 slower, minimum 1.166x), narrow 1.313x (0/48 slower,
  minimum 1.253x), peaked 1.308x (0/48 slower, minimum 1.252x), sweep 1.641x (0/48 slower,
  minimum 1.570x).

### Bound live products to twelve FP32 values per Mamba2 norm lane

The 16-value variant lost up to 15% at 3073..4096 channels on an Ampere board with a single group at long lengths. Keep the existing fallback beyond twelve live products. Check widths from 1025 to 3072 and bypasses with new lengths and counts at the transition. Target >=5% over all admitted cases on at least two generations, expect 15 to 45% aggregate improvement and exact BF16 results.

Measured against 81784a18b on generated inputs. All / 8.200 / 6.000 / 1.367× / 5161/5184 / 11 / 0.974× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). An earlier version retained up to sixteen products. The RTX 3070 slowed to 0.851× at width 3073 with one group and 257 tokens. This version keeps the old CTA above 3072 on every device. Controls above this cutoff use the original kernel in both arms. Per-run cells include repeat board classes. The distribution of large group widths in serving traffic is unknown.

### Share the exponential in each target log-probability update

- **Regime.** BF16 known targets in prefill or scoring over 131072 to 262144 finite logits.
- **Counted law.** On a rising maximum the local update evaluates exp(old - x), followed by an
  exp(0) contribution. Other lanes use exp(x - old) only. Form one exponential of the smaller
  minus the larger, apply the old scaling or the old contribution, and keep the original
  sequence of rounded products and sums.
- **Prediction.** Expect 8 to 20% less time for whole target log-probability kernels with random
  finite logits. Little benefit for a column of ties.
- **Check.** Require identical output bits and FP64 log-softmax agreement on finite rows,
  including long rises, narrow distributions and partial tiles. Require exact results and at
  least 5% paired speedup on multiple GPUs in the stated regime. Report slower cells and
  controls separately.
- **Measured.** Confirmation on 6 GPUs gave 38.658 to 30.006 us, 1.289x paired and 1.286x
  against the faster stock repeat. 96/96 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.086x on RTX 3070 at `248077_248077_64_0_0`. Other confirmation
  groups include flat 1.213x (0/48 slower, minimum 1.166x), narrow 1.313x (0/48 slower,
  minimum 1.253x), peaked 1.308x (0/48 slower, minimum 1.252x), sweep 1.641x (0/48 slower,
  minimum 1.570x).

### Prepare Gemma 4 shared-KV queries without the cache writer

- **Regime.** After the last KV owner, E2B and E4B have 20 and 18
  query-only layers (decision 277). Decode and verification issue short
  rows. Only scoring or calls retaining many outputs keep long rows.
- **Prediction.** On whole groups with one warp per head, fetch Q and
  gain while forming the angle table. Remove unused cache addressing
  and role selection. Preserve the FP32 warp reduction and the optional
  Hadamard basis. Expect 5-20% over prior launches on short calls.
- **Guard.** No KV or PDL dependency, aligned gain, D256 or D512 and
  eight whole warps per original block. Split to two four-warp CTAs
  only if every resulting CTA can start on its own SM. No new workspace.
- **Results.** On eight heads through T64 with repeated addresses,
  3.432 to 2.808 us (+21.82% vs dispatch, +15.38% vs the best forced prior
  entry). Rotating addresses, 3.200 to 2.568 us (+22.33% and +16.50%).
  All 228 confirmation cases including H16/24/32 gave +20.45% and
  +14.22%. Rotation across 140 cases gave +19.95% and +13.25%, worst
  -0.38% vs forced. Complete BF16 output comparison on generated
  query, gain and position arrays. No generation timing.

### Give a warp alternating queries on shared Gemma 4 KV

- **Regime.** D256 or D512 global and sliding shared-KV prefill, at least 16 queries and one CTA per token. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  gemma4_fused/gemma4_fused.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** When shared KV removes K and V work, the mixed QKV kernel still
  branches on both roles, weight nullability and output type. Dispatch the
  existing query-only specialization to long grids too. Let each warp apply
  its angles to successive query heads with the same coefficient loads.
- **Prediction.** 0.68 to 0.95 of the old query preparation time on the shared-KV envelope. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 1392 target cases, median stage time moved from
  16.2489 to 13.7360 us. The geometric mean paired speedup was 1.171x.
  The confirmation ranged from 1.091x to 1.250x per GPU.
  1132 cases cleared 1.05x, 10 lost and the weakest reached 0.963x.
  Both arms passed the independent reference and byte checks.

### Reuse D256 text rotary coefficients across adjacent heads

- **Regime.** Qwen-family single-axis text Q/K normalization and rotation.
  Keep the original three-warp kernel through 256 tokens. Above that
  width, admit the five registered geometries while the Q and K input
  and output occupy at most a quarter of reported L2. Missing L2 leaves
  the original cutoff in place. Keep the pending calibrated law separate.
- **Count.** Each head reads and writes 256 BF16 elements. A warp works
  on two consecutive heads, cutting 64 angle evaluations to 32. Even Q
  and K counts prevent crossing the gain boundary. Each head keeps its
  own sum, inverse, intermediate BF16 rounding and original rotation.
  Four warps flatten eight heads per block without a shared table.
- **Prediction.** After a dedicated producer lost on small calls and
  unbounded pairs lost on long rows, predict 10 to 45 percent against
  the current split inside the quarter-cache limit. Check the last
  admitted width and its successor with a fresh seed.
- **Result.** Six cards and 212 admitted cells gave +27.70% over the
  dispatched split and +14.29% over the faster of split and forced old
  fusion. All 106 warm cells exceeded +5% over both. After a 128 MiB
  sweep the latter gain fell to +3.52% and 14 cells lost up to 10%.
  Every Q and K field matched. These are isolated operation timings.
  The fitted constant is recorded in fitted_holdouts.h.

### Bound the candidate count with the weakest qualifying warp champion

- **Regime.** Two to twenty raw log probabilities over 131072 to 262144 BF16 values.
- **Counted law.** Each of 32 warps exports an exact best key. The requested rank among these is
  a lower bound for that rank in the block. The strongest third key in any thread bounds every
  missing key from above. Rank just the two leading entries of each thread above both cuts once
  coverage is proven.
- **Prediction.** Expect 10 to 25% off the full kernel at five and twenty alternatives. Ties and
  a single dominant stripe may fall back to a full radix scan.
- **Check.** Check exact ids, values and sampled probability bits, with a CPU FP64 oracle.
  Include forced fallback, tails, all equal logits and non-finite controls. Compare to the
  unbounded two-leader list. Require exact results and at least 5% paired speedup on multiple
  GPUs in the stated regime. Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 48.046 to 39.651 us, 1.212x paired and 1.209x
  against the faster stock repeat. 120/120 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.089x on RTX 3080 at `131072_131072_16_0_20`. Other confirmation
  groups include signed zeros 2.639x (0/80 slower, minimum 2.457x), rising 2.561x (0/80
  slower, minimum 2.398x), stride collisions 0.854x (80/80 slower, minimum 0.781x), sparse
  peaks 1.209x (0/80 slower, minimum 1.093x), other widths on Gaussian inputs 1.016x (61/120
  slower, minimum 0.980x). The evidence includes every width and mode.

### Bound Inkling 2 depth mixes by live state count

- **Regime.** The two-launch BF16 depth mix on RTX 3090, RTX 4060 Ti, RTX 4080 SUPER, RTX 5080. For
  Inkling 2 Mini, 108 of 120 visits use two to four states. The per-token
  single-query route for wide grids stays unchanged.
- **Law.** At H2304 each token uses nine 256-thread CTAs. A two-state message
  with four queries spends 30 warp reductions on ten live terms. Its output
  serially adds twelve broadcasts and folds twelve state values per channel.
  Bound both kernels at 2, 4, 6 or 12 states while retaining the scratch pitch,
  chunk order and a final positive-zero addition for the sign of a rounded zero.
- **Prediction and refutation.** The earlier one-barrier experiment missed.
  Its best whole-mix mean was 1.024×. For the compact path predict 5–12% on
  output and 6–15% on both kernels. Require byte identity and a 1.05×
  whole-mix mean over stock on at least two GPUs.
- **A/B.** Block 11 then block 17 from Inkling 2 Mini UD-IQ3_XXS with
  generated BF16 states. Seven then nine shuffled forward/reverse pairs.
  Block 17 at T1/2/3/4/8/16/32, nine state-query shapes, gave
  RTX 3090 1.214×, RTX 4060 Ti 1.280×,
  RTX 4080 SUPER 1.206×, RTX 5080 1.183×.
  Output alone 1.151×, both kernels 1.220×, T3–4 1.177×.
  219/252 shape-device cells reached 1.05×. The five-state mean was
  1.044×. Synthetic H256/1024/2312/4096 minimum 0.982×.
- **Cost.** The exact-count control averaged 1.257× but requires separate
  three- and five-state instantiations. The rounded bounds add seven kernels
  and 49,536 / 60,544 bytes of text in CUDA 13.4.59 SM86+89 / SM120a builds.
  No added launches, scratch or device facts. Token latency is unmeasured.

### Use one four-stream block after two waves of PLE columns

The materialized Qwen residual is 0.70x at worst when mapped to a narrow grid and 1.29 to 1.73x with at least two blocks per SM at 256 columns. Convert the existing BF16 store to a typed store, reuse the same schedule for FP32, preserve the linear index path for smaller grids. Check separate and aliased results, odd widths and prompt tails. Predict over 1.2x on all generations and require at least 1.05x in aggregate with no losing generation. Screened 2048 through 4096 channels. Confirm on new shapes and seeds.

Measured against 4f786813b on generated inputs. All / 10.119 / 7.069 / 1.431× / 1652/2082 / 109 / 0.911× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). The screen explored streams together and separately at several CTA sizes. In an early in-place check the host readback overwrote the next input. Resetting from a separate immutable host copy fixed the comparison. Discarded that run. Small grids lost as much as 30% without the occupancy guard. At large widths the new path can also become bandwidth limited, notably on Ampere. The operator runs once at the PLE boundary. The benchmark uses the FP32 specialization in isolation.

### Unpack eight Q6 embedding codes with exact half pairs on bulk prefill

- **Regime.** Native Q6 G64 FP16 embeddings in prefill with at least 2 MiB of BF16 writes.
  Widths 2048 to 6144, both scattered and repeated ids. Short gathers and destination offsets
  stay on the original path.
- **Counted law.** Each 128-bit store replaces two quartet stores. Spread the two upper-bit
  bytes across the four nibbled bytes, toggle sign bit five, then add a half exponent of ten. At
  1024 all six-bit integers are exact. A packed subtraction of 1056 sign-extends each code
  before FP32 scaling. Require 1024 blocks worth of output to amortize conversion. Earlier
  experiments at 256 blocks showed up to 18% losses on repeated ids.
- **Prediction.** Expect 8 to 18% throughput gain in the bulk regime. Include threshold
  neighbors and both independent and repeated rows. Freeze the larger threshold for a new screen
  and confirmation.
- **Check.** Call the production embedding launcher. Verify all BF16 outputs against a scalar
  signed-code unpack with independent scale reconstruction. Check offset fallbacks, boundary
  rows, written extent and stock output. Require exact results and a conservative gain of 5%
  across the primary grid on at least two GPUs. Reject repeatable control regressions above 2%
  in the aggregate. Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 9.230 to 8.397 us, 1.099x paired and 1.091x
  against the faster stock repeat. 573/730 primary cells reached 1.05x, 44 were slower. The
  lowest primary ratio was 0.964x on RTX 4070 Ti at `2048_1_512_1_0`. Other confirmation
  groups include offset 1.000x paired and 0.998x strict (77/105 slower, minimum 0.986x), short
  1.000x paired and 0.994x strict (334/460 slower, minimum 0.884x).

### Use one four-stream block after two waves of PLE columns

The materialized Qwen residual is 0.70x at worst when mapped to a narrow grid and 1.29 to 1.73x with at least two blocks per SM at 256 columns. Convert the existing BF16 store to a typed store, reuse the same schedule for FP32, preserve the linear index path for smaller grids. Check separate and aliased results, odd widths and prompt tails. Predict over 1.2x on all generations and require at least 1.05x in aggregate with no losing generation. Screened 2048 through 4096 channels. Confirm on new shapes and seeds.

Measured against 4f786813b on generated inputs. All / 10.119 / 7.069 / 1.431× / 1652/2082 / 109 / 0.911× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). The screen explored streams together and separately at several CTA sizes. In an early in-place check the host readback overwrote the next input. Resetting from a separate immutable host copy fixed the comparison. Discarded that run. Small grids lost as much as 30% without the occupancy guard. At large widths the new path can also become bandwidth limited, notably on Ampere. The operator runs once at the PLE boundary. The benchmark uses the FP32 specialization in isolation.

### Share the INT8 G64 cache write across eight adjacent lanes

- **Regime.** Standalone D256 full append with two or four KV heads. One
  warp owns a token-head. The scalar mapping gives every lane two values
  from each of four groups and repeats the represented scale work.
- **Mechanism.** Load eight contiguous BF16 values per lane. Keep the
  ordered H256 butterfly on K. Each group now needs three XOR maxima and
  one represented scale per lane per plane. Write eight bytes per lane.
  Use the prior coalesced body if either source lacks 16-byte alignment
  or either code plane lacks 8-byte alignment. No new scratch or grid.
- **Controls.** Keep the two- and eight-warp schedules and the H2 page
  path. Compare against all applicable stock schedules on each call.
  A displaced per-lane scalar fallback regressed and was discarded.
- **Result.** RTX 3090, 4070 Ti, 4080S, 5060 Ti, 5070 Ti, 5080. Across 740 admitted
  cells, medians were 2.240 to 1.728 us (+25.33% vs dispatch, +22.73%
  vs forced best). 722/740 gained at least 5% vs forced best.
  Worst vs forced best was -2.40%.
  At T4096 the median vs forced best was +0.63% across 12 cells.
  The 120 shifted calls kept the previous body (+0.00% vs dispatch).
  This measures generated data and standalone writes. Grouped attention
  can fuse the write at short widths. No end-to-end speedup is implied.

### Gather the winning draft rows in one warp

- **Regime.** DFlash, Gemma and MTP draft top eight. The final block holds up to 256 lists of
  eight, one list per thread.
- **Counted law.** The block currently lets each thread scan eight winners and uses a variable
  rank to index its own list. Gather the eight original row slots in the final warp instead.
  Drop that per-thread dynamic index and the last cross-warp handoff. Preserve the existing sum,
  noise and adjustment order.
- **Prediction.** Expect 5 to 15% off the full draft kernel including the last CTA on sampled
  columns, with id lookup costing extra where present.
- **Check.** Audit token ids with a host top-eight oracle, compare all three outputs bytewise
  with the current kernel, preserve arrivals, and include greedy and noise plus bias cases.
  Require exact results and at least 5% paired speedup on multiple GPUs in the stated regime.
  Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 9.983 to 8.992 us, 1.110x paired and 1.105x
  against the faster stock repeat. 296/360 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.013x on RTX 3090 at `248320_0_24_1_0`. Other confirmation groups
  include greedy 1.130x (0/120 slower, minimum 1.028x).

### Bound FOLD window reads by live octets in dual panels

- **Regime.** DFlash FOLD at D128 with 32 slots per plan and no more than three row CTAs per SM. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  dense/context/fold.cuh at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The dual-branch path helps full histories. With one visible tile the
  window-only path still issued 32 broadcasts, costing up to 26%.
  Dispatch by live octets before prefetch, so a short call can issue
  only eight vector reads. Retain the predicates on all live writes.
  Both branches execute concurrently when the history exceeds the window.
- **Prediction.** 0.55 to 0.88 of current time on either branch mix. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 2156 target cases, median stage time moved from
  2.9908 to 2.1449 us. The geometric mean paired speedup was 1.346x.
  The confirmation ranged from 1.298x to 1.408x per GPU.
  2100 cases cleared 1.05x, 7 lost and the weakest reached 0.953x.
  Both arms passed the independent reference and byte checks.

### Gather the winning draft rows in one warp

- **Regime.** DFlash, Gemma and MTP draft top eight. The final block holds up to 256 lists of
  eight, one list per thread.
- **Counted law.** The block currently lets each thread scan eight winners and uses a variable
  rank to index its own list. Gather the eight original row slots in the final warp instead.
  Drop that per-thread dynamic index and the last cross-warp handoff. Preserve the existing sum,
  noise and adjustment order.
- **Prediction.** Expect 5 to 15% off the full draft kernel including the last CTA on sampled
  columns, with id lookup costing extra where present.
- **Check.** Audit token ids with a host top-eight oracle, compare all three outputs bytewise
  with the current kernel, preserve arrivals, and include greedy and noise plus bias cases.
  Require exact results and at least 5% paired speedup on multiple GPUs in the stated regime.
  Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 9.983 to 8.992 us, 1.110x paired and 1.105x
  against the faster stock repeat. 296/360 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.013x on RTX 3090 at `248320_0_24_1_0`. Other confirmation groups
  include greedy 1.130x (0/120 slower, minimum 1.028x).

### Transpose Q scales once per eight rows in parallel INT8 prompt attention

- **Regime.** The parallel D256 INT8 prompt kernel encodes each query
  again for every key block. The sweep encodes once and stays unchanged.
- **Mechanism.** Reuse the cache packet loader from #2582 for eight
  neighboring BF16 elements. Keep the query scale in FP32. Lane 8g+r
  retains the scale of row r, group g. After eight rows, each lane reads
  four such scales by shuffle, in its MMA row order. Write the eight
  codes to their former shared locations. No extra storage or barrier.
- **Control.** Transposing in both schedules lost as much as 3.11% at
  long histories. Keep the original sweep. Check all BF16 bit patterns,
  four head pairs and the full result including the merge.
- **Result.** RTX 3090, 4080S, 4090, 5060 Ti, 5080, 5090. On 398 fully parallel
  calls, 58.368 to 52.500 us, +8.36% median and +6.70% by total time.
  Including mixed calls, +7.22% median, 293/453 at least 5% faster.
  With 8192 preceding keys the active calls gave +4.41% (+1.43% by total
  time). Worst active change -0.45%. Across all 528 calls including the
  pure sweep controls, +6.12% median, +1.24% by total time. Generated Q
  and a prefilled cache. This excludes the cache writer and every
  projection. Widths through 256 require the prefill route.

### Reduce the number of contenders for a large BF16 argmax

- **Regime.** At least 1,024 current tiles across all columns, columns aligned to 16 bytes, e.g.
  four or more large-vocabulary predictions.
- **Counted law.** A CTA currently reads 512 BF16 entries and contends for a per-column atomic
  winner. Retaining a tile-local 16-bit index allows 1024, 2048 or 4096 entries per tile. The
  8-wide pack halves the number of active lanes. Compare with 4-wide at 2048 to isolate the
  effect of contention. Keep smaller grids on the stock path.
- **Prediction.** Expect 8 to 20% off the full kernel if thread-level work offsets the reduction
  in occupancy. Select one width at screening, freeze it before confirmation. Report one-column,
  two-column, ties and prior winning id separately.
- **Check.** Compare against a host serial argmax on signed zero, NaN, infinity, ties across
  adjacent tiles, misaligned starts, arbitrary incumbent ids and poisoned padding. Restore
  output before every measurement outside events. Require exact results and at least 5% paired
  speedup on multiple GPUs in the stated regime. Report slower cells and controls separately.
- **Measured.** Confirmation on 9 GPUs gave 15.635 to 11.877 us, 1.321x paired and 1.265x
  against the faster stock repeat. 121/153 primary cells reached 1.05x, 14 were slower. The
  lowest primary ratio was 0.824x on RTX 3090 at `262144_262144_2_0_0`. Other confirmation
  groups include gaussian 1.396x (1/144 slower, minimum 0.920x), retained 1.106x (25/153
  slower, minimum 0.829x), small-grid 0.947x (138/189 slower, minimum 0.713x), stale 1.310x
  (4/144 slower, minimum 0.836x), ties 1.196x (17/153 slower, minimum 0.889x).

### Stream the separate GeGLU on thin BF16 planes

- **Regime.** Gemma 4 PLE rejects the short fused gate above 64 tokens.
  Width 256 with a 35- or 42-layer multiplier then uses a separate
  activation. Its flattened pair stream divides by the width per lane.
- **Prediction.** Four values per thread, dense gate and output indexing
  and a shift for the multiplier should save 5-30% against dispatch while
  data are reused. Expect little margin when limited by external bandwidth.
  Require the same output bytes as the pair stream.
- **Scope.** Separate aligned width 64, 128 or 256 above 64 tokens.
  The wide early return still precedes this test. No new temporary,
  reduction or launch. One additional entry costs 2,560 bytes of device
  text on SM86 and SM89 and 2,816 on SM120a in the pre-link build.
- **Result.** With eight rotating addresses, 255 cases on RTX 3080,
  4080S, 5060 Ti, 5070 Ti and 5080 gave +21.40% vs dispatch and +9.04% vs
  the fastest existing grid. At width 256 with the two model strides,
  1.914 to 1.552 us (+22.28% and +8.45%). Cycling all multiplier
  slices and reusing gate and output, 96 cases gave +20.30% and +6.45%.
  The additional 48 cases alone gave +19.72% and +4.62%.
  Ordinary prompts retain only requested columns after the final KV
  owner. Testing the 14/35 and 23/42 full-width prefixes in layer order
  gave +24.97% and +9.13% across 48 cases.
  Full rotation of all three buffers gave +4.22% and +0.50% in the
  first group and +5.90% and +0.45% in a second group. Worst full-rotation
  change -1.05% vs dispatch and -3.18% vs forced. Generated inputs,
  isolated activation, no inference timing.

### One channel per lane below one Qwen gate wave

Scalarize the paired HC gate on underoccupied grids. Only double the width when H*T<=256*SM and the prompt would occupy at most one CTA per SM. Check a fresh seed and layouts on RTX 30 through 50, same sigmoid sequence and BF16 words. Predict 6–10% geometric in the target regime. Require +5% on two generations and a non-losing mean on the third.

Measured against 4f786813b on generated inputs. All / 1.323 / 1.240 / 1.068× / 269/395 / 4 / 0.992× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). The unrestricted scalar kernel was slower on wide Blackwell prompts. Charging a full warp pair to each 64-thread block was less consistent. Some Blackwell results are below +5%, listed by GPU. No overlapped predecessor or dependent is in the timing.

### Ordered PLE gate bounds on short calls

- **Regime.** Qwen4 and Flash-Next use eight or ten 256-channel chunks per stream.
  Below 4,096 total chunks each output CTA computes its tap factors, including
  the serial sum of 32 or 40 value partials. The additional grid fence of
  [#1833](https://github.com/Brontir/NInferno/pull/1833) remains for long calls.
- **Mechanism.** Expose the two loop bounds to the compiler without writing
  the argument. Its partials follow the original order. Check residency
  with the chosen entry. Other widths still have the runtime bounds.
- **Controls.** Mutating the parameter placed up to 200 bytes on the stack
  on SM120a and lost badly. Read-only bounds in both the gate and the
  coordinate arithmetic beat specializing just the gate on the SM120a screen.
  Unconditional factor reuse adds a grid barrier to each short call.
- **Result.** Across RTX 2080 Ti, 3090, 4090, 5070 Ti and 5080, reused inputs
  gave 1.195× and rotating addresses beyond twice L2 gave 1.144×.
  Five of 390 eligible cases lost time, all on the 4090, worst 0.971×.
  The replay compared residual, normalized, history and partial buffers.
  These are isolated cooperative launches with generated inputs.

### Publish DSA stable indices with two warp ballots

- **Regime.** NemoChonk DSA top 2048, 2050 to 8192 visible keys, resident score rows. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  dsa/dsa.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** A CTA writes 1024 positions in strict source order. The current emission
  uses two five-stage scans and three CTA barriers per 1024 scores. A pair of
  32-bit ballots gives exact greater and equal ranks locally. Count both in
  packed integers and combine the 32 warp totals in two reductions on SM80+.
- **Prediction.** 0.60 to 0.94 of the row selector time. Test split selection as well. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 768 target cases, median stage time moved from
  6.4000 to 5.5680 us. The geometric mean paired speedup was 1.150x.
  The confirmation ranged from 1.143x to 1.160x per GPU.
  768 cases cleared 1.05x, 0 lost and the weakest reached 1.095x.
  Both arms passed the independent reference and byte checks.

### Give short standalone FP8 cache appends two warps per CTA

- **Regime.** D256 FP8 E4M3 cache append. The H2 B1 page schedule at
  T>=128 keeps precedence. Otherwise two warps replace eight if H*T>=8
  and B*H*T<=2*SMs. The rule already applies to INT8. It avoids leaving
  most SMs idle on short grids while bounding the extra CTAs.
- **Mechanism.** Template the row stride in direct and batched launches.
  Every warp keeps the same token-head arithmetic and scale rounding.
- **Controls.** Force the previous fill and H2 B1 page kernels. Separate
  K and V CTAs were faster again on Ampere. Keep the smaller change
  here because it reuses one implementation and one existing grid rule.
- **Result.** RTX 3060, 3090, 4080S, 5060 Ti, 5070 Ti, 5080. Across 385 admitted
  cells, medians were 1.744 to 1.536 us (+16.49% vs dispatch, +16.28%
  vs forced best). 375/385 gained at least 5% vs forced best.
  Worst vs forced best was -0.39%.
  The 704 bypass cells, including T4096, used the original body
  (+0.00% vs dispatch). No new scratch, encoding or fused path.
  This measures generated data and standalone writes. Grouped attention
  can fuse the write at short widths. No end-to-end speedup is implied.

### Fill spare SMs during Qwen4 PLE slot moves and rollback

The incumbent launches 16 CTAs per sequence. At 81920 FP32 words each lane makes five float4 transfers. Screening also tried two smaller CTAs and a wave cap. Pick one transfer per lane while the original grid has fewer than two CTAs per SM. Keep the 16-stripe grid for busy launches and strides outside 16385..67108864. Predict 10 to 30% on small batches across generations. Count self moves even though a pure no-op gets slower. Check move, move plus keep and rollback byte-for-byte against a host oracle. Require >=5% at operation level on at least two generations including misses. Report stock-against-stock controls separately.

Measured against 4f786813b on generated inputs. All / 2.967 / 2.393 / 1.240× / 632/760 / 37 / 0.857× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). Move alone 1.249x, move plus keep 1.217x, return 1.271x. A single same-slot move without keep exits immediately. Extra empty blocks cost up to 14.3% in speed in that regime. Those no-ops count against the primary result. Host dispatch and a full decode step are outside these numbers.

### Decode signed three-bit embeddings in whole 24-bit packets

- **Regime.** Generic prefill embeddings, 2048 through 6144 features and at least 262144
  outputs. Signed Q3 G64 and G128 groups.
- **Counted law.** Reading four three-bit codes at a time leaves every other lane at a half-byte
  boundary and computes separate byte shifts. Read a full 24-bit packet aligned on eight codes.
  All shifts become fixed constants and the group scale is shared by eight conversions. Compare
  a 64-thread layout and two parallel 128-bit stores.
- **Prediction.** Expect 15 to 45% lower time across both signed three-bit codecs on the primary
  prefill grid.
- **Check.** Exercise the original packed dispatcher. Compare all BF16 outputs against a scalar
  unpack of the packed byte planes and the production baseline. Check alignments, guards and
  short controls. Preserve the final FP32 product. Require exact results and a conservative gain
  of 5% across the primary grid on at least two GPUs. Reject repeatable control regressions
  above 2% in the aggregate. Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 5.678 to 4.432 us, 1.283x paired and 1.268x
  against the faster stock repeat. 654/700 primary cells reached 1.05x, 20 were slower. The
  lowest primary ratio was 0.940x on RTX 3070 at `5120_0_384_1_16`. Other confirmation groups
  include offset 0.997x paired and 0.984x strict (47/50 slower, minimum 0.923x), short 1.000x
  paired and 0.985x strict (243/300 slower, minimum 0.913x).

### Mixed IQ2 experts on the eight-slot exact tile

**Regime.** Decision 313 splits mixed experts into two A16 launches. At K2048, T1–32,
schedule 0, each half still uses the generic path after decision 377. Pinned Qwen4 35B-A3B
UD-IQ2_XXS has 24/40 trunk banks with IQ2_XXS Gate and IQ2_XS Up. Use complete 16-row
tiles with eight K warps and two 128-value steps per warp. Keep the rounded BF16 gate.

**Law.** A full CTA reads 16 × 8 × 66 = 8448 Gate bytes or 16 × 8 × 74 = 9472 Up bytes.
Each lane joins 2 × 2 × 8 = 32 indices and signs. Stage 512 magnitude words and 256 sign
masks (3072 bytes) for Gate and reuse the IQ2_XS selector for Up. The existing step tile
removes tail and role checks and distributes the ordered sums without changing their order.

**Prediction and test.** Before the first screen, expect 1.12–1.30× on both projections
together over the generic halves, and require byte equality at the intermediate and output.
The layer-0 screen gave 1.367× from the tile, 1.074× from selectors and 1.480× combined.
Predict 1.30–1.55× on held-out layer 23. Measured 1.464× direct and 1.487×
relocated in 260 T1–64 cases on 3070/3090/4090/5080. Wider T stress the same schedule.
Pairing the two Up loads helped the RTX 5080 and lost on the RTX 3090. A separate
single-CTA two-codec experiment reached 1.772× on layer 0 and needs joint dispatch.

**On our boards** (decision 417): served in `exact`, +6 % with one chat and +8 % with two on an RTX 3060,
4070 Ti SUPER and 5070 Ti, texts the same to the byte. Kept.

### Give each SM four query packet blocks before coarsening QSA rotation

- **Regime.** Qwen4 FP8 query rotation, D256, width >=32, input and scratch fit in L2 and at least sixteen head rows per SM. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  qwen4_qsa/sparse_attention.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** Two CTAs per SM filled the largest GPU but on another Blackwell
  part the grid still lost four percent at 40 and 56 tokens. Use one block
  per scheduler on the measured four-scheduler GPUs. Compare coarsening to
  the original warp kernel at both sides of that occupancy threshold.
- **Prediction.** 0.60 to 0.94 of the old rotation time in the occupied cache-resident band. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 1544 target cases, median stage time moved from
  4.5236 to 3.9511 us. The geometric mean paired speedup was 1.171x.
  The confirmation ranged from 1.034x to 1.713x per GPU.
  1356 cases cleared 1.05x, 3 lost and the weakest reached 0.984x.
  Both arms passed the independent reference and byte checks.

### Assign one 16-token stripe to each wide result collector

- **Regime.** The wide tile sometimes splits its last wave entirely
  among helpers. A collector warp then reloads the handed sums of a
  32-row tile. For 64- and 96-column units a grouped reader still
  folds 32 tokens before writing any output. Small final waves leave
  capacity for more readers.
- **Prediction.** Give each warp 16 tokens and rebalance the CTA count.
  The per-reader data falls almost by half, with duplicate unit reads.
  Also compare an extra group of in-flight parts. Expect 10–30% when
  the resulting reader grid fits a single wave and little at saturation.
- **Acceptance.** Use actual plans requiring a collector, exercise
  store, residual and gated consumers, compare bytes and independent
  exact constants. Require at least 5% on multiple families and a
  fresh input sweep. Preserve the full ordered accumulation.
- **Confirmation.** Above four reader warps per SM, extra readers
  started to lose on saturated plans. Keep the existing mapping above
  half a full warp block per SM and all 32-column plans. Change seed,
  sizes and grid widths and check a real Q4_K tile and collector.
- **Measured.** Final operator comparison across 5 boards in the selected regime,
  1.156x, 2464/2662 at 1.05x or better, 2 below 1.0x, minimum 0.991x. The weakest cell was RTX 5090 activeaddC64N2048W2R1 K=2560, rows=17.

### Resolve wide INT8 QSA bitmaps without serial bit enumeration

- **Regime.** A live Qwen3.8-Flash-Next Q2_0 graph at width one and batch
  one uses 33 bitmap words despite only 3008 visible tokens. #2047 only
  handles 2 to 32 words. Larger bitmaps still use a CTA scan and then
  clear each selected bit serially to publish logical pool numbers.
  Do not assume unused capacity is always empty or infer density from rank.
- **Law.** A split needs 32 consecutive set bits. In 33–64 words the CTA
  path still pays four barriers, and threads containing all selected bits
  in their word execute up to 32 serial clears. Pack two distinct 32-word
  prefix scans into one unsigned register, one unsigned 16-bit field per
  slab. No carry can cross since each sum is at most 1024. The destination
  ordinal picks its own half, even when a split straddles the boundary.
  Resolve both source words before selecting the right one. Publish physical
  addresses directly, leaving one CTA barrier and the existing Q overlap.
- **Alternatives.** P uses packed halfword prefix sums. C pairs adjacent
  words per lane and resolves a second local rank after one prefix search.
  R obtains one warp reduction per 32-word slab and only resolves the slabs
  overlapping its split. This can scale to longer contexts, but long
  dependency chains could erase its gains. J lets the four CTA warps own
  one slab each using CTA totals, relying on a second synchronization.
- **Prediction before timing.** Use E+L itself as the stronger control.
  P or C saves 6–15% at 33 to 64 words and one through four rows, R 2–10%
  and J 3–10%. Expect diminishing returns at larger batches. Reject variants
  below 5% against the fastest alternative on multiple real-input devices
  or consistently losing over 1% in their served regime.
- **Check.** Exact scratch and output bytes on poisoned rows, noncontiguous
  selected sets, split tails, invalid suffixes, launch offsets, both head
  counts, sets crossing words 31/32 and 63, all-live and sparse selections.
  Never modify narrow, one-word or whole-row fallback paths.

- **Replication on master.** Separate the rank lookup from the shared
  logits and early Q loads in #2142. Expect 5–15% at width one and 33 words.
  The control is the production producer from 2206ee76a, rebuilt for the
  same architecture. Always require identical A/B workspace and outputs.
  Check the capture output separately, since replay on a different GPU
  may itself differ from the capture running the unmodified producer.

- **Narrower replication, registered before new measurements.** On
  2206ee76a the first wide launch lost 2.3–2.6% in two 24-head cases on
  RTX 5070 Ti at 64 words. That refutes a switch for every split grid.
  The warp lookup repeats the same prefix operation in all four warps.
  It saves barriers when latency is exposed. When many CTAs are available,
  their independent execution hides part of the wait. Keep the paired
  path only at up to one wave, using the existing four-resident-CTA
  budget. In the first screen the 206 cases at or below one wave had
  a 1.116x median and 1.004x minimum. A further 94 cases had a 1.034x
  median with two regressions over 1%. Verify one row below the boundary,
  at it and one beyond it, with new positions. Predict 5–15% at width one
  and 1–10% near the boundary and no loss over 1%. Keep the original CTA
  path above the boundary and report the two failed cells again.

- **Half-wave replication, registered before confirmation.** The full-wave
  guard still lost 1.06–1.68% at 19 and 20 rows, 24 query heads and
  64 words on RTX 5090. Across all eight GPUs it passed 1.05x in
  145/176 affected cases, including 80/80 single-query cases. Remove
  the saturated region. Dispatch only up to half of the same four CTA
  budget. Expect 5–15% at width one and 2–12% at this new boundary.
  Measure the same original full-wave failures as unchanged controls.
  Add the same half-wave conditions to a build with #2142 to separate
  the gains from overlap with other changes. Reject if a retained
  shape consistently loses more than 1%.

#### Paired-word scan confirmation

Measure 2206ee76a before and after the patch in separate shared objects,
then repeat on #2142 and its three-way merge with this patch. The
confirmation keeps two CTAs per SM or fewer. Use actual production
CUDA translation units. Isolate producer launches for one timing pass
and replay with merge for another. Report medians of paired ratios of
the two leg means in alternating ABBA/BAAB CUDA event rounds. Compare
poisoned output and all workspace bytes before timing.

An unrestricted screen cleared 1.05x in 201/300 cases (median 1.093x)
but lost on RTX 5070 Ti at 24 heads, batch eight and 64 words. With
a one-wave limit it passed 145/176 cases on eight GPUs, but two new
cases at 24 heads and 64 words lost over 1% on RTX 5090. At 19 rows
21.106 us became 21.326 us, at 20 rows 22.046 us became 22.410 us.
These grids now stay on the original CTA scan.

Fresh sparse masks, incomplete words, 16 and 24 heads, the 32-
and 65-word controls and all four previously losing cells. Include
one query and counts near the half-wave boundary. Sixteen producer
rounds, twelve with merge. Count thresholds on the unrounded ratios.
The 24-head, two-row, 64-word case on #2142 and RTX 4070 Ti Super
displayed 1.050x but measured 1.049999963x and did not pass. Do not
count repetitions as separate cells.

| Producer | Cases | ≥1.05x | Median | Minimum | >1% slower |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2206ee76a | 170 | 159 | 1.127x | 1.016x | 0 |
| RTX 3060 | 16 | 15 | 1.096x | 1.047x | 0 |
| RTX 3090 | 22 | 21 | 1.118x | 1.046x | 0 |
| RTX 4060 Ti | 22 | 22 | 1.143x | 1.085x | 0 |
| RTX 4070 Ti | 22 | 22 | 1.145x | 1.098x | 0 |
| RTX 4070 Ti Super | 22 | 22 | 1.141x | 1.076x | 0 |
| RTX 4090 | 22 | 22 | 1.132x | 1.059x | 0 |
| RTX 5070 Ti | 22 | 18 | 1.114x | 1.016x | 0 |
| RTX 5090 | 22 | 17 | 1.116x | 1.021x | 0 |
| One query | 92 | 91 | 1.144x | 1.047x | 0 |
| Changed with merge | 170 | 152 | 1.095x | 1.014x | 0 |
| Unchanged controls | 144 | 0 | 1.000x | 0.995x | 0 |
| #2142 | 170 | 169 | 1.165x | 1.050x | 0 |
| RTX 3060 | 16 | 16 | 1.174x | 1.082x | 0 |
| RTX 3090 | 22 | 22 | 1.160x | 1.072x | 0 |
| RTX 4060 Ti | 22 | 22 | 1.176x | 1.057x | 0 |
| RTX 4070 Ti | 22 | 22 | 1.152x | 1.053x | 0 |
| RTX 4070 Ti Super | 22 | 21 | 1.146x | 1.050x | 0 |
| RTX 4090 | 22 | 22 | 1.145x | 1.073x | 0 |
| RTX 5070 Ti | 22 | 22 | 1.178x | 1.124x | 0 |
| RTX 5090 | 22 | 22 | 1.196x | 1.131x | 0 |
| One query | 92 | 92 | 1.173x | 1.082x | 0 |
| Changed with merge | 170 | 166 | 1.109x | 1.029x | 0 |
| Unchanged controls | 144 | 0 | 1.000x | 0.996x | 0 |

The two former RTX 5070 Ti losses measured 1.0001x and 1.0000x.
The two former RTX 5090 losses measured 1.0001x and 0.9998x.

Twelve captured Qwen3.8-Flash-Next Q2_0 layers at rank 3007, 24
heads, one query, 33 words. Reuse page numbers, selection bits,
Q and gate vectors, K/V bytes and their scales from RTX 4070 Ti
Super. Five separate allocations, two graph repetitions per set,
24 rounds. Times in microseconds per producer. The same producer
kernel applies on this capture under both guards.

| Baseline | RTX | Before | After | Speedup | Lowest round | ≥1.05x | With merge |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2206ee76a | 3060 | 20.474 | 17.572 | 1.165x | 1.163x | 24/24 | 1.137x |
| 2206ee76a | 4070 Ti | 13.675 | 11.593 | 1.180x | 1.178x | 24/24 | 1.150x |
| 2206ee76a | 4070 Ti Super | 13.248 | 11.076 | 1.196x | 1.194x | 24/24 | 1.153x |
| 2206ee76a | 4090 | 12.706 | 10.624 | 1.196x | 1.195x | 24/24 | 1.155x |
| 2206ee76a | 5090 | 13.338 | 12.271 | 1.087x | 1.085x | 24/24 | 1.079x |
| #2142 | 3060 | 15.748 | 13.152 | 1.198x | 1.194x | 24/24 | 1.151x |
| #2142 | 4070 Ti | 10.752 | 8.721 | 1.233x | 1.231x | 24/24 | 1.179x |
| #2142 | 4070 Ti Super | 9.982 | 8.290 | 1.204x | 1.203x | 24/24 | 1.154x |
| #2142 | 4090 | 9.428 | 7.983 | 1.181x | 1.178x | 24/24 | 1.129x |
| #2142 | 5090 | 10.260 | 8.290 | 1.237x | 1.236x | 24/24 | 1.174x |

- **Other checks.** The unmodified RTX 5090 kernel itself differed
  from the RTX 4070 Ti Super capture on 55/368640 BF16 values across
  five repeated sets, maximum raw code difference four. Same-device
  A/B bytes agree. The unguarded screen passed the row_pairs test on
  eight boards. Its Qwen4 35B width-four 32-word captures and ABBA
  runs on RTX 4060 Ti and 5090 at one, four and eight streams were
  unchanged controls.
- **Other candidates and misses.** The first C implementation built
  upon #2142, which shares logits and issues Q early. Against that
  control C cleared 1.05x in 226/300 changed cases with median 1.128x.
  Variant J lost with 24 query heads at 64 words and P tracked C in
  narrow batches. The standalone version keeps the original query
  timing and logits. Gains exceeded the forecast on several single
  queries and fell short near saturation.
- **Decision.** Extend the split warp search from #2047 to adjacent
  words. All lanes shuffle before selecting either half. Preserve
  the launch and arithmetic outside 33–64 words, above half a wave
  and in whole rows. No workspace, route or summation class changes.
  Producer-only gains do not predict token rate.

### Use idle lanes in the ring's signal initialization grid

- **Regime.** Before the one-plane RingMma tile, the grid sets one
  uint4 signal per part and quantizes BF16 activations. On Qwen3.8 27B
  at eight streams a 4070 Ti graph has 283 quantizers of 120 CTAs
  taking 463 us and another 64 of 272 CTAs taking 163 us. The tile
  that quantizes its own activation and the two-plane schedule are
  separate paths.
- **Prediction.** Load a packet of eight BF16 values per lane before
  initializing the signals. Four lanes cover each 32-value block. At
  one uint4 signal per input value the signal grid needs at least twice
  that many threads. Expect 5 to 20% if the work fits in that half and
  the early loads overlap the stores. Keep the same grid, workspace
  layout, dependent launches, quantization rounding and sum split.
  The two word orders of the ring codecs require different exchanges.
- **Earlier screens.** A balanced maximum alone lost on Ampere and
  Ada. Moving loads earlier helped but did not recover the gap at one
  lane per block. Eight lanes doubled the live grid relative to four
  and lost up to 10% when most threads had both jobs. Two lanes helped
  less. Four lanes without the headroom condition could lose on large
  K. An unrolled fill and a different assignment of signals to warps
  did not fix that boundary. Check the half-grid rule on a new set of
  widths, odd signal counts and shifted rows against the actual scalar
  implementation. Compare every byte, including the unwritten columns
  and the guard after the last signal. Also check the consuming
  projection and graph launches for changes in overlap.

- **Dense follow-up.** The first screen improved the Qwen4 graph but
  missed Qwen3.8 27B. Its 5120 by 32 quantizer has 30720 signals,
  too few idle lanes. With adjacent pairs, natural word order, no
  sums and stride K, a lane's input address and both output words
  follow directly from the lane index. Test four warps per CTA so
  the four-lane read does not quadruple the CTA count. Initial
  4070 Ti and 4070 Ti Super screens gave 1.24x and 1.22x geometric
  means. Expect at least 1.05x in the graph on both shapes (K=5120
  and 17408) and compare with the original on unseen devices. Reject
  the expansion on repeatable regressions. Use no GPU or model IDs.

- **Resource bound after the cross-device test.** A fixed 128 threads
  lost up to 11% on the 4090 for the dense layout as the input grew.
  Two-lane loads and paired BF16 maxima did not recover all shapes.
  Varying the CTA size showed a different crossover on each board.
  Bound the input to a CTA per SM, choosing four, eight or twelve
  warps (at most one quarter of the SM's thread limit). For the
  general layout retain two warps per CTA and require at most two
  CTAs of input per SM. In both paths, the remaining CTAs only set
  signals. Leave bigger inputs on the scalar kernel. Test fresh
  widths and grids on either side of the bounds before acceptance.
  The original goal for the 17408 by 32 projection was missed on
  some shapes. Recheck the whole group including unchanged launches.

### Give the two NVFP4 first-term scales separate lanes in the tiled dense pack

- **Regime.** The paired-row activation pack for the wide dense tile on SM120a compares
  two possible first scales, each with a separate residual and a choice of two second
  scales. Every thread evaluates all four outcomes in order. Even a padding CTA does two
  warp reductions and a barrier before zeroing its tiled scales.
- **Prediction.** Split each live group between two adjacent lanes up to 4,096 columns.
  A shuffle of the two error totals suffices. One winning lane writes both interleaved rows.
  A padding CTA clears its scales directly. Compare with serial search over resident groups
  and with just clearing the padded rows. At K up to 4,096 expect a 15% gain on short prompts
  and a 5% gain beyond 512. Include the 128- and 256-token scale layouts. Test wider rows
  with just one lane per live group.
- **Acceptance.** Require at least 1.05x geometric mean against the faster of two production
  controls across two or more boards. Require byte identity on live codes, all tiled scales
  and inverse factors, with guard checks for untouched areas, strided and nonfinite rows
  and independent scalar reference on finite activations. Confirm on another seed. Report
  each loss. Time only the activation preparation.

- **Revised plan after screening.** Separate lanes for competing scales regressed at K=4,096.
  Clearing just the tail was flat. Use one thread per complete group of sixteen instead.
  Give the padded tiles one store per scale and skip their reduction. Use up to 512 threads
  per CTA for the 8,192-wide limit. Check both sides of 4,096 and 8,192 as well as ragged
  tiles, shared expert dimensions and a separate seed. Count every activated shape.
- **Occupancy limit.** The 512-thread CTA lost up to 25% at K=8,192. At 73 registers per
  thread it fits one block per 65,536-register SM. Keep the two-scan path past 384 threads,
  allowing two blocks on a SM. Test K=6,144 and K=6,208, plus the screened widths and a
  fresh seed on both scale orders. Keep the 512-thread data in the record.
- **Measured.** Final operator comparison across 3 boards in the selected regime,
  1.190x, 618/660 at 1.05x or better, 1 below 1.0x, minimum 0.952x. The weakest cell was RTX 5090 TP256 K=4096, rows=135.

### Send complete activation packets to the CPU mailbox

- **Regime.** A CPU-assisted, mapped-mailbox dispatch sorts misses by
  insertion on lane zero before deciding which assignments stay on
  PCIe and which fit the CPU mailbox. The GPU also emits scalar BF16
  activations to mapped host memory.
- **Prediction.** Compute each miss rank in parallel against the compact
  list, after the victim scratch is dead, and retain the serial capacity
  decisions in exactly the original order. Test paired 16-byte writes
  independently. Expect 10–40% lower planning cost for 32–256 misses,
  5–10% from packet writes on long activation transfers.
- **Acceptance.** Use real host-mapped pinned memory and a stable CPU
  reference for plan, entries, table pointers, assignments, weights,
  activation payload and sequence words. Require at least 5% on two
  GPU families with a separate seed. Count regressions and keep sparse
  and small calls where they perform best.
- **Confirmation.** Change the expert counts, assignment distribution,
  widths and seed. Give rank and transfer a separate baseline comparison
  as well as a joint measurement. Check odd widths, pressure over 64
  assignments, zero and full PCIe shares and admitting calls that claim
  free cache slots. Include empty CPU submissions as controls.
- **Selected.** Only the packet transfer from the joint screen.
- **Measured.** Final operator comparison across 4 boards in the selected regime,
  1.358x, 3363/3384 at 1.05x or better, 0 below 1.0x, minimum 1.029x. The weakest cell was RTX 4060 Ti box9k16e512p64d1c0a64m201 K=1536, rows=16.

### Give the two NVFP4 first-term scales separate lanes in the tiled dense pack

- **Regime.** The paired-row activation pack for the wide dense tile on SM120a compares
  two possible first scales, each with a separate residual and a choice of two second
  scales. Every thread evaluates all four outcomes in order. Even a padding CTA does two
  warp reductions and a barrier before zeroing its tiled scales.
- **Prediction.** Split each live group between two adjacent lanes up to 4,096 columns.
  A shuffle of the two error totals suffices. One winning lane writes both interleaved rows.
  A padding CTA clears its scales directly. Compare with serial search over resident groups
  and with just clearing the padded rows. At K up to 4,096 expect a 15% gain on short prompts
  and a 5% gain beyond 512. Include the 128- and 256-token scale layouts. Test wider rows
  with just one lane per live group.
- **Acceptance.** Require at least 1.05x geometric mean against the faster of two production
  controls across two or more boards. Require byte identity on live codes, all tiled scales
  and inverse factors, with guard checks for untouched areas, strided and nonfinite rows
  and independent scalar reference on finite activations. Confirm on another seed. Report
  each loss. Time only the activation preparation.

- **Revised plan after screening.** Separate lanes for competing scales regressed at K=4,096.
  Clearing just the tail was flat. Use one thread per complete group of sixteen instead.
  Give the padded tiles one store per scale and skip their reduction. Use up to 512 threads
  per CTA for the 8,192-wide limit. Check both sides of 4,096 and 8,192 as well as ragged
  tiles, shared expert dimensions and a separate seed. Count every activated shape.
- **Occupancy limit.** The 512-thread CTA lost up to 25% at K=8,192. At 73 registers per
  thread it fits one block per 65,536-register SM. Keep the two-scan path past 384 threads,
  allowing two blocks on a SM. Test K=6,144 and K=6,208, plus the screened widths and a
  fresh seed on both scale orders. Keep the 512-thread data in the record.
- **Measured.** Final operator comparison across 3 boards in the selected regime,
  1.190x, 618/660 at 1.05x or better, 1 below 1.0x, minimum 0.952x. The weakest cell was RTX 5090 TP256 K=4096, rows=135.

### A. Pre-summed activation groups for the min-term formats (#619 steps 5-6, #709)
- Regime: the register MMA on the min-term formats, T >= 17; Gemma heads and SwiGLU. The formats
  are those codec_traits marks `min` (Q4_K, Q5_K, Q4_1, Q5_1) or `half_min` (Q2_K).
- Law: the ones-MMA doubles an m1 tile's tensor work: 16.7 against 8.4 cycles per counted MMA on
  the RTX 5090 (#501).
- Variant: a plane of T x K/G FP32 sums (G the format's group: 32, and 16 for Q2_K), written once
  per call by an activation pass (as the W4A8 quantizer is). Every tile reads the plane in place of the ones-MMA, which keeps one summation
  order at every T and tile.
- Prediction (frozen in #709's body before any run):
  - prefill, narrow tiles at T 24-191: −5..−30 % by board;
  - heads and SwiGLU tiles at T 32-256: −10..−50 %;
  - the pre-pass costs +1.7-2.5 µs per call;
  - the speed profile and `exact` are unchanged.

  A different variant, all-ALU sums, measured −5..−12 % (heads) and −8..−18 % (SwiGLU) at
  T 17-256 in an earlier ABBA, and lost at T <= 16 (+4..23 %).
- Prototype: `ninferno_route_tune` ABBA on the 5090 and 3060, Gemma head and SwiGLU at T 17-64.
- Acceptance / refutation (frozen): #709's body, items 1-5.
- A/B (12.11, #709): ABBA of master against the branch, `ninferno_route_tune --prefill-only 1
  --rotate 1 --routes-out` at chunks 16, 34 and 48 (T 8-256), three passes (6 + 6 runs a cell),
  medians; the prefill profile's admitted cells only (RTX 5090: Q2_K store and add; RTX 3060:
  Q4_K add), shapes 4096x4096, 4096x12288 and 3840x15360. The timer ticks 1.024 µs, so the
  RTX 5090's cells were also timed per kernel with nsys and read with ncu. Against the frozen
  protocol: no Ada board ran, only the prefill profile was run (the speed profile reads no plane),
  and 3840x15360 (Gemma 4 12B's down projection) is not in the frozen shape list.
  - RTX 3060, Q4_K add: the fastest route −7..−20 % at T 17-256 against the predicted −10..−30 %;
    item 1 holds at T >= 17 in every cell. Its frozen "T = 8 within ±1 %" clause fails: T = 8
    moved −10..−15 %, because the prefill profile reads the plane below 17 tokens too. Item 2
    fails: the m2.n2 plane instance runs +3..+10 % over its twin in 11 of 24 cells.
  - RTX 5090, Q2_K store and add: the fastest route 0..−16 % at T 8-17 and 128-256, +8..−12 %
    at T 24-32 (mostly under half of the predicted −8 %), +4..+14 % at T 48 (over the 1.03 bound),
    0..+3 % at T 64. Items 1 and 2 fail: m1.n1 runs +3..+18 % over its twin at T 48-256 (+8 % at
    T 24 on the store), m1.n8 and m2.n1 +3..+9 %.
  - Finding, the term that was wrong: the law took the ones-MMA's tensor work as binding. On the
    RTX 5090 (ncu, Q2_K store 4096x4096, T 24-128) tensor-active is 14-41 % on master; the plane
    halves it, but long-scoreboard stalls per issue rise (m1.n1 1.0-1.7 to 2.3-2.4, m1.n8 2.1-2.4
    to 3.5-5.9): the plane's group loads lengthen the K loop's load chain, and the narrow tiles'
    kernel gets slower (nsys, Q2_K add 4096x12288: m1.n1 +6..+20 % at T 48-128). The pre-pass
    costs 0.8 µs at T 8 to 2.9 µs at T 128 (K 12288): it grows with T·K/G, below the predicted
    1.7-2.5 µs at small T and above it from T 96.
  - Items 4-5 (e2e TTFT, KLD) were not run: items 1-2 already refute the prediction.
- Decision (12.11): off by default, the code kept. `rmma_group_sums` answers false unless
  `set_group_sums_plane_enabled` turns it on: the plane's tests, and `ninferno_route_tune
  --group-sums-plane 1` for its next A/B (no environment variable decides it, principle 3). The
  prefill profile needs one answer per format, epilogue and device, so the plane cannot be
  narrowed by width; the RTX 3060's Q4_K add cell held per cell but failed item 2, and no fact
  separates it from the RTX 5090's refuted cells. The plane comes back with a law for the narrow
  tiles' load chain (step 6 prices it), and a new A/B.

### Give an MXFP8 activation one warp of contiguous 32-value blocks

- **Regime.** On gpt-oss-20B the 2,880 BF16 values of each row take 90 blocks and two pad
  blocks. At fewer than 192 slots per expert, a single thread often quantizes all 32 values.
  Above that, the 128-slot kernel reads 16 values per thread in two transactions at stride
  32 bytes, then stores two halves with gaps. Both compute 64-bit row division per thread.
- **Prediction.** Have an octet read neighbouring quartets and scatter one E4M3 word per
  lane in the order the selected MMA consumes. A row is tiled explicitly to avoid wide
  division, including the two zero blocks. Test four and eight lanes. Expect >=15% at
  128–1,408 tokens, >=10% beyond 1,536.
- **Acceptance.** Require at least 1.05x geometric mean against the best existing pack for
  each retained layout on two GPUs, including an independently forced warp pack where
  available. Check row padding, signed zeros, nonfinite cases, finite scalar E4M3 oracle
  and guards. Report losses. Only the activation pack is timed.


- **Recheck.** The wide order lost the screen. Keep it as it is. The narrow padded order
  won the three confirmation means, but lost 6–12% on a 5080 for 382 and 388 rows. Verify
  the two cells with their neighbours on distinct inputs. Leave flat and unpadded calls as
  they are. Add other padded strides to expose assumptions about the 2,880-wide case. Keep
  a release block on any repeated loss greater than 5% in the same regime.

- **Occupancy check.** The 5080 repeat at 382 and 388 rows recovered to 0.959x and 0.995x,
  but some neighbours remained around 0.95x and short padded widths left up to 28 of 32
  block slots idle at the last CTA. Compare 16- and 24-block CTAs, plus one pair of lanes per
  G32 block instead of four. Keep 32-block quads as the prior control. Recheck all widths
  against stock and forced warp. Require the aggregate margin, then repeat for confirmation.

- **Revised dispatch.** The 96-thread version was more robust on awkward strides.
  Small packs still suffered periodic losses near one wave, with up to 12% at 388 rows
  on the 5080. Streaming widths also regressed. Limit the new launch to padded rows that
  have more than 2,048 threads per SM and fit all three planes in L2. Recheck every
  earlier size in that regime plus points on both sides of the wave boundary. Verify
  the original launch for all other cases.
- **Measured.** Final operator comparison across 2 boards in the selected regime,
  1.159x, 106/145 at 1.05x or better, 18 below 1.0x, minimum 0.963x. The weakest cell was RTX 5080 MX K=704, rows=1793.

### Merge the CPU expert sums into packed BF16 outputs

- **Regime.** The post-combine waits for the mapped CPU mailbox,
  fences and loads four host FP32 sums per lane. It then uses four
  separate BF16 updates to the same aligned packet of the output.
- **Prediction.** Load the resident packet before issuing the volatile
  mapped read. Keep the sequence poll and fence, write one uint2 and
  compare multiple in-flight packets at the same aggregate cap. Expect
  5–15% when output traffic matters, less on PCIe-limited calls.
- **Acceptance.** Use real host-mapped memory and a CPU oracle. Verify
  no-worker calls, guards, misaligned input and output and nonfinite
  data. Require a second run with 5% or better across two families.
- **Confirmation.** One packet changed almost nothing. With four
  packets a smaller grid needs fewer PCIe polls for the same maximum
  8192 values in flight. Use two CTAs when their first packets would
  both be full and more work remains. Keep smaller or unaligned calls
  on stock. Check the original loop at this same grid size too.
- **Measured.** Final operator comparison across 5 boards in the selected regime,
  1.203x, 633/695 at 1.05x or better, 13 below 1.0x, minimum 0.950x. The weakest cell was RTX 5080 merge K=1024, rows=3.

### B. Blackwell MoE expert kernel at 4-8 rows (#619 step 11)
- Regime: the routed experts on GB20x at 4 and 8 rows. They run at 0.74 and 0.63 of the DRAM-bound
  speed, against Ada's 0.91 and 0.81 (DECISIONS 65). The 5070 Ti IQ3_XXS estimate is 7-13 % slow
  at 2-6 rows.
- Law: none yet. The gap map lists MoE under "No law yet". The loss may come from the expert grid
  or from the GB20x tensor rate rather than from the kernel.
- Prototype: `moe_bench` (`r8vs.sh`) and nsys on the 5090 and 5070 Ti at C = 4 and 8.
- Decision: law first, then decide.

### Keep the shared gate's split-K order while reducing the number of CTAs

- **Regime.** The one-row BF16 projection of a shared expert retains the selected register-MMA
  split order. The 8 by 8 schedule uses a cluster, although the eight partial rows total 256 bytes.
  Its two cluster barriers and remote reads can dominate one to four tiles of eight outputs.
  The plain 16-warp schedule computes every token tile in full, even with one to four tokens.
- **Prediction.** Simulate the 64 logical warps of a cluster with 8, 16 or 32 physical warps
  in one CTA. Keep each rank's eight-warp fold and then add ranks in order. Expect 20% lower
  latency on the cluster schedule. For the plain schedule partition the MMA columns among
  the logical warps of a narrow call, retaining just its diagonal blocks. Expect 10% at one
  and two tokens.
- **Acceptance.** Compare against the current specialized single-row kernels for the same
  schedule and a repeat, with a geomean margin of 1.05x on two or more boards. Require all
  live bytes to agree on variable strides, row offsets and odd turns. Check exact dyadic
  inputs against a separate FP64 host dot and preserve guards. Recheck a fresh seed and
  report each loss. No claims about selecting the schedule or model throughput.

- **Revised DSM approach.** A serial loop over whole virtual ranks reached only 0.92x even
  with 32 warps. The 16-way split did benefit from diagonal blocks. Use these blocks to
  fit the full eight ranks into a CTA for up to four tokens, without a loop over ranks.
  Require a 5% margin on at least two SM120a boards. Preserve exactly the two ordered sums.
  Compare a fixed two-turn loop to its one-turn specialization. Keep all losses.

- **Final two-schedule confirmation.** Use the same diagonal mapping for a single rank of
  sixteen splits and eight ranks of eight. Turing's two FP16 instructions per BF16 MMA
  make extra empty turns expensive at shorter K, so exit them uniformly. Retain the
  original single-row and cluster launches above four tokens. Include those fallbacks,
  PDL correctness on supporting hardware, dyadic FP64 checks, nonfinite cases and two
  schedule-specific comparisons. Require each selected schedule to clear the original bar.
- **Measured.** Final operator comparison across 5 boards in the selected regime,
  1.276x, 407/420 at 1.05x or better, 5 below 1.0x, minimum 0.955x. The weakest cell was RTX 5090 CTA K=1024, rows=4.

### C. Turing int8 tile: dense `w4a8_kernel` and MoE `moe_w4a8` (#619 steps 7-8)
- Regime: int8 prefill on sm_75: 30-34 SM clocks per K, against 12 on Ada. MMQ Q4_K reaches 22 % of
  peak there, against 37 % on Ada.
- Law (partial): Turing's int8 MMA is m8n8k16 only, half the shape of sm_80's m16n8k32, so the facts
  predict about 2x the MMA issues. The measured 2.5-2.8x leaves 30-40 % unexplained.
- Prototype: ncu of `w4a8_kernel` at K 4096 on the 2080 Ti (stalls, issue, ldmatrix count).
- Decision: open. The study (step 7) writes a counted-instruction prediction before the kernel
  (step 8).

### D. Gemma 4 int8 KV plane for sm_75/80/86 (#619 steps 9-10)
- Regime: Gemma 4 attention below sm_89 (`kGemma4Fp8Hardware = arch >= 89`). The KV stays BF16
  there, which means twice the bytes and half the context.
- Law: long-context decode is bytes-bound on Ampere (1.0-1.16 of DRAM time). On Turing it is
  SM-bound, so the gain there is capacity, not speed.
- Variant: an int8 plane through the FP8 plane's "codes widened in registers" mechanism
  (`fp8_row.cuh`).
- Prototype: `gemma4_attention_bench` on the 3060 at 24K, then `mdecl.sh`.
- Decision: open. It is a B1 byte class, so the choice must be a fact of the arch.

### Keep the MTP channel pairs within the cache budget

Four-block occupancy alone left 213 of 788 slower, concentrated in Ampere memory-bound cases. The optimization shares sigmoid work but saves no compulsory bytes. Keep scalar code when the input, block, gates and output footprints together exceed L2. Confirm one-token fallback and both sides of the measured cache boundary on new seeds. Expect 5 to 30% on cache-resident batches, identical bytes, positive per-family means and at least two generations above 5%.

Measured against 4f786813b on generated inputs. All / 5.421 / 4.661 / 1.163× / 729/956 / 136 / 0.917× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). The first pair path lost about 8% on short calls. With only an occupancy check, 213 of 788 cases lost time, especially on Ampere beyond L2. The confirmation adds the working-set guard and uses fresh seeds. Some Ampere means are still close to parity. This measures a warm cache and excludes the upstream FFN.

### Pair adjacent channels only in the two-row Inkling 2 norm

The screen showed no benefit on the existing short full-width path, nor on triplet replication. Keep those, pair the other even, aligned resident two-row calls. Add a twelve-item bucket for 2816..3072. Predict 6 to 16% by halving load and store instructions without changing the order of sums. Require byte parity, >=5% geometric speedup on at least two generations including non-power widths and short sequences. Report slow rows.

Measured against 81784a18b on generated inputs. All / 2.039 / 1.797 / 1.135× / 772/885 / 15 / 0.928× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). At H=2304 above eight tokens the active subset measured 1.192× across 80 cases, minimum 1.001×. The table includes boundary losses. This is a kernel result, with no estimate of hit frequency.

### Keep the MTP channel pairs within the cache budget

Four-block occupancy alone left 213 of 788 slower, concentrated in Ampere memory-bound cases. The optimization shares sigmoid work but saves no compulsory bytes. Keep scalar code when the input, block, gates and output footprints together exceed L2. Confirm one-token fallback and both sides of the measured cache boundary on new seeds. Expect 5 to 30% on cache-resident batches, identical bytes, positive per-family means and at least two generations above 5%.

Measured against 4f786813b on generated inputs. All / 5.421 / 4.661 / 1.163× / 729/956 / 136 / 0.917× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). The first pair path lost about 8% on short calls. With only an occupancy check, 213 of 788 cases lost time, especially on Ampere beyond L2. The confirmation adds the working-set guard and uses fresh seeds. Some Ampere means are still close to parity. This measures a warm cache and excludes the upstream FFN.

### Keep two logical workers per lane in Gemma 4 vision residual normalization

- **Prediction before timing on 0d77e5400.** Keep the eight original
  FP32 warp sums but compute paired virtual warps on 128 threads. Add
  the rounded branch to the residual with native BF16 pair addition.
  Expect at least 5% on short vision rows with one barrier per norm.
- **Scope after screening.** Larger working sets can lose bandwidth.
  At D1152, P1296, RTX 4090 lost 6.52% in the rotation test. Limit the
  change to five BF16 pairs per worker and two MiB per plane
  on native BF16 targets. In the next sweep, forcing D1278 P225 with
  a shifting transaction offset on RTX 4070 Ti lost 16.04%. Retain the
  original kernel unless the row pitch is a multiple of 128 bytes.
- **Confirmation.** On 7 GPUs with independent inputs at all thirteen
  admitted widths, 3.162 to 2.816 us per call, +11.27% paired.
  1117 of 1246 cells reached 5%, worst -9.42%. D1152 with a following
  norm gained +14.66%, final residual only +9.16%. Synthetic BF16
  planes and eight independent sets of gains. This measures a vision
  encoder operation only.

### Pair keys and values in Gemma 4 state moves

- **Regime.** Gemma 4 paged moves and ring moves, 4 to 8 concurrent active requests. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  gemma4/kv_move.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The current 256-thread CTA has a plane selector, often with half its
  warps idle, and rereads the same address metadata per plane. A 128-thread
  CTA fetches 32 bytes per lane across the planes and overlaps scale reads.
- **Prediction.** 0.73 to 0.94 of the existing move time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 240 target cases, median stage time moved from
  3.4680 to 3.1455 us. The geometric mean paired speedup was 1.088x.
  The second sweep ranged from 1.063x to 1.122x per GPU.
  158 cases cleared 1.05x, 3 lost and the weakest reached 0.988x.
  Both arms passed the independent reference and byte checks.

### Give Gemma 4 merge warps independent feature stripes in a two-CTA grid

- **Regime.** Gemma 4 attention combine with nine through sixteen allocated splits and no more than two CTAs per SM. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/softmax_attention/gemma4/kernel.cuh at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** Duplicating the denominator over four warps on deeper grids lost
  20% in a large device run. Give each warp 32 independent features
  only in a shallow grid where a CTA barrier limits progress.
  The two FMAs in a chain precede its ordered reduction, including
  the pair of partial denominators that each lane owns.
- **Prediction.** 0.73 to 0.94 of current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 1280 target cases, median stage time moved from
  1.2893 to 1.1850 us. The geometric mean paired speedup was 1.089x.
  The confirmation ranged from 1.076x to 1.102x per GPU.
  910 cases cleared 1.05x, 70 lost and the weakest reached 0.957x.
  Both arms passed the independent reference and byte checks.

### Pair keys and values in Gemma 4 state moves

- **Regime.** Gemma 4 paged moves and ring moves, 4 to 8 concurrent active requests. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  gemma4/kv_move.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The current 256-thread CTA has a plane selector, often with half its
  warps idle, and rereads the same address metadata per plane. A 128-thread
  CTA fetches 32 bytes per lane across the planes and overlaps scale reads.
- **Prediction.** 0.73 to 0.94 of the existing move time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 240 target cases, median stage time moved from
  3.4680 to 3.1455 us. The geometric mean paired speedup was 1.088x.
  The second sweep ranged from 1.063x to 1.122x per GPU.
  158 cases cleared 1.05x, 3 lost and the weakest reached 0.988x.
  Both arms passed the independent reference and byte checks.

### Specialize whole pair stripes in Gemma 4's rounded norms

The scale and vision paths launch the same pair loop for full and ragged
rows. In particular a five-stripe row still carries a sixth masked pass.
The independent rounded-inverse experiment saved less than five percent
on most scale calls. Investigate removing the tail checks entirely on
whole stripes while preserving the original CTA width and reduction tree.
A whole stripe contains 2 * Block BF16 values. Only the exact quotient
is specialized. Token lookup has a stricter public width guard and needs
one extra quantization rounding. Preserve it and the existing PDL signal.

Compare a full-stripe-only change to one-barrier reductions at the same
geometry. Include a control where the eight partials are read as two
shared four-float vectors and added in the original binary tree. Reserve
separate scratch for the two vision passes. Keep the existing path on
ragged rows. Expect 5–15% on small grids and modest returns once traffic
dominates. Unexpected compiler reassociation or a resource cliff on
larger grids would invalidate the result. Check all public embedding
widths, odd pair tails, both rounded outputs and guards. Measure only
whole stripes, including 1536 and 2560 with the observed token counts
and larger vision contexts. Inspect RDC code and actual engine profiles
before proposing production changes.

The initial screen showed that short, one- or two-stripe rows have little
predicate work to remove and some time regressions. Use the existing
kernel there. Confirm the three-or-more full-stripe rule with a separate
production build, a fresh seed and all untouched controls. The scope is
scale and first norm only. Token and vision controls remain unchanged.

#### Scale and first norm results

Guarded scale + first norm on 8 GPUs, 2.230 → 1.573 µs, 1.405× paired, 702/704 ≥1.05×, minimum
1.0086×. At the E2B and E4B text widths, 1.748 → 1.202 µs, 1.407× paired, 176/176 ≥1.05×,
minimum 1.1561×. Unchanged controls 1.381 → 1.384 µs, 1.000× median, minimum 0.9655×.

Screen before the guard on 8 GPUs, 1.959 → 1.405 µs, 1.328× paired, 934/968 ≥1.05×, minimum
0.9887×. One- and two-stripe cases reached 1.107× with a minimum of 0.9887×. Three or more
full stripes reached 1.409× with 701/704 at 1.05× and a minimum of 1.0133×. The earlier
six-way experiment on eight GPUs reached 1.356× with 344/344 scale cases over 1.05×. The wider
production screen exposed the misses. Some token and vision cases regressed, so both paths
retain the original dispatch.

Gemma 4 guarded graphs, 2.144 → 1.544 µs, 1.375× paired, 10/10 ≥1.05×, minimum 1.2115×.
493/496 candidate replays matched across four runs and 493/493 belonged to groups reaching
1.05×. 3 graph entries failed the full match. 4/4 request checks agreed on output SHA-256 and
every non-timing counter in all four runs. C1/4/8 wall-time ratios ranged from 0.9989× to
1.0005×.

Gemma 4 before the guard, 2.256 → 1.456 µs, 1.571× paired, 25/25 ≥1.05×, minimum 1.2040×.
2256/2268 candidate replays matched across four runs and 2256/2256 belonged to groups reaching
1.05×. 7 graph entries failed the full match. 10/10 request checks agreed on output SHA-256
and every non-timing counter in all four runs. C1/4/8 wall-time ratios ranged from 0.9986× to
1.0026×. Both model widths follow the same path in both builds. A graph contains a single
scale call. No whole-request improvement is inferred.

Each GPU passed 62 untimed cases including extreme finite BF16 inputs, zeros and subnormals.
Both outputs matched byte for byte before and after timing, including guards. Each paired
sample averages mirrored graph launches over 24 calls. Each cell reports the median of 18
paired ratios. Per-arm time medians are separate. Device profiles match all remaining kernel
names, grids, blocks and call counts and average two run medians per arm.

### A single split GDN token has no tap reuse across warps

Qwen GDN, one-column prefill parts, BF16. The register loop screened at 1.26 to 1.42x for one token but slowed 5 to 8. Drop the broader hypothesis. At one token each CTA publishes weights and history only for its own warp. Remove the barrier and seven shared writes per channel. Predict 15 to 45% on 6144 to 10240 channels. Preserve three history rows including aliasing, PDL and BF16 output exactly. Require +5% geometric on RTX 30, 40 and 50 combined with at least two generations above +5%. Check widths below 2048 on the old path.

Measured against 4f786813b on generated inputs. All / 1.460 / 1.073 / 1.361× / 144/144 / 0 / 1.216× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). Extending this loop through eight tokens lost time in screening, down to about 0.74×. Only T=1 changes. An earlier harness saw inconsistent state or output twice on a 4070 Ti. Its pageable uploads on the default stream could race a nonblocking test stream. After ordering and synchronizing the uploads, both original seeds passed the replay on 4070 Ti. Only synchronized runs are counted.

### Single-token sliding attention joins without a row-index divider

- **Regime.** The two-tile shortcut S gave 188/220 wins at 1.05x
  for single-token, single-sequence shapes on the first five
  devices. Wider grids included losses of up to 6%. The same
  launch serves sliding decode with one token for each of several
  sequences. Use that shape to remove a further division common
  to every thread. For a single token the token number is zero
  and blockIdx.z is the batch row. A single position determines
  the window. Leave verify and prefill untouched.
- **Law.** With position p the zero-based last live tile is
  min(p, window - 1) / Bc. Under window <= 2 * Bc * splits the
  stride is one for fewer than splits preceding tiles and two
  otherwise. Preserve the full partial addresses and every merge
  instruction. Keep all other plans in their original form.
- **Forecast.** T should gain 5–15% on small grids, potentially
  more by skipping the row-index division. Include single- and
  multi-sequence batches, several group sizes and all four head
  dimensions. Check bound-1, bound, bound+1, full attention and
  wider calls as controls. Compare all output bytes, including
  the original legacy kernels and recorded engine results.

- **Observed on 9 boards against 2206ee76a.** Replaying three
  Gemma 4 26B-A4B NVFP4 decode graphs at positions 104, 128 and
  667 gave 1.472 → 1.239 µs. 25/27 at or above 1.05×, median 1.188×.
  Four layers, four allocations each, four copies per timing
  graph, 24 paired rounds. A, T and engine bytes matched. Two
  12B verification graphs (16 tokens) stayed on the old path.
  They gave a median 1.000×. No end-to-end claim.
- **Synthetic.** The new branch gave 1662/1881 at or above 1.05×,
  median 1.114×, minimum 0.989×. Controls gave a median
  1.000×. The compiled SM89 controls had identical instruction
  bytes in all 240 cases. The new 96 functions did not spill.
  The broader four-tile and multi-token versions were rejected
  after regressions up to 22% and 6% respectively.

### Keep all eight one-term Gemma combine chains in registers

- **Regime.** Gemma 4, Muse and drafter decode combines with one to eight splits and 64 to 512 features. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  gemma4/kernel.cuh at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** One split per chain means its ordered FMA has a zero accumulator.
  A single warp can load the eight vectors and weights, then fold those
  terms without the two CTA barriers or shared chain and weight tables
  of the current two-warp form. Keep FMA and addition separate.
- **Prediction.** 0.62 to 0.88 of the current two-warp stage time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 3728 target cases, median stage time moved from
  2.0367 to 1.7860 us. The geometric mean paired speedup was 1.173x.
  The confirmation ranged from 1.135x to 1.216x per GPU.
  3575 cases cleared 1.05x, 15 lost and the weakest reached 0.960x.
  Both arms passed the independent reference and byte checks.

### Keep all three Gemma 4 vision projections in the same warp

- **Regime.** WFG05 already shares the rotation table among four heads.
  The D72 path still needs twelve warps to handle three projections per
  head, plus a reload when rotating over the 36-element half.
- **Prediction before timing on 0d77e5400.** Use four warps with three
  independent norm chains each. Keep Q and K in registers and recover
  opposite lanes with a four-lane offset at D72. Expect 15% above the
  current tile once enough heads cover trigonometric latency.
- **Evidence.** Below 16 head warps per SM, forcing this version cost
  8.21% in the rotating test. Keep stock there. Across nine GPUs the
  enabled calls took 10.008 to 7.296 us, +22.86% over the better of
  WFG05 and the generic warp per pair. 403/452 reached 5%, worst -2.77%.
  D72 H16 gained 26.03% and D64 H12 23.31%. Generated input planes with
  both real strides. This measures QKV preparation only.

### Share four interpolation controls across vectorized patch features

- **Regime.** Fused Qwen image patch bias and position interpolation. BF16 feature rows
  divisible by eight and aligned to 16 bytes, 256 or more patches.
- **Counted law.** Each pair of features reads four indices and coefficients. One lane can load
  two or four pairs from each corner and the residual in 8 or 16 bytes. This halves or quarters
  address and control work while preserving all four ordered products and the rounded BF16 bias.
  Compare 64 and 128 threads to contain register pressure.
- **Prediction.** Expect 8 to 25% on the fused operation across image widths 1024, 1152, 1280
  and 1536. Select a single packing and CTA width before confirmation and report smaller images
  and controls separately.
- **Check.** Compare every BF16 word to the shipping kernel and a separate host oracle. Check
  interpolation on a two-by-two merged grid and irregular and repeated corners. Include shifted
  input addresses, narrow vectors and tails. Require exact results and at least 5% paired
  speedup on multiple GPUs in the stated regime. Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 18.070 to 16.154 us, 1.116x paired and 1.106x
  against the faster stock repeat. 85/140 primary cells reached 1.05x, 25 were slower. The
  lowest primary ratio was 0.924x on RTX 2080 Ti at `1152_16_16_0_0`. Other confirmation
  groups include random 1.061x (46/140 slower, minimum 0.823x), small-image 0.963x (23/40
  slower, minimum 0.743x).

### GV01. Direct axial position lookup for Gemma 4 vision

- **Regime.** The tower adds row px and row S+py of its position table to
  each projected patch, then consumes the same (px,py) IDs at every layer.
  The existing host controls use corner-major storage where the interpolation
  Op consumes patch-major [4,P]. For a 2x2 image this gives patch 0 the four
  x rows and patch 3 no contribution at all. The correct baseline interleaves
  the two active controls per patch and zeros the other two.
- **Law.** A direct lookup reads two table rows instead of four and does
  no multiplies. Two table reads plus patch read/write are 8 B per feature,
  down from 12 B. For 1152x2304 this saves 10.1 MiB of logical reads. The
  same launch writes the exact I32 IDs. Retiring four indices and weights
  saves 32 B/patch of device scratch and three control uploads. Keep the
  existing stream synchronization protecting the borrowed host image.
- **Prediction and acceptance frozen 2026-12-27.** At H=1152 on 12x9,
  24x24, 48x48 and 72x48 grids, predict 0.50–0.85 times the corrected
  interpolation kernel. Require >=1.05x geomean on 4070 Ti and one other
  chip using paired ABBA events and CUDA graphs on warm inputs, excluding
  old host uploads. Compare every BF16 output with the corrected route and
  an independent FP64 ideal. Verify I32 IDs, tail, odd, rectangular and
  out-of-table cases. Count the old host-layout error separately.

### GV02. Unroll the spatial pool window

- **Regime.** The k=3 image pool of the same tower. Its inputs are raster
  ordered BF16 patches and a pooled row is standardized before normalization.
- **Law.** With fixed 3x3 offsets, each live lane can issue the nine patch
  loads before waiting for a dependent sum. At H=1152,P=2304 the same
  2,654,208 source values are read. Only loop control and address dependencies
  can fall. Preserve FP32 sum order and both BF16 rounding boundaries.
- **Prediction and acceptance.** GV01 method. Predict 0.65–0.90 times the
  original k=3 pool at H=1152, T=64,256,384 soft tokens. Check H=72 and
  1536 plus k=1,2 controls. Preserve original outputs and verify FP64.
- **First local screen.** GV01 passes all correctness checks, but at H=1152
  and 2304/3456 patches the pair route only achieves 0.856/0.828x on
  4070 Ti. The old 1152 route uses one CTA per patch, five times fewer.
  GV02 gives 1.47–2.43x for 64–384 soft tokens. For GV01 halve the number
  of lanes twice with aligned 16-byte access. At H=1152 this reduces the
  grid from five CTAs to two. Predict 1.15–1.60x on the long patch grids.
- **Second screen.** GV01 16-byte loads alone remain at 0.944/0.921x.
  One whole 32-lane warp per 256 features, up to 256 threads/CTA, removes
  the almost vacant second tile at H=1152 (160 instead of 256 issued lanes).
  Predict 1.05–1.25x and check all four widths on the same grids.
- **Third screen.** CTA sizing gives 0.929/0.904x. The ID store uses
  one active lane and a partial sector per patch. Write all positions in
  each raster row from its first CTA. At W=48 this gives two active warps
  per row instead of 48 for the ID write. Predict 1.10–1.40x at long T.
- **First transfer.** All eight CUDA 13.4 GPUs beat the
  corrected axial baseline on average. RTX 5070 Ti still loses 7–10% for
  long 1152 rows. Tiny H=72 uses just nine active lanes, down to 0.81x.
  GV02 misses Blackwell (0.90–0.93x). GV100 requires an explicit pair type
  in the lab driver's shape list with CUDA 12.8.
- **Second transfer plan.** For GV01 give the compiler disjoint inputs
  and use scalar lanes for H<256. Remove runtime loops on grid axes that
  fit the launch limits. Predict 1.05–1.25x for the two long H=1152
  shapes. For GV02 unroll four feature tiles inside the 3x3 variant,
  allowing independent patch reads across up to 1024 features in parallel.
  Expect 1.10–1.40x on Blackwell, 1.30–2.50x on Ampere/Ada.
- **Second transfer.** Four hidden-tile unrolling reverses the Blackwell
  pool loss, and GV01 increases above 1.11x at H=1152 on both Blackwell
  GPUs. The scalar H=72 control still loses up to 27%. Try the same fast
  2D addressing with one BF16 pair per thread below one full vector warp,
  covering 72 channels in 64 lanes instead of 96 scalar lanes. Predict
  1.03–1.20x on this control, unchanged throughput at H>=256.
- **Narrow controls.** Pair addressing helps short H=72 but the 4090
  and 5090 still lose 11–17% at >=2304 patches. Four adjacent narrow
  patches per CTA amortize block issue and the integer address setup.
  Predict 1.05–1.25x there, unchanged wide vector loads. H=72 is a
  synthetic control; the 31B tower actually has H=16*72=1152.
- **Volta transfer.** All other GPUs cleared the target. At 48x48x1152
  Volta repeatedly measures ~0.67x, while the nearby larger 72x48 run
  gives 1.09x. The original 1152 CTA streams one pair/lane across each
  patch, with a much smaller per-lane set of live BF16 conversions. On
  SM70 try the same 128-thread topology with a strided loop of pair loads
  per patch instead of an eight-element vector per lane. Predict 1.05–1.40x
  at 48x48 without any grid- or model-specific rule.

### GV01–02. Final results (2026-12-27)

- The previous host indexing changes 2,650,781 out of 2,654,208 BF16 values
  on the seeded 48x48x1152 tensor on each GPU. The fixed output is bitwise
  identical to the correctly interleaved original Op. Both candidate Ops pass
  independent full FP64 comparisons. This is a tensor-level negative control,
  without a claim about a particular image's output tokens or accuracy.
- Geometric means of paired microseconds on Quadro GV100, RTX 2080 Ti,
  3090, 4060 Ti, 4070 Ti, 4070 Ti SUPER, 4090, 5070 Ti and 5090:

| H=1152 target | Cases | Original us | Proposed us | Speedup | Per-GPU means |
|---|---:|---:|---:|---:|---:|
| GV01 axial IDs + table sum, 108/576/2304/3456 patches | 36 | 6.360 | 4.699 | 1.354x | 1.133–1.487x |
| GV02 3x3 pool, 64/256/384 soft tokens | 27 | 9.267 | 5.110 | 1.814x | 1.620–2.135x |

- Across H=72,1024,1152,1536, 286 of 288 active timing cases reach 1.05x.
  The two exceptions are the long H=1152 axial grids on 4060 Ti at
  1.042x and 1.047x respectively. All 18 k=1,2 controls retain the original
  arithmetic. The slowest control measures 0.996x. Volta 48x48x1152 recovers to 1.313x with the
  pair loop. The other GPUs keep the vector route.
- The lab package compares 7cb3dbc3d (identical original kernels in
  be4cf0f8b) and candidate launch sources, seeded tensors and no transfers
  in timed intervals. Each ABBA leg uses the median of nine warm CUDA
  graph replays with 96 calls below 400,000 input elements and 32 otherwise.
  Restore the input before each replay. Verify one logical call separately.
  Run its `make.py` from the candidate checkout and compile `gv.cu` with
  `nvcc -std=c++20 -O3 -arch=sm_${SM} -DNINFERNO_BUILD_ARCH=${SM} gv.cu -o gv`.
  Run `./gv 12`. The table uses one final suite (gv6) on all nine devices,
  compiled with CUDA 12.8 on SM70 and 13.4 elsewhere.
  The standalone production test_gemma4_vision also passes on 4070 Ti,
  including odd and unaligned inputs, overlap, invalid axes and grids
  exceeding 65,535 positions in either direction.

### Prune sampler runs at the first adequate width

- **Regime.** Partial sampling kernel over BF16 row tiles, requested top-k from 2 through 16.
- **Counted law.** For two oppositely sorted lists of length 16, each lost comparison already
  has sixteen keys ahead of it. Discard these early, reduce the half-warp survivors into sixteen
  warp winners and continue with the usual merge tree. This saves five compare-exchange layers
  per input and shrinks intermediate lists.
- **Prediction.** Expect 8 to 20% off the complete partial kernel for small supports, including
  adjusted rows. Measure the effect on larger supports too.
- **Check.** Check every retained key and final token, compare tile leaders to a host ordering,
  and include tied scores, bias, tails and controls at 1, 20, 32, 33 and 64. Require exact
  results and at least 5% paired speedup on multiple GPUs in the stated regime. Report slower
  cells and controls separately.
- **Measured.** Confirmation on 6 GPUs gave 13.107 to 11.879 us, 1.104x paired and 1.097x
  against the faster stock repeat. 676/768 primary cells reached 1.05x, 7 were slower. The
  lowest primary ratio was 0.972x on RTX 4070 Ti at `151936_297_1_0_8`. Other confirmation
  groups include singleton 0.995x (105/192 slower, minimum 0.938x), wide 0.995x (529/768
  slower, minimum 0.909x).

### Load Inkling 2 attention gate and value stripes beside split statistics

- **Regime.** D128 attention decode, aligned gated split joins, every split count from two through sixteen. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/inkling2/inkling2.cu at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** A butterfly for the maximum and earlier gate loads gained 4% on the large
  panels. Keep the two original FP32 accumulations, prefetch every value,
  combine a pair of BF16 sigmoid reads independently of the column sum
  and use the known D=128 stride. The 130-float records admit float2
  reads for both the statistics and the values.
- **Prediction.** 0.83 to 0.94 of the current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 2026 target cases, median stage time moved from
  2.0275 to 1.9107 us. The geometric mean paired speedup was 1.065x.
  The confirmation ranged from 1.052x to 1.077x per GPU.
  1416 cases cleared 1.05x, 2 lost and the weakest reached 0.999x.
  Both arms passed the independent reference and byte checks.

### Prune sampler runs at the first adequate width

- **Regime.** Partial sampling kernel over BF16 row tiles, requested top-k from 2 through 16.
- **Counted law.** For two oppositely sorted lists of length 16, each lost comparison already
  has sixteen keys ahead of it. Discard these early, reduce the half-warp survivors into sixteen
  warp winners and continue with the usual merge tree. This saves five compare-exchange layers
  per input and shrinks intermediate lists.
- **Prediction.** Expect 8 to 20% off the complete partial kernel for small supports, including
  adjusted rows. Measure the effect on larger supports too.
- **Check.** Check every retained key and final token, compare tile leaders to a host ordering,
  and include tied scores, bias, tails and controls at 1, 20, 32, 33 and 64. Require exact
  results and at least 5% paired speedup on multiple GPUs in the stated regime. Report slower
  cells and controls separately.
- **Measured.** Confirmation on 6 GPUs gave 13.107 to 11.879 us, 1.104x paired and 1.097x
  against the faster stock repeat. 676/768 primary cells reached 1.05x, 7 were slower. The
  lowest primary ratio was 0.972x on RTX 4070 Ti at `151936_297_1_0_8`. Other confirmation
  groups include singleton 0.995x (105/192 slower, minimum 0.938x), wide 0.995x (529/768
  slower, minimum 0.909x).

### E. Narrow-T (17-64) register-MMA load chain: a deeper ring or split loads (#619 step 12)
- Regime: the register MMA at T 17-64. On four cards the winner is latency-bound at 2-4 warps per
  SMSP, with DRAM at 28-50 % and tensor at 25-63 %.
- Law: the bytes one SM keeps in flight against its DRAM latency (Little's law, #690). The
  per-architecture rate and bytes-in-flight facts that `tools/bench/warp_inflight` measures count
  it. #735 (open, draft) is to wire them into the price.
- Risk: the winning schedules sit at 245-255 registers, so a deeper ring spills.
- Prototype: `rmma_kernel` m2.n4.w4x1 with ring depth 3, `route_tune --rotate` on the 4090 and
  3060 at T 24 and 32.
- Decision: prototype after A; adopt only with the law.

### F. Gated gate/up twin at T = 3-4 (vec kernel)
- Regime: gated launches at C = 4. The 3060 still loses 3-4 % there; the 5060 Ti is at parity.
- Law: the vec kernel's bounded twin excludes gated launches (`kVecHasBoundedTwin`): they spill
  under 72 registers. A twin needs the gate and up rows on separate warps. The gain is small, on one
  class (SMs x clock / bandwidth ~0.17).
- Prototype: `tools/bench/run_521_gateup.sh` (#606; run on seven cards, DECISIONS 91: the 3060 loses
  2.7-4.7 % on 15360x3840 at T 3-4, but #606's rule does not hold on the 3090, so nothing is built).
- Decision: run the kit first. Build only if the loss is above 3 % and #606's rule holds on the
  3090.

### Keep four BF16 causal partials in each stripe warp

- **Regime.** D256 BF16 grouped merge, at most four split slots, both aligned and live partitions, with and without a gate. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  dense/causal_cache/bf16/merge.cuh at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** At eight slots the full-column direct reader in master is already
  competitive. Some large Ampere grids also exceeded L2 capacity. Keep it and the
  five-to-seven slot dispatch untouched. Up to four slots a stripe can
  issue all float2 loads and the gate before computing the coefficients.
  The BF16 denominator uses the original base-two exponential and the same
  lane-zero reduction order.
- **Prediction.** 0.55 to 0.87 of the current time. Confirm at the actual planner target and around the capacity boundary. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 4296 target cases, median stage time moved from
  2.3089 to 1.6931 us. The geometric mean paired speedup was 1.443x.
  The confirmation ranged from 1.259x to 1.597x per GPU.
  4293 cases cleared 1.05x, 0 lost and the weakest reached 1.033x.
  Both arms passed the independent reference and byte checks.

### Distribute DSA score pages by the unexpanded grid size

- **Regime.** DSA BF16 score, H4/H8, at most one CTA per SM before expansion and more keys than top-k. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/dsa/dsa.cu at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** Both partitioned and full-query panels benefit from shorter key walks
  when the unexpanded work fits one CTA per SM. Use two-page groups
  and compute the bound from the actual row count, including groups
  in a multi-query panel. Preserve dense and already expanded cases.
- **Prediction.** 0.35 to 0.78 of the current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 960 target cases, median stage time moved from
  27.6133 to 11.6979 us. The geometric mean paired speedup was 2.087x.
  The confirmation ranged from 1.873x to 2.180x per GPU.
  960 cases cleared 1.05x, 0 lost and the weakest reached 1.145x.
  Both arms passed the independent reference and byte checks.

### Keep four BF16 causal partials in each stripe warp

- **Regime.** D256 BF16 grouped merge, at most four split slots, both aligned and live partitions, with and without a gate. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  dense/causal_cache/bf16/merge.cuh at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** At eight slots the full-column direct reader in master is already
  competitive. Some large Ampere grids also exceeded L2 capacity. Keep it and the
  five-to-seven slot dispatch untouched. Up to four slots a stripe can
  issue all float2 loads and the gate before computing the coefficients.
  The BF16 denominator uses the original base-two exponential and the same
  lane-zero reduction order.
- **Prediction.** 0.55 to 0.87 of the current time. Confirm at the actual planner target and around the capacity boundary. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 4296 target cases, median stage time moved from
  2.3089 to 1.6931 us. The geometric mean paired speedup was 1.443x.
  The confirmation ranged from 1.259x to 1.597x per GPU.
  4293 cases cleared 1.05x, 0 lost and the weakest reached 1.033x.
  Both arms passed the independent reference and byte checks.

### G. NVFP4 KV decode attention: register decode on warp-private key slabs (#849)
- Regime: causal attention over the NVFP4 G16 KV cache at decode, the grouped calls whose query
  rows fit one n8 tile (W = 1 on every geometry, W = 2 at four query heads per KV head), sm_80
  and later. The census (#618, `ninferno_kv_decode_attention_bench --codec nvfp4`, the slope
  between 7843 and 21961 keys) reads the KV at 2.2-2.8 B per SM clock: 64 % of the DRAM line on
  the RTX 5090, 57 % on the 5070 Ti, about 80 % on the 4070 Ti and 4090, 30-34 % on the 3090 and
  3060. INT8's kernel, with the same warps, keys and occupancy, reads at 90-92 %.
- Weight: the KV term of a Qwen3.5-9B decode step, 1152 B per token per full-attention layer:
  0.8 % of a 4.1 ms step at 22K keys, about 6 % at 128K, times the streams.
- Law of today's kernel (`nvfp4/grouped_mma.cuh`, one CTA of 8 warps per 32-key tile, 2 CTAs per
  SM, 9216 B a tile). Counted from `cuobjdump -sass` of the CUDA 13.2 build
  (`nvfp4_kv_grouped_mma_kernel<CausalGeometry<256,16,4>, T = 1>`), cycles from `isa_facts.json`:
  - four `__syncthreads` per tile;
  - K decode: two 16-value groups per thread. A group costs 166 instructions on sm_86 (the
    bit-form E2M1, the E4M3 scale in software, two 16-byte stores of FP16), 125 on sm_89 (the
    scale by cvt) and 50-78 on sm_120a (its hardware E2M1 cvt). That is 2650, 2000 and 800-1250
    warp instructions a tile, mostly on the 2-clock integer pipe: 1000-2650 and 400-800 clocks
    with the other CTA. V decode costs the same.
  - QK: 64 HMMA m16n8k16 on warp 0 alone (`ProducerWarps = RowTiles = 1`), 2048 clocks of one
    partition's tensor pipe (32 clocks each), while seven warps wait at the barrier after it;
  - PV: 8 HMMA a warp, 512 clocks;
  - the next tile's `cp.async` goes out only after the V decode, so 200-1150 clocks of DRAM
    latency (540 sm_86, 690 sm_89, 837 sm_120a, w8) show every tile;
  - sum: 5300-8900 clocks a tile on sm_86/89, 4200-5700 on sm_120a, so 2.1-3.5 and 3.2-4.4
    B/SM-clk. Measured: 2.2 on the 3090, 2.6 on the 4070 Ti, 2.8 on the 5090. ncu on the three
    generations has the barrier as the main stall (46 % of samples on the 4070 Ti), and DRAM bytes
    equal the KV bytes (3090).
  - The residual on sm_120a: when the QK warps of the two resident CTAs share a partition, their
    2048-clock sections serialize, which gives 2.5-3.0. The rate does not move with the
    generation, because the serial QK, the latency and the barriers are 60-75 % of the tile.
- Variant: `nvfp4/slab_mma.cuh`, one CTA of 8 warps per SM. Every warp owns a 16-key slab of
  every 128 keys, with a two-stage `cp.async` ring of its own (2 x 8 x 4608 B = 72 KiB), waited
  with `cp.async.wait_group` and `__syncwarp`: there is no CTA barrier in the loop. S^T = K Q^T,
  with the 16 keys as M and the query rows as one n8 tile, so Q's B fragments stay in registers.
  K and V go from `ldmatrix` of the raw code tile straight into FP16 MMA fragments: in sm_100+
  family-specific builds (`NINFERNO_ARCH_FAMILY_SPECIFIC`) one `cvt.rn.f16x2.e2m1x2` a pair;
  elsewhere the bit form at 2^-14 of the value, restored exactly in FP32. Then one HMUL2 by the group's E4M3 scale per pair. The V^T and P^T fragments
  are transposed by `movmatrix`. Each warp keeps its own online softmax, and the 8 states merge
  once per CTA. The plan's wave partition counts one CTA per SM (`slab_rule.h`). The aligned
  launches of the invariant profile, RowTiles >= 2, rows 9-16, and sm_70/75 keep today's kernel.
- Counts of the variant (SASS, CUDA 13.2; one slab per warp; the loop is identical in every
  instance):
  - static loop: 1238 instructions on sm_86, 1171 on sm_89, 921 on sm_120a. That includes 64 FMUL
    of the softmax rescale, which a warp skips when no row's maximum moved, and about 12
    divergence stubs that never execute. So about 1160, 1095 and 853 issue a slab.
  - per slab: 32 HMMA, 66 MOVM, 8 LDSM, 9 LDGSTS, 10 LDS, 6 SHFL;
  - integer pipe: about 540 (sm_86), 470 (sm_89) and 320 (sm_120a). LOP3, SHF, PRMT and IADD3
    are the decode. ptxas moves the left shifts to IMAD.SHL on the FMA pipe: 263 IMAD on
    sm_86/89, plus 160 / 128 HMUL2;
  - sm_120a: 162 F2FP (128 E2M1 pairs, 32 scales, 2 P);
  - registers: 255 on sm_86/89, 226-238 on sm_120a, no local memory, 72 KiB dynamic and 4.5 KiB
    static shared memory, 1 CTA per SM.
- Capacity of the variant per SM and 128 keys (36864 B; two slabs per partition):
  - issue: 2 x 1160 = 2320 clocks on sm_86 (15.9 B/SM-clk) and 2 x 1095 = 2190 on sm_89 (16.8).
    sm_120a: 1706 clocks (21.6); with F2FP at 8 clocks a warp instruction (no fact yet), 2592
    (14.2);
  - integer pipe: 2 x 540 x 2.02 = 2180 clocks (sm_86) and 1900 (sm_89), under the issue term;
  - tensor: 2 x 32 x 32 = 2048 clocks (18.0) on every arch;
  - MIO: about 100 a slab. movmatrix has no measured rate; at 4 clocks it would still be under
    the issue term;
  - latency: two 8-long HMMA chains (264 clocks) and 37-74 KiB in flight per SM, against
    Little's need of 4-11 KiB (line x DRAM latency, w8 to lanes-chasing).
  - The binding term is DRAM on all six boards. The margin min(capacity) / line is 2.2 on the
    3060, 2.4 on the 3090, 5.2 on the 4070 Ti, 5.4 on the 4090, 2.7-3.4 on the 5070 Ti and 3.2-4.1
    on the 5090. The fixed part per CTA (the Q prologue, the first load, the last slab of an
    uneven split, the merge) does not grow with the context, and the census slope drops it.
- Prediction (frozen 13.11.2026, before any run): the census share of the DRAM line, from
  `--codec nvfp4 --context 7843,21961`, eager and graph:

  | card | today | predicted | KV term at 21961 keys |
  |---|---|---|---|
  | RTX 5090 | 64 % | 88-93 % | 130 µs -> 90-95 µs (call 207 -> 165-172 µs; the fixed 77 µs unchanged) |
  | RTX 5070 Ti | 57 % | 85-92 % | x 0.62-0.67 |
  | RTX 4090 | ~80 % | 88-93 % | x 0.86-0.91 |
  | RTX 4070 Ti | 80 % | 88-93 % | x 0.86-0.91 |
  | RTX 3090 | 30-34 % | 80-90 % | x 0.36-0.42 |
  | RTX 3060 | 30-34 % | 78-88 % | x 0.37-0.44 |

  Ampere's lower edge comes from its issue margin of only 2.2-2.4x (the bit-form decode). INT8's
  90-92 % is the ceiling the census allows. W = 2 at four query heads per KV head (8 rows, MTP
  verify) reads the same bytes per key at the same capacity, so it gets the same shares (the bench
  runs W = 1 only; the e2e MTP decode measures it). The RTX 2080 Ti (sm_75) and Volta are
  unchanged.
- Prototype: `ninferno_kv_decode_attention_bench --codec nvfp4 --context 7843,21961` (`--execution
  eager` and `graph`), ABBA master against the branch. `--activations exact` is the control, since
  aligned launches keep today's kernel. ncu `--set full` of `nvfp4_kv_slab_mma_kernel` on one card
  per generation: long scoreboard should lead, as INT8's does, with `alu` and `fma` pipe use below
  the issue term.
- Cost: one kernel file, its codec header and its occupancy rule. The plan's split partition
  follows the schedule's CTAs per SM. There are no route tables (the attention plan has none), no
  family and no selector change.
- Numerics: Q in FP16, and K and V the codec's FP16 values times an exact power of two, with FP32
  accumulation: the products are the same. The summation order changes: the k permutation inside
  an MMA, a softmax per warp over 16-key slabs, the 8-way merge. `kAttentionNvfp4Criterion` is
  unchanged. The invariant (`exact`) profile keeps today's kernel bit for bit.
- Acceptance / refutation (frozen):
  - accepted: every card at or above 85 % of its predicted share's lower edge;
  - refuted: any card under 75 % of the DRAM line, or the RTX 5090 KV term at or above 100 µs at
    21961 keys;
  - no regression: RowTiles >= 2, prefill, `exact` and sm_70/75 run today's kernel, and the
    attention tests pass with the criterion unchanged;
  - byte rule: the criterion, plus a KLD run of Qwen3.5-9B with NVFP4 KV against master on one
    card, which must be noise.
- A/B (13.11, PR #868 at 0ad1c881): `kv_decode_attention_bench`, Qwen3.5-9B geometry, 8 layers,
  slope over 7843 and 21961 keys, ABBA master against the branch. The controls (INT8, K8V4) did
  not move.

  | card | master | branch | predicted | verdict |
  |---|---|---|---|---|
  | RTX 3060 | 31.4 %, 36.2 % | 94.7 %, 94.4 % (x 2.8) | 78-88 % | above the upper edge |
  | RTX 4090 | 75.1 %, 75.0 % | 80.8 %, 81.1 % (x 1.08) | 88-93 % | below the range |
  | RTX 5090 | 64.7 %, 64.5 % | 89.1 %, 88.6 % (x 1.38) | 88-93 % | inside |
  | RTX 3090 | 36.4 %, 36.6 % | 85.4 %, 84.8 % (x 2.33) | 80-90 % | inside |
  | RTX 4070 Ti | 78.3 %, 78.1 % | 96.4 %, 96.6 % (x 1.23) | 88-93 % | above the upper edge |
  | RTX 5070 Ti | 58.6 %, 57.6 % | 95.5 %, 94.5 % (x 1.64) | 85-92 % | above the upper edge |

  The 5090, 3090, 4070 Ti and 5070 Ti rows are the 13.11 afternoon ABBA (kvab2, branch merged with
  master). The fixed part per call rose on two boards (RTX 3090 15.7 -> 19.2 us, RTX 5070 Ti
  10.0 -> 11.8 us) and fell on the RTX 5090 (11.8 -> 11.1 us); the slope gain outweighs it from
  about 1K keys up. The RTX 5090's KV term at 21961 keys is 27.0 us a call (frozen bound 100 us).

  - The RTX 4090 passes the frozen acceptance (at least 74.8 %, 85 % of 88 %). It gains +6
    points against a predicted +13 or more: under half the predicted gain, so it is a finding.
  - ncu on the RTX 4090 (21961 keys, SM clock 2.75 GHz):
    - one wave of 128 CTAs, one per SM, 2 warps per scheduler;
    - issue slots busy 13.9 %, eligible warps 0.20 per scheduler;
    - DRAM 70.6 % of the call;
    - 11.7 cycles per issued instruction, 7.6 of them short-scoreboard waits;
    - SM active 82 % of elapsed, so the SMs sit idle 18 % of the call;
    - no local memory.

    The slope rate is 2.3 B/SM-clk on the RTX 4090 against 6.8 on the RTX 3060.
  - Missing term 1, the shared-memory dependency chain with 2 warps per scheduler. Counted, and
    refuted as the binding term:
    - Method: one warp's in-order issue of one slab, from the loop's SASS control codes (stall
      counts, scoreboard waits), with `isa_facts` latencies for the variable-latency ops: LDS and
      LDSM at `shared_latency` (24.1 clk sm_89, 23.1 sm_86), MOVM the same (no fact), SHFL 27,
      HMMA 32.9, F2FP 17. The cp.async wait is taken as satisfied.
    - Result: 2493 clk a slab on sm_89 (1101 issued), 2574 on sm_86 (1168) and 2298 on sm_120a
      (857). About 730 of those are scoreboard waits, mostly the decode's first IMAD after the
      ldmatrix and the row-max shuffles. With MOVM at 64 clk instead, sm_89 takes 2639.
    - A partition's round of 128 keys (two warps' slabs) therefore takes max(chain,
      2 x issue) = 2.5-2.6 k clk. That is 14-15 B/SM-clk.
    - RTX 4090 at 2.75 GHz: its DRAM line is 2.86 B/SM-clk, a round of 12.9 k clk, so two warps
      cover the chain five times over.
    - RTX 3060: its line is 7.2 B/SM-clk, a round of 5.1 k clk, a margin of only 2x. The chain
      would bind the RTX 3060 first, yet the RTX 3060 reads at 94.5 %.
    - The chain predicts DRAM-bound on the RTX 4090 (88-93 %), not 81 %. The 7.6 short-scoreboard
      cycles per instruction are mostly warps waiting for data, not the chain itself. ncu's
      source view is needed to split them between the cp.async wait (`DEPBAR`) and the
      LDSM/LDS/MOVM results.
  - Missing term 2, the one-wave tail:
    - The plan runs one CTA per SM in a single wave (32 splits over 4 KV heads on 128 SMs), and
      a CTA that finishes early leaves its SM idle until the slowest one ends.
    - What the RTX 4090 shows: ncu's 18 % idle SM time with DRAM at 70.6 / 0.82 = 86 % while
      SMs are active. The 81 % census share is 0.82 x 0.96-0.99.
    - Splits differ by one slab (42-43). Rounding to whole 128-key rounds is about constant per
      CTA, and the slope drops it. So the spread is not the work: it is the time to stream a
      CTA's bytes, which varies between SMs under a saturated DRAM. It grows with the call and
      stays in the slope.
    - The RTX 3060 runs 7 splits per KV head on 28 SMs and loses about 1 %. The law has no fact
      for the spread on a 128-SM part. It is recorded as a term to count, not as a fitted
      constant.
  - Next candidate, G2: two waves of smaller splits at the same kernel. Not built in #868.
    - Variant: `causal_wave_partition` budgets 2 x SMs CTAs for the slab instances: two waves at
      one CTA per SM, each split half today's keys. A CTA that finishes early takes a second-wave
      split, so an SM idles only for the spread of half a CTA's bytes.
    - Cost: the per-CTA fixed part (Q prologue, first load, merge) doubles in count. It stays in
      the census intercept, not the slope, and the merge reads twice the partials.
    - Prediction (frozen 13.11.2026):
      - the RTX 4090 census share goes from 81 % to 86-90 % (idle 18 % -> 8-10 %);
      - the RTX 3060 stays at 93-95 %;
      - the RTX 5090 and 5070 Ti, at 170 and 70 SMs, get the same share of the gain as their
        idle fraction in a first ncu of #868 shows;
      - the call's fixed part rises by under 2 us per 8 layers.
    - Acceptance: RTX 4090 at 85 % or more with ncu idle under 10 %.
    - Refutation: idle unchanged (the spread is not the cause), or the RTX 3060 under 92 %.
- Decision (13.11): every card is at or above 85 % of its predicted lower edge and none is under 75 %
  of the DRAM line, so the frozen acceptance holds on all six boards. The band itself is refuted on
  four of them: under it on the RTX 4090, over it on the RTX 3060, 4070 Ti and 5070 Ti (the band
  assumed a DRAM efficiency below the 94-96 % INT8 and K8V4 reach on those cards). The ncu source
  view of the RTX 4090's short-scoreboard waits stays open.
- Byte rule, KLD (13.11, RTX 5090, Qwen3.5-9B, NVFP4 KV, ninferno-ppl-1m-v1 quick, context 4096,
  stride 2048, 261,167 tokens):
  - The branch against master: mean KLD 0.0043, top-1 97.67 %, PPL ratio 0.9999. Master against a
    second master run gives 0 (the decode is deterministic), so these are the slab's other FP32
    order, not run noise.
  - Each against the exact BF16-KV reference: master 0.010934 (top-1 96.92 %, PPL 1.0038), the
    branch 0.010923 (96.92 %, 1.0037). The branch is -0.1 % of master's, inside ±15 %. Both are
    within KLD_TOLERANCE (0.15) of the recorded NVFP4 KV term, 0.00982 (choice_constants.h).
  - The NVFP4 KV error is unchanged, so the byte rule holds.
- Decision (13.11): kept where it is dispatched (NVFP4 KV, at most 8 query rows a tile
  (`kNvfp4KvSlabMaxRows`), sm_80+, not `exact`); every frozen acceptance item holds. Width-1
  grouped append chunks, and width-2 chunks at G = 4, fit in 8 rows and so also take the slab; the
  identity test covers them.

### M. MMQ column widths per arch and format (#619 step 13, DECISIONS 74)
- Regime: MMQ on short prompts. Ada and Turing are done (#597, #717). Q2_K and the IQ formats still
  keep the fewest tiles.
- Prototype: the forced-J grid on the 4090 and 2080 Ti.
- Decision: open. These are data rows.

### Decode paired IQ3 codebook entries under one sign byte

- **Regime.** Generic prefill embeddings on 2048 through 6144 features, 262144 or more outputs
  and an aligned destination. GGML IQ3_XXS and IQ3_S.
- **Counted law.** The scalar projection decoder expands one 4-value index per lane. Two
  adjacent indices share one 8-bit sign word and a subscale. Compute sign parity once for
  IQ3_XXS, unpack both ninth bits together on IQ3_S and apply signs through exact signed integer
  conversion. Keep both scale operations in FP32.
- **Prediction.** Expect 8 to 22% less time per full gather on the two IQ3 formats. Compare 64
  and 128 thread schedules across scattered and repeated id runs.
- **Check.** Exercise the original packed dispatcher and compare every BF16 output to an
  independent scalar host unpack. Use the canonical lookup tables, independently parse each sign
  bit and group scale and check id and guard integrity. Include random, repeated, short and
  offset controls. Require exact results and a conservative gain of 5% across the primary grid
  on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate. Report
  slower cells and controls separately.
- **Measured.** Confirmation on 4 GPUs gave 5.344 to 3.612 us, 1.479x paired and 1.461x
  against the faster stock repeat. 362/400 primary cells reached 1.05x, 23 were slower. The
  lowest primary ratio was 0.923x on RTX 5090 at `4096_0_64_1_16`. Other confirmation groups
  include offset 0.999x paired and 0.988x strict (31/40 slower, minimum 0.963x), short 1.000x
  paired and 0.989x strict (239/320 slower, minimum 0.894x).

### N. BF16 KV width-1 decode attention without register spills (#856)
- Regime: `bf16_kv_grouped_mma_kernel`, the GroupedDecode instance (width 1, 16 packed query rows,
  32-key tiles, 2 KV warps), D = 256, every listed head geometry; decode with a BF16 KV cache.
  The #618 census put it at 53 % of DRAM on the RTX 3090, 50 % on the RTX 3060 and 42 % on the
  RTX 2080 Ti (#853), against 92 % on the RTX 4090.
- Law: register spills, and where their traffic goes. `__launch_bounds__(128, 2)` caps a lane at
  255 registers, the ISA maximum. Across the key loop a lane kept Q's fragments (16 K steps x 4 =
  64 registers) and O's accumulators (32 column blocks x 4 = 128); the tile's scores, P, K/V
  fragments, softmax state and addresses take the rest. ptxas (CUDA 13.2, the decode call:
  unbatched, unmasked, append) spilled Q to local memory on sm_86/89 (392 B a lane: per key
  tile 408 B of LDL and 120 B of STL a lane, 33.8 KB a CTA against the tile's 32 KB of K/V), on
  sm_75 (120 B; 112 B LDL and 68 B STL a tile) and in 8 of the 32 variants on sm_80 (496 B);
  sm_90/100/120a did not spill. A spilled line reaches DRAM when the device traffic between its
  store and its reload, one key tile on every resident CTA, exceeds the L2: RTX 3090
  82 x 2 x 65.8 KB = 10.8 MB > 6 MB, RTX 3060 3.7 MB > 2.25 MB, but RTX 4070 Ti 7.9 MB < 48 MB and
  RTX 4090 16.8 MB < 72 MB. The ncu run through the #862 bench agrees: the RTX 3090 read 1.50x the
  KV bytes and wrote 19 MB a call, the RTX 4070 Ti read 1.00x. The RTX 2080 Ti holds one CTA an
  SM (2 x 33.2 KB > 64 KB), and its window (68 x 43.5 KB = 3.0 MB) fits its 5.5 MB L2: there the
  spill is latency on a serial load-then-compute tile, not DRAM bytes.
- Variant: two D warps per key slice (128 threads; each scores the slice's keys and accumulates
  half of D: O 64 registers), and Q in shared memory (rows 0-7 only, 4 KiB in the MMA's A form,
  read per key tile). The packed rows are one token's G::GroupSize <= 8 heads, so a lane's second
  MMA row (gid + 8) holds no query; it enters the MMAs as zeros and its sums are dropped. The K/V
  tiles, the plan and the split count are unchanged, and so are the CTAs an SM holds (2 on
  sm_86/89/120, 1 on sm_75; sm_80/90 register-bound at 2-3, above the plan's 2 CTAs an SM).
  The other candidates, each compiled: a lower register cap (`MinBlocks` 3, 168) forces spills
  under a 192-register live set; D warps alone still spilled 136 B on sm_80/86/89; Q in shared
  memory with the dropped rows alone still spilled 64 B on sm_86/89 and 40-96 B on sm_75, since
  the m16n8k16 accumulator is a 4-register tuple and dropping its rows frees no registers; O in
  shared memory adds a 32 KB read-modify-write a tile. After (ptxas, all 32 GroupedDecode
  variants): no stack, no LDL/STL on sm_75/80/86/89/90/100/120a; 154-158 registers on sm_75,
  122-223 on sm_80/86/89, 127-132 on sm_90, 168-184 on sm_100/120a. Every other kernel of the
  translation unit compiles to the same SASS. The kept rows' bits are those of master: the same
  operands, MMAs and order (an MMA row's sums read only that row of A).
- Prediction (frozen 2026-11-13), Qwen3.5-9B, 21,961 keys, one layer (89.95 MB of KV), the call's
  KV term; DRAM from `gpu_facts.json`:

  | card | DRAM GB/s | master | predicted | gain | source |
  |---|---|---|---|---|---|
  | RTX 3090 | 936 | 192 us | 107-120 us | 1.6-1.8x | 154.6 -> 90 MB at ncu's 805 GB/s |
  | RTX 3060 | 360 | 503 us | 272-293 us | 1.72-1.85x | INT8's 91.8 % share .. the 3090's byte ratio |
  | RTX 2080 Ti | 616 | 351 us | 280-335 us | 1.05-1.25x | DRAM bytes unchanged; tile compute 0.75-0.85x |
  | RTX 4070 Ti | 504 | 203 us | 197-206 us | 0.99-1.03x | DRAM bytes unchanged (spill in L2) |
  | RTX 4090 | 1008 | 97 us | 94-99 us | 0.98-1.03x | no spill reached DRAM |
  | RTX 5070 Ti | 896 | 118 us | 115-122 us | 0.97-1.03x | no spill before |
  | RTX 5090 | 1792 | not run | +-3 % | 0.97-1.03x | no spill before |

  The 2080 Ti's 1.49x of #853 (INT8's share) is not predicted by this change: with one CTA an SM
  a tile's load and compute are serial; it needs a second CTA an SM or a second K/V stage.
- Prototype: `ninferno_kv_decode_attention_bench --codec bf16` (#862) on each card, master
  against the branch; ncu of the 3090 call for its DRAM bytes.
- Cost: none beyond the instance: no plan, split or price change. Once measured, the ga10x BF16
  rows of `kKvSmRate` (#861) become a read factor of about 1.0.
- Acceptance / refutation (frozen): the bench's read rate (the slope), ABBA, master against the
  branch.
  - RTX 3090 and RTX 3060: at least 1.35x. Refuted below it, or when ncu reads more than 1.05x the
    KV bytes a call.
  - RTX 2080 Ti: at least 1.025x. Over 1.25x is a finding: the tile's compute term was wrong.
  - RTX 4070 Ti, 4090, 5070 Ti, 5090: within 0.97-1.03x.
  - Bytes: `ninferno_softmax_attention_bf16_test` passes, and
    `ninferno_bf16_decode_identity_test` finds the output, the split partials and the appended
    cache byte-identical to the former instance (one D warp, compiled in the test; its SASS is
    master's).
- A/B: not run.
- Decision: open.

### Pipeline raw log probabilities up to one alternative

- **Regime.** Per-request raw log probabilities with zero or one alternative, 131072 through
  262144 BF16 entries.
- **Counted law.** The maximum depends on past values only. Staging eight rounds and their
  prefix maxima ahead of the ordered sum permits independent exponentials. A rising and a
  falling lane share exp of the negative absolute difference. The sampled-only case can also
  leave the ranking path.
- **Prediction.** Expect 15 to 30% on Gaussian logits at widths zero and one. Compare with just
  replacing the split exponentials and report higher widths unchanged as controls.
- **Check.** Audit exact output bytes against stock for full, short and masked rows, and ids and
  log probabilities against a serial FP64 reference. Include ties and rising maxima. Require
  exact results and at least 5% paired speedup on multiple GPUs in the stated regime. Report
  slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 25.573 to 20.589 us, 1.243x paired and 1.238x
  against the faster stock repeat. 120/120 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.087x on RTX 3080 at `262144_262144_4_0_1`. Other confirmation
  groups include signed zeros 1.097x (28/80 slower, minimum 0.950x), rising 1.072x (32/80
  slower, minimum 0.925x), stride collisions 1.236x (0/80 slower, minimum 1.087x), sparse
  peaks 1.233x (0/80 slower, minimum 1.087x), other widths on Gaussian inputs 1.083x (28/120
  slower, minimum 0.996x). The evidence includes every width and mode.

### O. The natural merges' split loop and CTA count at one decode token (#865)
- Regime: the split merge after the KV-grouped decode attention, `causal_natural_merge_kernel`
  (INT8, FP8, NVFP4, K8V4) and `bf16_kv_merge_kernel` (BF16), at W = 1 on the Qwen3.5 geometry
  (16 query heads over 4 KV heads, D 256). The schedule's chunk is 256 columns there, so the grid
  is 16 x 1 x 1: 16 CTAs on every board, one merge per full-attention layer (8 a step on
  Qwen3.5-4B/9B). The #862 bench printed this grid on every card; the census (#853) puts the fixed
  part of an INT8 step at 32.6-46.5 µs on Ada and Blackwell and 66.9-74.2 µs on Ampere.
- Weight: every decode step at every context; the KV term it sits beside is ~115 µs a step at 8K
  on the RTX 5090.
- Law (counted, master 66c53fca): the merge reads splits x 16 heads x 1 KiB of FP32 partials. Its
  time is not bytes:
  - each thread owns one output column and runs the split loop alone. The SASS keeps four 4-byte
    loads a thread in flight and waits for them before the next four. sm_75/86/89 have an x4 body
    and an x1 tail: R(S) = floor(S/4) + (S mod 4) dependent round trips for S splits. sm_120a has
    an x8 body issued as two rounds of four, then x4, x2 and x1 tails: R(S) = 2 floor(S/8) +
    [S mod 8 >= 4] + [S mod 4 >= 2] + [S odd];
  - before the loop come four more dependent round trips: the positions, then the maxima, then
    (after two barriers) the sums, and after the loop the gate;
  - the statistics' barriers and shuffles take ~700 SM clocks;
  - plus one launch, t0: 0.84-0.96 µs a node on the RTX 3090 (`core/pdl.cuh`), 1.5 µs fitted on
    Ada (`core/cost_constants.h`).

  So the old call is t0 + (R(S) + 4) x L + 700 clk. S is the wave partition's 2 x SMs / 4 splits
  (`plan_rules.h`, the same for BF16's targets). L is the round trip to wherever the partials are:
  - **L2-hot** (the bench, and serving): the attention kernel has just written them, so L is the
    ISA table's lone-warp L2 latency (`isa_facts.json` l2_latency_ns_w1: sm_75 110, sm_86 115,
    sm_89 94, sm_120a 123 ns);
  - **DRAM-cold** (ncu): ncu's default `--cache-control all` flushes the caches before the
    profiled kernel. The partials then come from DRAM, and L is the lone-warp DRAM fetch time
    (`sm_rate_facts.json` dram_stream_latency_ns: sm_75 275, sm_86 303, sm_89 253, sm_120a
    374 ns; the RTX 4060 Ti's own probe 254 ns).

  Each of the 16 SMs in use holds 8 warps x 4 loads x 128 B = 4 KiB in flight. That is under what
  one SM can fill (`sm_rate_facts.json`: 31.7-32.0 B/clk on every architecture) times its latency,
  so the loop is latency-bound in both cases.
- Check against the one measurement made before this entry (#865's comment): ncu on the RTX 4060 Ti
  (34 SMs, S = 17, R = 5), INT8 at 21,961 keys, 4.86-5.06 µs a call at 21-22 % of DRAM.
  - The DRAM-cold law gives (5 + 4) x 254 ns + 700 clk = 2.6 µs. The L2-hot law (1.1 µs) does not
    apply to that cell.
  - The bytes match a cold read: 17 x 16 KiB of partials, plus the statistics and the gate, is
    290 KB in 5 µs, 20 % of 288 GB/s.
  - The remaining 2.3-2.5 µs is put down to ncu's own per-kernel floor: the gpu__time_duration of
    an empty 16 x 256 kernel under the same flags. Nobody has measured it yet.
  - It is a named residual, not a fitted constant. The ncu A/B measures it (below), and if it
    reads under 1.5 µs the cell is refuted.
- Variant (#865's PR):
  1. Every thread of the CTA loads the partials as 16-byte vectors, in stages of 16 KiB. Two
     stages are in flight in registers while the column owners sum the current one out of shared
     memory (`common/causal_merge_columns.cuh`). The first two stages go out before the
     statistics. One stage in flight (16 KiB) is more than 32 B/clk x the L2 latency (6-10 KiB)
     on every card, so the loop runs at the SM's fill rate: S x DChunk x 4 B / 32 B/clk.
  2. The maxima, the sums and the gate are loaded beside the positions: one round trip, not four.
  3. The column chunk comes from the law of the most loaded SM, `common/causal_merge_shape.h`
     (law 2: it replaced the bytes-only rule after the RTX 3060's A/B, below). The terms:
     - n = query heads x columns is the CTA count at 256 columns. At chunk D there are n x 256 / D
       CTAs, and the most loaded SM holds k = ceil(n x 256 / D / SMs) of them.
     - Issue. Every CTA runs the same fixed work whatever its chunk: the prologue, the two-stage
       fetch, the head's statistics (the m and l loads, the reductions, their barriers), one
       stage's store and the epilogue. The SASS of the W = 1 instances counts F = 497-500 warp
       instructions a warp on sm_75/86/89 (391 on sm_120a), 8 warps a CTA. Each further stage
       adds 67-74 a warp. Each split adds 4 a warp that owns columns (an x16 chain body of 60:
       weight, test, value, FFMA), and D / 32 warps own columns. An SM issues at most 4 warp
       instructions a clock, so its k CTAs take at least k x (8 F + 8 x 70 x (stages - 1) +
       (D / 32) x 4 S) / 4 clocks.
     - Bytes. Its k CTAs stream k x S x D x 4 B at 32 B/clk.

     The rule takes the chunk with the smaller max(issue, bytes) on the most loaded SM, with
     F = 500 (the sm_120a count of 391 moves no decision at W 1-11; the counts' source is in
     `causal_merge_shape.h`) and S the partition's capacity. Both terms are counted, nothing is
     fitted. What the law leaves out:
     - the L2 round trip both chunks share;
     - the stage chain. Two stages are in flight, so the law holds while the wide chunk has at
       most two stages (S <= 32). Past that, the wide chunk adds an uncounted round trip every
       two stages, which makes the rule favour 256 columns on small boards at large capacity;
     - the live splits. The law prices the partition's capacity, the most a call can run, not the
       splits a call's window actually runs.

     What follows from the terms:
     - every narrow CTA repeats the fixed work, so where k narrow CTAs share an SM the fixed work
       is issued k times. The bytes-only rule never counted this;
     - at W = 1 (n = 16, S = SMs / 2) narrowing pays only where each narrow CTA has an SM to
       itself, from 64 SMs up (RTX 5090, 4090, 3090, 5070 Ti, 2080 Ti). There it issues the same
       fixed work, a quarter of the chain and a quarter of the bytes;
     - below 64 SMs (RTX 4070 Ti, 4060 Ti, 3060), two or three narrow CTAs share an SM and their
       repeated fixed work outweighs the bytes saved: 2,120 against 1,380 clocks on the 4070 Ti,
       2,068 against 1,276 on the 4060 Ti, 3,084 against 1,112 on the 3060. These keep 256
       columns. A shared SM pays only where the wide chunk's bytes exceed the repeated work, for
       example 256 splits on 28 SMs.

     The NVFP4 and K8V4 merges store whole rows through the inverse rotation, so they keep 256
     columns: 16 CTAs, each at the fill-rate bound.

  New call: t0 + max(L + max(700 clk, L + bytes on the most loaded SM / 32 B/clk) + the last
  stage's FFMA chain (5 clk a split) + 40 clk of barriers a stage, the issue term above).
  DRAM-cold, the call is also bounded below by L + all its bytes / the board's DRAM bandwidth
  (`gpu_facts.json`). The old call's issue term, 8 x (200 + 6 S) / 4 clocks from its SASS, never
  binds.
- Numerics: no change.
  - A column's sum is the same FFMA chain in split order, with zero-weight splits skipped, as
    before. The statistics are the same code.
  - The chunk only changes which CTA owns a column.
  - The output is bit-identical at every codec, width, batch and partition, including the
    invariant route profile's aligned splits. `test_causal_merge_order` pins this against
    master's kernels at split counts 1-256.
- Prediction 1 (frozen 13.11, before any run, by the bytes-only rule; revised the same day after
  review and before any result, for the per-arch R(S), the DRAM-cold case and the narrowing
  bound). It is kept for the record; the A/B below refuted it on the RTX 3060.

  | Board | S | R(S) | L2-hot old µs | new, 64 cols | new, 256 cols | bench intercept drop a step (8 layers), BF16 / FP8 / INT8 µs | NVFP4 / K8V4 µs | DRAM-cold (ncu) old µs | new, 64 cols | new, 256 cols |
  |---|---|---|---|---|---|---|---|---|---|---|
  | RTX 3090 | 41 | 11 | 2.1 | 0.7 | 1.1 | 12 (9-18) | 8 (6-12) | 5.0 | 1.0 | 1.5 |
  | RTX 3060 | 14 | 5 | 1.4 | 0.6 | 0.6 | 7 (5-10) | 7 (5-10) | 3.1 | 1.0 | 1.0 |
  | RTX 2080 Ti | 34 | 10 | 2.0 | 0.7 | 1.0 | 10 (8-16) | 8 (6-12) | 4.3 | 1.2 | 1.3 |
  | RTX 4070 Ti | 30 | 9 | 1.5 | 0.4 | 0.6 | 8 (6-13) | 7 (5-11) | 3.6 | 1.3 | 1.3 |
  | RTX 4090 | 64 | 16 | 2.2 | 0.5 | 1.1 | 13 (10-20) | 9 (6-13) | 5.3 | 1.3 | 1.4 |
  | RTX 5070 Ti | 35 | 10 | 2.0 | 0.5 | 0.8 | 12 (9-18) | 10 (8-15) | 5.5 | 1.0 | 1.3 |
  | RTX 5090 | 85 | 22 | 3.5 | 0.6 | 1.5 | 23 (17-35) | 16 (12-24) | 10.0 | 1.2 | 2.0 |
  | RTX 4060 Ti | 17 | 5 | 1.1 | 0.4 | 0.4 | 6 (4-8) | 6 (4-8) | 2.6 | 1.3 | 1.3 |

- Prediction 2 (frozen 13.11 after the RTX 4090 and 3060 A/B, before any rerun, by law 2). The
  merge's call time without t0, at the boards' boost clocks (`gpu_facts.json`), at both bench
  depths (7843 and 21961 keys run the same S). D is the chunk law 2 takes for BF16, FP8 and INT8;
  NVFP4 and K8V4 always take 256:

  | Board | SMs | S | R(S) | D | L2-hot old µs | new at D | new, 256 cols | bench intercept drop a step (8 layers), BF16 / FP8 / INT8 µs | NVFP4 / K8V4 µs | DRAM-cold (ncu) old µs | new at D | new, 256 cols |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | RTX 3090 | 82 | 41 | 11 | 64 | 2.1 | 0.7 | 1.1 | 12 (9-18) | 8 (6-12) | 5.0 | 1.0 | 1.5 |
  | RTX 3060 | 28 | 14 | 5 | 256 | 1.4 | 0.6 | 0.6 | 6 (5-10) | 6 (5-10) | 3.1 | 1.0 | 1.0 |
  | RTX 2080 Ti | 68 | 34 | 10 | 64 | 2.0 | 0.7 | 1.0 | 10 (8-16) | 8 (6-12) | 4.3 | 1.2 | 1.3 |
  | RTX 4070 Ti | 60 | 30 | 9 | 256 | 1.5 | 0.6 | 0.6 | 7 (5-11) | 7 (5-11) | 3.6 | 1.3 | 1.3 |
  | RTX 4090 | 128 | 64 | 16 | 64 | 2.2 | 0.5 | 1.1 | 13 (10-20) | 9 (6-13) | 5.3 | 1.3 | 1.4 |
  | RTX 5070 Ti | 70 | 35 | 10 | 64 | 2.0 | 0.5 | 0.8 | 12 (9-18) | 10 (8-15) | 5.5 | 1.0 | 1.3 |
  | RTX 5090 | 170 | 85 | 22 | 64 | 3.5 | 0.6 | 1.5 | 23 (17-35) | 16 (12-24) | 10.0 | 1.2 | 2.0 |
  | RTX 4060 Ti | 34 | 17 | 5 | 256 | 1.1 | 0.5 | 0.5 | 5 (4-7) | 5 (4-7) | 2.6 | 1.3 | 1.3 |

  - The boards that narrow keep their prediction-1 cells: there each narrow CTA has its own SM,
    so the issue term does not bind.
  - The RTX 3060, 4070 Ti and 4060 Ti take 256 columns for every codec. Their BF16 / FP8 / INT8
    cells are now the 256-column cells.
  - Under law 2, 64 columns would cost those three boards +1.1 µs a call on the 3060 (1.74
    against 0.63), +0.2 on the 4070 Ti (0.81 against 0.61) and +0.3 on the 4060 Ti (0.82 against
    0.50).
  - The bench drop's range is 0.75-1.5x the point. The L2 latency under load lies between the
    lone-warp figure and 1.5x that, and it lengthens the old loop's 4 + R(S) round trips more
    than the new one's two.
  - Under ncu, every cell adds the same unmeasured per-kernel floor to old and new. So the ncu
    prediction is the drop in duration a call: the DRAM-cold old column minus the new one.
  - ncu's default `--clock-control base` also locks the base clock, while the cold columns use
    boost clocks. Only the clock-counted terms (700 clk of statistics, the fill rate, the FFMA
    chain, the issue term) stretch, by about boost / base: about +0.05 µs a call on the RTX 5090.
    That is inside the ncu range, so no column is restated.
  - The read rate (the slope) does not change.
  - With `--activations exact` the aligned partition runs ceil(keys / 512) splits (16 at 7843
    keys, 43 at 21961). There the old loop's cost grows with depth and part of the gain moves
    into the slope; that cell is not predicted.
- Prediction 2, measured so far (13.11, kv_decode_attention_bench ABBA, master against the
  change merged with master). The drop of the two-context intercept a call x 8 layers, in µs a
  step, positive a gain (A/B 1's sign); the frozen rule below reads each cell:

  | Board | BF16 | FP8 | INT8 | NVFP4 | K8V4 | |
  |---|---|---|---|---|---|---|
  | RTX 5090 | 27.4 | 26.6 | 24.6 | 14.2 | 15.8 | all in range (A/B 1's cells, which law 2 keeps) |
  | RTX 4090 | 22.7 | 24.2 | 19.7 | 11.4 | 10.6 | A/B 1: BF16 and FP8 over the upper edge (20), under 1.5x of it |
  | RTX 5070 Ti | 11.4 | 13.1 | 13.0 | 6.5 | 8.5 | NVFP4 under its band (8-15), above half its lower edge |
  | RTX 3090 | 25.0 | 16.4 | 15.6 | 5.8 | **1.3** | K8V4 a finding (under half its lower edge, 3); NVFP4 under its band (6-12), above 3; BF16 over its band (18), under 1.5x (27) |
  | RTX 4070 Ti | 5.5 | 7.4 | 4.2 | **2.2** | 3.9 | 256 columns, band 5-11: BF16 and FP8 in range; INT8 and K8V4 under it, above half its lower edge (2.5); NVFP4 a finding by the rule, but its master arm moved 4.6 % between its two rounds (642 and 613 µs a step at 21961 keys), more than the drop |
  | RTX 3060 | 13.6 | 5.6 | 5.8 | **2.1** | **2.2** | 256 columns, band 5-10, four passes an arm (two runs, each run alone 13.6-13.7 / 5.4-5.7 / 5.7-5.9 / 1.9-2.2 / 1.2-3.1): BF16 over the band, under 1.5x (15); FP8 and INT8 in range; NVFP4 and K8V4 findings (under half the lower edge, 2.5), ncu of their merge queued |
  | RTX 2080 Ti | - | - | **24.2** | - | 11.7 | second run: INT8 over 1.5x the upper edge (24) by 0.2, a finding; K8V4 in range; BF16, FP8 and NVFP4 unreadable (one arm moved 20-40 % between its rounds; the card logged 21.7 s of hardware thermal slowdown and 36 s of power capping) |

  - The read rates do not move.
  - The findings: K8V4 on the RTX 3090 (1.3 against a half lower edge of 3); NVFP4 and K8V4 on the
    RTX 3060 (2.1 and 2.2 against 2.5); NVFP4 on the RTX 4070 Ti (2.2, and -0.6 on the rerun); INT8 on
    the RTX 2080 Ti (24.2 against 1.5 x 16 = 24). ncu of those merges names the wrong term, as the
    rule says. Every BF16, FP8 and INT8 cell of the six readable boards except the 2080 Ti's INT8
    is at or over half its lower edge.
  - The rotated merges (NVFP4, K8V4) keep 256 columns and get the staged loop only. They gain less
    than the law gives them on the RTX 3090 and 5070 Ti (S 41 and 35), and as predicted on the
    5090 and 4090: the law prices the staged loop without the narrower chunk too high at that S.
    Recorded, not fitted; the next prediction for the rotated merges counts the staged loop's own
    fill against the old loop's round trips there.
  - What these rows do not test: on the RTX 3090 and 5070 Ti law 2 takes the 64 columns the
    bytes-only rule took too, so they retest prediction 1's cells. Of the boards where law 2
    changes the decision (256 columns on the 3060, 4070 Ti and 4060 Ti), the 3060 and 4070 Ti
    are measured: their BF16, FP8 and INT8 cells are in range or over it, their rotated cells
    (which always take 256 columns) at or under the lower edge.
  - The RTX 2080 Ti cannot be read for BF16, FP8 and NVFP4 until its cooling is checked: one arm
    moved 20-40 % between its rounds, and the card logged hardware thermal slowdown.
  - The 4070 Ti NVFP4 rerun (k867f, ABBA twice, master d761ced3 against the branch merged with
    it) confirms the finding. The card is bimodal at 21961 keys: a run lands at 608-613 or at
    636-645 µs a step, on both arms. The slope moves with it, the intercept much less: master
    132.2, 124.4, 124.4, 124.4 µs a step, the branch 125.5, 120.8, 124.5, 125.9. The medians
    give a drop of -0.6 µs (the means +2.1). Either way it is under half the lower edge (2.5),
    so NVFP4 gains nothing measurable there, as on the RTX 3060.
  - Acceptance is not met. Six of the seven stand boards are measured, and four hold findings:
    the RTX 3090, 3060 and 4070 Ti on the rotated merges, and the 2080 Ti on INT8. Still open:
    the ncu of the 3060's rotated merges (queued) and a readable 2080 Ti. The Decision below stands as written until they are in.
- Other widths: the same law holds at every W.
  - The staged loop runs at every width, and the bits are unchanged.
  - At the wave partition's S = SMs / 2 (INT8, and BF16's targets), law 2 narrows up to:

    | Board | Narrows up to |
    |---|---|
    | RTX 5090 | W <= 5 |
    | RTX 4090 | W <= 2 |
    | RTX 3090, 5070 Ti, 2080 Ti | W = 1 |
    | RTX 4070 Ti, 4060 Ti, 3060 | never at this S |

    A partition with other splits (FP8's speculative widths keep one CTA a SM) is decided by the
    same law with its own capacity. Wider grids keep their 256-column launches.
  - The geometries whose schedule was already 64 columns (INT8 and FP8 with two KV heads) kept
    their grid and got the staged loop. Since 24.12 the law picks their columns too: 64 of them
    cost up to eight sequences four times the CTAs, each with its fixed work. One INT8 call with
    its merge, 16 and 8 heads over 2, 1 to 16 columns, 128 to 8000 keys, the law's time against 64
    columns (900 cells, none slower by 3 % and a step of the timer):

    | Sequences | RTX 3060 | RTX 3090 | RTX 5070 Ti | RTX 5090 |
    |---|---|---|---|---|
    | 1 | -11 % | -4 % | -4 % | -2 % |
    | 2 | -19 % | -10 % | -9 % | -4 % |
    | 4 | -23 % | -19 % | -13 % | -7 % |
    | 8 | -26 % | -23 % | -18 % | -12 % |
  - No W > 1 cell is predicted here.
- Prototype:
  - `ninferno_kv_decode_attention_bench --codec <c> --context 7843,21961 --layers 8` on master
    and the branch. Read "fixed part (intercept) ... us a step", and the merge's grid in the
    launch list.
  - ncu: the merge's gpu__time_duration through the same bench with default flags, plus an empty
    16 x 256 kernel under the same flags (the floor).
- Cost: one more merge instance per (batch, mask, aligned) form of the 256-column schedules, and
  some residency:
  - the merge now uses 56-79 registers a thread, against master's 32-42 (42 on sm_120a);
  - so registers cap it at 4 CTAs a SM on sm_86/89/120a, where master ran 6 (thread-limited; 5 on
    sm_120a), and at 3 on sm_75, where master ran 4 (thread-limited);
  - the 17-18 KiB of static shared memory would allow 5 (3 on sm_75).

  It is not a new route: the summation, the selector goldens and the build manifest are unchanged.
- Acceptance / refutation (frozen, two-sided; prediction 2 is judged by the same bounds):
  - kept where the bench intercept a step drops by at least half the lower edge on at least five
    of the seven stand boards (RTX 3090, 3060, 2080 Ti, 4070 Ti, 4090, 5070 Ti, 5090), and the
    slope stays within ±2 %. The RTX 4060 Ti row is an ncu-only cell: it is there to check the
    law against the one measurement made before this entry, and it is not counted in the bench
    criterion. If the 4060 Ti bench runs, its cell is a finding under the next item like any
    other, but it counts toward neither the five nor the seven;
  - a board whose drop is under half the lower edge, or over 1.5x the upper edge, is a finding.
    ncu of the merge there names the term that was wrong (the per-SM fill rate for L2 hits, the
    latency of the statistics, or the round-trip count), and the law is fixed;
  - ncu cells: the duration drop a call must fall within 0.5-1.5x the DRAM-cold old minus new.
    Outside that range it is a finding, handled the same way. An empty-kernel floor under 1.5 µs
    on the RTX 4060 Ti refutes the DRAM-cold law's account of the 4.86-5.06 µs cell;
  - the byte rule: `exact`, bit-identical (`test_causal_merge_order`, and the softmax attention
    tests unchanged).
- A/B 1 (13.11, #867): ABBA, master against the branch at 4b22771d merged with master. Both runs
  use the chunk rule of prediction 1. `kv_decode_attention_bench`, Qwen3.5-9B, 8 layers, slope
  over contexts 7843 and 21961. Each cell is the drop of the fixed part a step: the mean of the
  A runs minus the mean of the B runs.

  | Board | BF16 | INT8 | FP8 | NVFP4 | K8V4 | slope |
  |---|---|---|---|---|---|---|
  | RTX 4090, predicted | 13 (10-20) | 13 (10-20) | 13 (10-20) | 9 (6-13) | 9 (6-13) | ±2 % |
  | RTX 4090, measured | 22.7 | 19.7 | 24.2 | 11.4 | 10.6 | -0.3 .. +0.4 % |
  | RTX 3060, predicted | 7 (5-10) | 7 (5-10) | 7 (5-10) | 7 (5-10) | 7 (5-10) | ±2 % |
  | RTX 3060, measured | ~10 (its A runs disagree, 169.8 / 130.5) | -4 | -8 | 2 | 1 | 0 .. +1 % |

  - RTX 4090: every cell is kept. INT8, NVFP4 and K8V4 fall inside their ranges. BF16 and FP8
    are above the upper edge but under 1.5x of it. The law under-counts the 4090's old call by
    about 1.6x; that is an open finding.
  - RTX 3060: refuted. INT8 and FP8 got slower (-4 and -8 µs a step), and NVFP4 and K8V4 dropped
    by 2 and 1 against 7 (5-10).
  - The old law's miss, on the narrowed codecs: the bytes-only rule narrowed the 3060's decode
    token to 64 CTAs on 28 SMs, three a SM. It priced that as a quarter less of the bytes per SM.
    It did not count the fixed work that every narrow CTA repeats (F x 8 warps, the statistics
    among it), which three CTAs issue three times on one SM. Law 2 counts it: +1.1 µs a call
    (3,084 against 1,112 issue clocks), about 9 µs a step. The measured gap between the narrowed
    codecs (INT8, FP8: -4, -8) and the 256-column ones (NVFP4, K8V4: 2, 1) is 6-10 µs a step.
    Law 2 keeps 256 columns on the 3060.
  - The narrowed codec that goes the other way: BF16 was narrowed by the same rule (through
    causal_merge_d_chunk in launch_bf16_kv_merge). It measured about +10 µs a step, a gain,
    where law 2 puts the narrowing's cost at about 9 µs a step. Taken at face value, the cell
    contradicts law 2.
    - Its two A runs disagree by 39 µs a step (169.8 and 130.5), four times the effect, so the
      cell cannot decide in either direction. The noise is the likely reason, but this run does
      not show it.
    - It is reported with the cells that agree, not left out. The rerun under prediction 2 runs
      BF16 at 256 columns on the 3060 and must repeat it with at least four passes before it
      counts either way.
  - Not explained, on the 256-column codecs: NVFP4 and K8V4 gain 1-2 µs a step against 6 (5-10)
    under either law. No counted term accounts for it. The next step is ncu of master's and the
    branch's 256-column merge on the 3060, L2-hot (`--cache-control none`): issue-active, stall
    reasons, and the L2 hit rate of the partials. Until then it stays a finding against the
    staged loop's gain at 14 splits, and prediction 2 keeps the law's cell (6) rather than refit.
- Decision: narrowed. The narrow chunk is now taken by law 2 only, and keeps 256 columns on the
  RTX 3060, 4070 Ti and 4060 Ti at a decode token. The staged loop stays everywhere, pending the
  rerun of A/B 1 on all boards under prediction 2 and the 3060's ncu.
- Status at merge (16.11), after the reruns of A/B 1 under prediction 2 and the 3060's ncu:
  - Fixed part of the step, branch against master, µs a step (BF16, INT8, FP8, NVFP4, K8V4):

    | board | BF16 | INT8 | FP8 | NVFP4 | K8V4 |
    |---|---|---|---|---|---|
    | RTX 5090 | 26.3 | 24.6 | 25.9 | 8.8 | 16.0 |
    | RTX 5070 Ti | 11.4 | 13.2 | 13.3 | 4.6 | 5.3 |
    | RTX 4070 Ti | 6.8 | 6.5 | 6.8 | 7.0 | 3.1 |
    | RTX 4060 Ti | 6.8 | 4.7 | 2.7 | 0.1 | 1.1 |

    No board got slower.
  - RTX 3090, NVFP4 settled (three ABBA runs): +0.4 µs a step, inside the predicted -2..+9.
    The earlier -5.0 / -5.2 were master's fast mode (145-146 µs), not the branch. The kernel
    profile's 0.9 µs a call faster merge does not reach the step's fixed part (7 µs predicted
    over 8 layers): recorded, not explained.
  - RTX 3060, ncu L2-hot at 21961 keys, merge master / branch: NVFP4 (4, 7 splits) 3.5 / 3.4 µs,
    K8V4 (4, 14 splits) 3.8 / 3.6 µs a call; attention 91.9 / 92.3 and 238.8 / 238.2 µs. The
    0.1-0.2 µs a call (1-2 µs a step) matches the ABBA cells and not prediction 2's 6 (5-10).
  - **Refuted, kept as an open finding:** at 256 columns the staged loop gains a fifth or less of
    what the law prices, on NVFP4 and K8V4, on GA10x and the RTX 4060 Ti. NVFP4 runs 7 splits on
    the 3060, not the 14 the cell assumed. The law's 256-column term is to be re-derived from the
    kernel's counts (#963), not refit to these cells.
  - RTX 2080 Ti: unreadable twice (one side's arms differ 2x to 5x; 21.7 s of thermal slowdown and
    36 s of power capping logged). Its cells decide nothing until the card's clocks and throttle
    reasons are checked under this bench.
  - Merged: the gains hold on six boards where they read and nothing measured slower; the
    256-column cells are a law finding, not a regression.

### P. R8 decode schedule of the wide-K Q6_K down projection (#850 candidate (a))
- Regime: the R8 decode kernel (`r8_kernel`, A8) at T = 1, store and add epilogues: Qwen3.5-9B's
  down projection, Q6_K 4096x12288. On the boards with native BF16 MMA (sm_80 and up) `rules_r8`'s
  K rule (K >= 8192) picks `w8r2`; on the RTX 2080 Ti its Turing Q6_K rule picks `w4r2`. No R8
  decode table has this problem. The #850 census (RTX 4090 ncu, master 3f20b638c): 48.7 us for
  41.3 MB (849 GB/s, 84 % of DRAM), 256 CTAs of 256 threads at 209 registers, 16 % occupancy; RTX
  5090 nsys: 29.3 us. Both sit 7-8 % above the line the Q4_K calls of the same step define.
- Weight: one call a layer, 32 a 9B step; 1-2.5 % of the C = 1 step (#850 plan, section 4).
- Law (#850 plan, sections 1.2-1.5): per call, t = t_node + t_ramp + L_first + B / BW_eff +
  min(R - 1, 3) b_round + t_partial + t_tail + t_imb. On the RTX 4090 it holds to 0.6 us on six
  of the step's eight calls with no fitted constant. At `w8r2` the registers (209 x 256 threads)
  leave one CTA a SM, so the 256 CTAs are two a SM on the 4090 (no dynamic balancing), 1.5 on the
  5090 (a second round on half the SMs) and 3.1 on the 3090 (a last round of 10 CTAs). The residual
  of this call, 3.6 us on the 4090 and 2.5 on the 5090 (8-9 % of the stream on both), is named
  t_imb: a hypothesis, not yet a fact. ncu `sm__cycles_active.max` against `.avg` on this call
  decides it (#850 PR-1). Bytes in flight do not bind (x8-50 margin, x2.3 on the 5090).
- Variant: no kernel. The compiled schedule `w8r1` on sm_80 and up: 120 registers, two CTAs a SM,
  512 CTAs of 80 KB. On Turing `w4r1`: 126 registers, four CTAs a SM, 1024 CTAs of 40 KB. Both keep
  the bytes in flight a SM, halve (quarter) the work quantum an SM can be left with, and put 16
  warps on a SM. Every R8 schedule sums a row in one order (lane l takes block groups l, l + 32,
  ...; generic_r8.cuh), so the change is bit-identical: `check_r8_schedules_agree` holds it at
  K = 12288 in `test_generic_linear`, and the sweep's `same=1` holds it on every row.
- Prediction (frozen 13.11, before any sweep; change per call, us, candidate minus the rules'
  schedule). The bands are the plan's, re-derived below; they are the acceptance basis:

  | card | today | candidate | band | this entry's re-derivation |
  |---|---|---|---|---|
  | RTX 4090 | 48.7 measured (`w8r2`) | `w8r1` | -2.0 .. -4.0 | -1.7 .. -3.5 |
  | RTX 5090 | 29.3 measured (`w8r2`) | `w8r1` | -0.8 .. -2.2 | -1.0 .. -2.3 |
  | RTX 3090 | 56.4 law (`w8r2`) | `w8r1` | -3 .. -7 | -3.0 .. -4.9 |
  | RTX 3060 | 128.7 law (`w8r2`) | `w8r1` | -1 .. -4 | -2.3 .. -3.5 |
  | RTX 2080 Ti | 78.2 law (`w4r2`) | `w4r1` | -1 .. -4 | -1.4 .. -2.8 |
  | RTX 4070 Ti | not priced by the plan (`w8r2`) | `w8r1` | -0.5 .. -2.0 | (this entry's) |
  | RTX 5070 Ti | not priced by the plan (`w8r2`) | `w8r1` | -0.5 .. -2.0 | (this entry's) |

  Where this entry differs from the plan:
  - A `w8r1` CTA has half a `w8r2` CTA's bytes at half the SM's share, so it lasts as long. What
    halves is the work an SM can be left with at the end, so t_imb halves; it need not vanish. The
    central estimate is therefore the band's lower edge: 4090 -1.7 (half of 3.6, less 0.08 us of
    ramp for the 512 CTAs), 5090 -1.0 (half of 2.5, less 0.2 us of ramp).
  - The plan's 3090 and 3060 laws count the last partial round in full, although its bytes are
    already in B / BW_eff. Only the round's time beyond its bytes' share is extra. 3090: 10 CTAs of
    161 KB at 10 x 54 GB/s take 3.0 us, of which 1.8 are in the stream, so +1.2. 3060: 4 CTAs, 3.0
    against 1.9, so +1.1. At `w8r1` the last round's CTAs pull more than the DRAM gives (3090: 20 x
    54 GB/s = 1.08 TB/s > 896 GB/s; 3060: 8 x 54 > 344), so its extra is 0, not the plan's 1.5
    and 1.4. With t_imb half to all: 3090 -3.0 .. -4.9, 3060 -2.3 .. -3.5. A 3090 beyond -5 would
    say t_imb is larger than the 4090's share carried over.
  - RTX 2080 Ti: the last round of `w4r2` (104 CTAs on 136 slots) already pulls more than the DRAM,
    so there is no partial term. Only t_imb moves: 2.8 to 1.4, so -1.4 .. -2.8.
  - RTX 4070 Ti (60 SMs, 504 GB/s, 482 effective: a 85.7 us stream) and RTX 5070 Ti (70 SMs,
    896 GB/s, 840 effective at the 5090's stream share: 49.2 us): `w8r2` gives 4.3 and 3.7 CTAs a
    SM. Their last rounds (16 and 46 CTAs) pull more than the DRAM, so there is no partial term.
    t_imb of a multi-round grid: between the 3060's 2 % of the stream (nine rounds) and the 4090's
    8 % (two), halved by `w8r1`. Hence -0.5 .. -2.0 on both. These two cards check the rule
    below more than they test a gain.
  - `w4r1` on sm_80 and up: a quarter of the grain, but twice `w8r1`'s activation prologue (3 blocks
    a thread against 1.5) and four times its activation reads from L2 (25 MB a call on the 4090).
    It is predicted within 1 us of `w8r1`; the summary prints it, and it is not the candidate.
  - Q4_K and Q5_K 4096x12288 (the same call in other mixes): the same direction where `w8r2` holds
    one CTA a SM. No snapshot has their `w8r2` registers (kernel_facts has no r8 rows yet), so no
    magnitude is frozen. An entry there lands on its sweep's margin and is reported as outside this
    prediction.
  - The rest of the step (the context sweep) is predicted unchanged: the rules' `w4r1` calls sit on
    the Q4_K line (plan section 0). A schedule 0.5 % faster there is a finding for another entry, not
    merged here.
  - Outside, noted: at K >= 8192 the K rule also gives SwiGLU calls `w8r2`, whose x,2 SwiGLU
    kernels spill (255 registers + 296-344 B; the plan's "never chosen for SwiGLU" holds for the
    9B, whose SwiGLU K is 4096, not for the goldens' 2560x17408 and 14336x8192 SwiGLU rows).
- Prototype: `tools/bench/run_850_r8_sweep.sh <build>/bench/ninferno_r8_schedule_bench` on each idle
  card: three sweeps (`--samples 15 --launches 60`) of the down projections and of the rest of the
  step. `tools/bench/r8_sweep_summary.py` prints every cell against this entry.
- Cost: no new route or summation class, and nothing beyond the table. The schedules exist and are
  in `test_generic_linear`'s every-schedule checks.
- Acceptance / refutation (frozen 13.11):
  1. Gain: on each card, the candidate's median minus the rules' on Q6_K 4096x12288 store is at or
     below half the band's lower edge. The edges in us: 4090 -1.0, 5090 -0.4, 3090 -1.5,
     3060 -0.5, 2080 Ti -0.5, 4070 Ti -0.25, 5070 Ti -0.25.
  2. Refutation: a card above its edge refutes the prediction there. A card beyond its band's upper
     edge is a finding. Either names the term from that card's ncu of the call (no t_imb: the law
     loses the term).
  3. Bytes: `exact`, `same=1` on every R8 row of every sweep.
  4. No regression outside: the merge writes an entry only where its schedule is faster in every
     sweep, so no merged problem gets slower. The 9B step does not get slower on any card: plain
     decode, C = 1, 22K, `--spec none`, six repeats, ABBA against master (#850 PR-2).
- Selection (decided before the sweeps): the change lands as R8 decode table entries, through
  `tools/bench/r8_decode_table.py --merge` of the down sweeps. They are per board, measured and
  bit-identical. The K rule itself moves to `w8r1` for Q4_K, Q5_K and Q6_K on boards with
  `mma_bf16_native` only if the sweeps show, on at least four sm_80+ boards and on none against,
  `w8r1` never slower than `w8r2` on any K >= 8192 K-quant row that is not a SwiGLU call (the
  4096x12288, 2560x9216, 5120x17408 and 28672x8192 rows of both sweeps), with no row slower by more
  than 0.5 % on any board. Why not the rule now: the committed tables show `w8r1` over `w8r2` at
  K >= 8192 on six boards, but those gains do not follow the grain law. The Ampere boards gain the
  most (Q6_K 5120x17408: -8 % RTX 3090, -10 % A10, -6 % A100). The coarsest grid, the RTX
  5090's 1.9 CTAs a SM, gains 2.8 %. And the 5090 table has no entry for Q4_K 5120x17408, so
  `w8r1` was not 0.5 % faster there. A residual the law does not explain is no rule.
- A/B (13.11, PR #874): `tools/bench/run_850_r8_sweep.sh` on each idle card, master's
  `ninferno_r8_schedule_bench`, three sweeps of the down and the context problems
  (`--samples 15 --launches 60`, every schedule interleaved in each sample), medians over the
  sweeps; `same=1` on every R8 row of every sweep (exact). The Q6_K 4096x12288 cell, candidate
  minus the rules' schedule, store (add), us:

  | card | rules | candidate | measured | band | verdict |
  |---|---|---|---|---|---|
  | RTX 3090 | `w8r2` 59.12 | `w8r1` 53.82 | -5.30 (-4.97) | -3 .. -7 | accepted (beyond this entry's -4.9) |
  | RTX 4070 Ti | `w8r2` 91.13 | `w8r1` 89.65 | -1.48 (-1.49) | -0.5 .. -2.0 | accepted |
  | RTX 3060 | `w8r2` 140.07 | `w8r1` 128.07 | -12.00 (-12.45) | -1 .. -4 | finding: three times the upper edge |
  | RTX 4090 | `w8r2` 47.04 | `w8r1` 46.79 | -0.25 (-0.27) | -2.0 .. -4.0 | refuted (edge -1.0) |
  | RTX 5070 Ti | `w8r2` 53.53 | `w8r1` 53.78 | +0.25 (+0.47) | -0.5 .. -2.0 | refuted, slower |
  | RTX 5090 | `w8r2` 29.12 | `w8r1` 30.15 | +1.03 (+1.08) | -0.8 .. -2.2 | refuted, slower |
  | RTX 2080 Ti | `w4r2` 80.00 | `w4r1` 83.35 | +3.35 (+3.53) | -1 .. -4 | refuted, slower |

  The rule's criterion is not met: `w8r1` is never slower than `w8r2` at K >= 8192 on the RTX 4090
  and 4070 Ti only; the RTX 3090, 3060, 2080 Ti, 5070 Ti and 5090 each have a row slower by more
  than 0.5 % (5090: Q4_K 4096x12288 +5.5 %; 3060: Q5_K 4096x12288 +7.0 %).

  Where the law missed. Each 4096x12288 call against the card's own Q4_K line in the same protocol
  (from the context sweep's Q4_K 4096x4096 and 8192x4096 at `w4r1`; us above the line, `w4r1` /
  `w4r2` / `w8r1` / `w8r2`):

  | card | Q4_K | Q5_K | Q6_K |
  |---|---|---|---|
  | RTX 4090 | +1.4 / +1.8 / +0.5 / +1.1 | +2.3 / +2.9 / +1.9 / +2.3 | +3.1 / +2.9 / +2.7 / +2.9 |
  | RTX 5090 | +3.2 / +3.1 / +2.9 / +1.8 | +2.7 / +3.3 / +2.4 / +1.5 | +4.6 / +3.8 / +4.1 / +3.1 |
  | RTX 3090 | +3.9 / +6.6 / +4.7 / +4.2 | +7.1 / +6.4 / +7.1 / +4.4 | +7.1 / +8.7 / +5.6 / +10.9 |
  | RTX 3060 | +5.1 / +6.3 / +5.0 / +4.6 | +7.3 / +9.3 / +11.5 / +4.0 | +6.3 / +16.8 / +5.6 / +17.6 |
  | RTX 2080 Ti | +7.1 / +4.1 / +2.8 / +1.7 | +6.3 / +3.4 / +3.9 / +2.0 | +7.0 / +3.7 / +5.9 / +4.6 |
  | RTX 4070 Ti | +1.2 / +1.9 / +0.5 / +2.9 | +1.5 / +2.7 / +1.7 / +2.7 | +2.7 / +3.2 / +2.4 / +3.8 |
  | RTX 5070 Ti | +2.5 / +3.6 / +1.7 / +2.4 | +3.2 / +3.8 / +2.6 / +2.6 | +3.8 / +4.6 / +4.5 / +4.3 |

  - The term the prediction rested on, t_imb (the grain of a one-CTA-a-SM grid), is not what the
    residual is. On the RTX 4090 the Q6_K call sits 2.7-3.1 us above the line under all four
    schedules, whose grains differ by four; a grain term would move with them. The residual is
    the Q6_K codec's at K = 12288 (a lane's ring holds three groups there; at K = 4096, one group,
    no ring, the Q6_K 8192x4096 call sits 0.7-0.9 us above the line). The census's 3.6 us was read
    from eager launches (48.7 us ncu, 50.1 bench); in the sweep's graph protocol `w8r2` is 47.04.
    What ncu checks: on Q6_K and Q4_K 4096x12288 at one schedule,
    `l1tex__t_requests_pipe_lsu_mem_global_op_ld`,
    `smsp__warp_issue_stalled_lg_throttle_per_warp_active`, `long_scoreboard` and
    `sm__cycles_active.max / .avg` (the last one the t_imb hypothesis directly). The plan's
    candidate (c1), the Q6_K group-level Raw (4 of 12 loads a group duplicated), is the variant
    this residual points at.
  - The RTX 3060's -12 us is not imbalance either: imbalance does not depend on the codec, and on
    the same card Q4_K gains nothing and Q5_K loses 7.5 us at `w8r1`. What moves is the codec
    against the rows a warp: Q6_K's two-row schedules (`w8r2`, `w4r2`; 209 registers, eight warps
    a SM) sit 11-12 us above its one-row ones, while Q5_K's two-row `w8r2` is its best by 6-7 us.
    The 3090 shows the same pattern smaller (Q6_K two-row +3..+5 us, Q5_K `w8r2` best). So on
    sm_86 the term is per-warp issue or latency of the codec's decode at the schedule's warps a
    SM, at the highest DRAM bytes per SM clock of the boards (7.2 and 6.7 B/clk against the 4090's
    3.1). ncu on the RTX 3060, Q6_K and Q5_K 4096x12288 at `w8r2` and `w8r1`: issue-active,
    the stall reasons (long scoreboard, MIO / LG throttle, math pipe), achieved warps, local
    memory traffic (a spill the register count does not show).
  - Blackwell and Turing: more CTAs a SM cost at K = 12288. On the RTX 5090, `w8r2` (one CTA a
    SM, eight warps) is the lowest residual on all three codecs, so occupancy is not the bottleneck
    there; its four schedules order by the activation prologue's work per SM (`w8r2` < `w4r2` ~
    `w8r1` < `w4r1`: +0, +0.75, +1.03, +1.57 us on Q6_K). The law priced that prologue as hidden
    (plan section 1.3, 0 .. 0.3 us); on sm_120 it sits after `griddepcontrol.wait`, ahead of slot 1.
    On the RTX 2080 Ti the two-row schedules are the lowest on every codec and `w4r1` is the
    highest (+6.3 .. +7.1), Turing's quarter-rate F2I in the same prologue. ncu on the 5090:
    the instructions and cycles before the first `BAR.SYNC` against the slot-0 bytes' arrival, and
    the DRAM idle time per round, at `w8r2` against `w8r1`; on the 2080 Ti, the XU pipe in the
    prologue at `w4r1`.
  - The RTX 4070 Ti, the one card with the predicted gain inside its band (-1.5), and the 3090
    (-5.3) fit the sign of the law; neither tells t_imb apart from the per-warp term above.
  Acceptance item 4's 9B step ABBA was not run; it waits (the entries change only the 32 down
  calls of a step). Its kit is `tools/bench/run_850_step_ab.sh`, run on every card with an entry
  (RTX 4090, 3090, 3060, 4070 Ti, 5070 Ti); a card whose step is slower than master beyond the
  noise loses its entries.
- Decision (13.11): narrowed to table entries, the K rule unchanged. `r8_decode_table.py --merge`
  of the down sweeps wrote, at 4096x12288 store (an add call takes it):
  - `ad102:128sm` (RTX 4090): Q4_K `w8r1` (31.90 -> 31.23), Q5_K `w8r1` (39.48 -> 39.13), Q6_K
    `w8r1` (47.04 -> 46.79);
  - `ga102:82sm` (RTX 3090): Q4_K `w4r1` (38.08 -> 37.73), Q6_K `w8r1` (59.12 -> 53.82);
  - `ga106:28sm` (RTX 3060, a new table): Q6_K `w8r1` (140.07 -> 128.07);
  - `ad104:60sm` (RTX 4070 Ti, a new table): Q4_K `w8r1` (63.15 -> 60.77), Q5_K `w4r1`
    (76.03 -> 74.85), Q6_K `w8r1` (91.13 -> 89.65);
  - `gb203:70sm` (RTX 5070 Ti, a new table): Q4_K `w8r1` (36.71 -> 36.03), Q6_K `w4r1`
    (53.53 -> 53.07; the candidate `w8r1` was slower there);
  - `gb202:170sm` (RTX 5090) and `tu102:68sm` (RTX 2080 Ti): none; the rules' `w8r2` / `w4r2`
    were the fastest.
  Every entry is faster than the rules' schedule in every sweep, and where the add call was swept
  (Q4_K and Q6_K) it is faster in the median with the entry's schedule too. The Q5_K entries rest
  on store alone: a 9B mix with a Q5_K down projection runs it through `ops::linear_add`, which
  takes the store entry, so the sweep kit now also times Q5_K 4096x12288 add, and a Q5_K entry
  stays only where its schedule also wins on the add call (the summary's add check). The law is
  not refitted: its t_imb term stays a hypothesis this A/B did not confirm, and the three terms above
  wait for their ncu facts before any kernel (c1 for the Q6_K ring, the prologue's price on
  sm_120 and sm_75).
- Carried to unmeasured boards (kR8CarryDistance 0.5, same feature set): the RTX 3060 non-LHR
  (0x2503, 0.0, the 3060 table), the 4070 SUPER (0.10, the 4070 Ti's), the 4080 Laptop
  (0x27A0 / 0x27E0, 0.27, the 4070 Ti's) and the 5090 Laptop (0x2C18 / 0x2C58, 0.44, the 5070
  Ti's). The last sits near a bound that is itself `Basis::Unknown`, its runtime memory clock
  decides whether it lands inside it, and the 5070 Ti entries it takes win by 0.9 % (Q6_K `w4r1`)
  and 1.9 % (Q4_K); the sweeps show the schedule order flipping between 70 and 170 SMs on sm_120.
  The schedules are bit-identical, so a wrong carry costs speed, never bits; a laptop sweep
  settles it. The RTX 5080 (0.57) takes nothing.

### Q. Volta BF16 KV width-1 decode on a key-major kernel (#877, #893)
- Regime: the BF16 KV width-1 decode (GroupedDecode, D = 256, every listed head geometry) on
  sm_70 builds: Quadro GV100. At #866 it read the cache at about 175 GB/s (20 % of the 871 GB/s
  DRAM line; 228 / 558 µs a call at 7843 / 21961 keys, Qwen3.5-9B geometry, 8 layers), against
  672 GB/s (77 %) for the INT8 key-major kernel on the same card and run (#877).
- Weight: GV100's whole BF16-KV decode attention term. At 21961 keys that is about 4.5 ms of an
  8-layer step at today's rate.
- Law: issue on the MMA emulation. sm_70 has no BF16 MMA and none of the m16n8k16 shapes the grouped
  kernel issues; each product is `mma_bf16_fma_call` / `mma_f16_fma_call` (`__noinline__`), 552
  SASS instructions and 32 shuffle-helper calls for 16 query rows, of which a decode fills G
  (4 here) (CUDA 12.8 SASS of `CausalGeometry<256,16,4>`; the kernel 13,536 instructions, 484
  CALLs). 175 GB/s at GV100's ~464 G warp instructions a second is ~86 k instructions per 32 KB of
  K/V; a 32-key tile per D warp takes 64-96 emulated products, 40-86 k at 600-900 each.
- Variant: S on CUDA cores with one key a lane: the key's BF16 row widened to FP32 by a shift, G
  FMAs a dimension against Q in shared memory (FP32), no cross-lane product. O^T += V^T P^T on
  Volta's native `mma.m8n8k4` (f16 operands, FP32 accumulation; V is stored FP16 and P rounded
  to FP16 as before), with `int8_kv_key_major_kt_kernel`'s PV fragments. Four warps own every
  fourth 32-key step of the split and merge their softmax states in the CTA. The grouped
  kernel's partition, partials and merge are kept. Counted: about 10 B a warp instruction, so
  ~4.6 TB/s of issue against the 871 GB/s line: DRAM-bound.
- Prediction (frozen 13.11 on #877, before any code): the BF16 slope read rate on GV100 at
  0.85-1.05x of INT8's measured 672 GB/s (570-705 GB/s, 65-81 % of DRAM), and the fixed part a
  call within ±10 µs of INT8's (about 30 µs today).
- Prototype: `CODECS="bf16 int8" kvab2.sh gv100 perf/877-bf16-kv-volta-key-major k877k`
  (`ninferno_kv_decode_attention_bench --codec bf16 --context 7843,21961 --layers 8`).
- Cost: not a linear route, so no selector goldens or route classes. It is built for sm_70 only
  and dispatched in `causal_cache/bf16/launch.cu`. ptxas 0.15 s an instance, 190-206 registers,
  no spills (the forceinline experiment on the emulation did not finish in 1 h 27 min, #877).
- Acceptance / refutation (frozen): kept at a slope rate of at least 0.75x INT8's; refuted below
  that. No other arch builds it. Bytes: not `exact` (other FP32 order).
  `ninferno_bf16_decode_identity_test` holds it to the shipped schedule:
  - the appended cache and the set of written partials byte for byte;
  - numerators within 2^-9 of their row's largest, the log2 maximum within 1e-5, the sum within
    2^-10, the output within one BF16 step;
  - its own bits with `--self`.

  The FP64 oracle of `ninferno_softmax_attention_test --kv-dtype bf16` also applies.
- A/B (13.11, Quadro GV100, `kv_decode_attention_bench` ABBA, master b2a836ef2 against the
  branch merged with it, Qwen3.5-9B geometry, 8 layers, INT8 the control):

  | arm | 7843 keys, µs a call | 21961 keys, µs a call | slope read rate | fixed part |
  |---|---|---|---|---|
  | BF16 master, round 1 | 280.2 | 632.6 | 164 GB/s | 84 µs |
  | BF16 master, round 2 | 228.5 | 557.8 | 176 GB/s | 46 µs |
  | BF16 key-major, both rounds | 70.7 | 166.3 | 605 GB/s | 17.6 µs |
  | INT8, all four | 54.6 | 99.0 | 672 GB/s | 30 µs |

  - Slope: 605 GB/s is 0.90x INT8's, inside the frozen 0.85-1.05x (69 % of DRAM). Held.
  - A call at 21961 keys takes 166 µs against 558-633: x3.35-3.8, about 3.1 ms less a step over 8
    layers.
  - Fixed part: 17.6 µs, under the frozen INT8 ± 10 µs (20-40). A finding on the favourable side.
    The term that was wrong: the prediction took INT8's fixed part as the floor, but INT8's carries
    its Q codec (the Hadamard and per-group quantization of every row) and its scale staging. The
    BF16 kernel has neither: it widens Q to FP32 once and starts its keys. Recorded, not fitted.
- Decision: kept on sm_70 (the slope acceptance, at least 0.75x INT8's, is met).

### R. Q6_K W4A8 halves weighed in the integer domain (#1116, #1126): removed
- Regime: generic W4A8 prefill, Q6_K, T 32-512, every dense W4A8 tile (classic `w4a8_kernel` and producer-warp
  `w4a8ws.128x64.p4`). Boards: RTX 3090, 3060, 4070 Ti, 4060 Ti, 4090, 5090. #1116 shows the producer-warp kernel
  issue-bound at K 4096, T 128 (I2FP and FMUL a third of the executed instructions; sm_86 / sm_89 spill, LDL 230 K at
  168 registers).
- Law: per output and 32-value block, each 16-weight half's int32 MMA sum is converted and multiplied by its float
  sub-scale (2 x (I2FP + FMUL + FFMA)); the binding term is issue.
- Variant: the halves' sums weighed by their int8 sub-scales in the integer domain (`c0*sl + d0*sh`, IMAD), then one
  conversion and one scale (`fmaf(float(.), a_scale*d, acc)`), exact below 2^24. The MoE kernel keeps the float
  halves (its own writer).
- Prediction (frozen 20.11 20:08, before any build): producer-warp time 0.93-0.97 on four boards; executed
  instructions x0.945; Q4_K within +-1.5 %. Addenda frozen before each later A/B (20:12, 20:35, 20:36, 23:20, 23:31,
  23:33); the analyzer log keeps them.
- Acceptance / refutation (frozen): a gain under 3 % closes it; a classic Q6_K tile above 1.04 of master in both of
  two runs, or above 1.06 in either, closes it with no change; KLD within 15 % of master's.
- Protocol (per board, one script):
  - Build master and the branch on the same stand: Release, the stand's CUDA, the board's one arch.
  - Time them one after the other (A then B, no ABBA): `ninferno_route_tune --a8-candidates 1 --points 32,64,128,512 --samples 30` on Q6_K and Q4_K (the control, code unchanged) a16 store, n 4096 / 12288 x K 4096. Each cell is the median of 30 samples, read as branch / master.
  - The both-kernels head ran the script twice (A B, A B).
  - ncu: one launch of `w4a8_ws_kernel` at n 4096, T 128 a side, for instructions by opcode, local loads and registers.
  - KLD: `ninferno-perplexity` on Qwen3.5-9B Q4_K_M, the quick corpus, context 4096, stride 2048, each side against master's exact reference (RTX 3090).
- A/B, producer-warp kernel first. The first form, 36cfa7e6a, put the integer halves in both kernels. The second, a43690392, put them in the producer-warp kernel only, so the classic tiles at that head run master's code. Q6_K branch / master:

  | board | head | `w4a8ws.128x64.p4` | classic Q6_K tiles | Q4_K control | ncu, producer-warp, K 4096 T 128 |
  |---|---|---|---|---|---|
  | RTX 3090 (sm_86) | 36cfa7e6a | 0.867-0.918 | 0.91-0.99; 64x64 1.047 (n 4096 T 512), 1.077 (n 12288 T 128), 1.088 (n 12288 T 32) | 0.985-1.020 | LDL 230 K -> 0, instructions x1.008, registers 168 -> 168, 75.0 -> 66.0 us |
  | RTX 4070 Ti (sm_89) | 36cfa7e6a | 0.889-0.902 | 64x64 0.962-0.987 (T 32 / 64) | 0.995-1.005 | LDL 230 K -> 0, x1.008, 168, 108.1 -> 96.0 us |
  | RTX 4090 (sm_89) | a43690392 | 0.838-0.907 | 0.914-1.005 (master's code: spread) | 0.985-1.014 | LDL 230 K -> 0, x1.008, 55.4 -> 50.1 us |
  | RTX 3060 (sm_86) | a43690392 | 0.878-0.912 | 0.982-1.011 (master's code) | 0.996-1.023 | LDL 230 K -> 0, 219.7 -> 194.2 us |
  | RTX 5090 (sm_120a) | a43690392 | 0.880-0.946 | 0.994-1.008 (master's code) | 0.994-1.008 | no LDL either way, registers 142 -> 129, instructions x0.972, 56.38 -> 51.58 us (0.38 waves) |

  - KLD (3090, a43690392): identical to master's to every digit. Mean 0.005478, p99 0.014208, top-1 98.1483 %.
  - Against the 20:08 prediction: the time range was REFUTED (0.84-0.95, not 0.93-0.97), and so was the instruction count (x1.008 on sm_86 / sm_89, x0.972 on sm_120a, not x0.945). Q4_K within +-1.5 % held except one 3060 cell at 1.023, whose code is master's.
  - The producer-warp-only form breaks the dense W4A8 same-bytes contract. test_generic_linear compares every admitted W4A8 route against the wide call byte for byte (the prefill profile's token invariance across chunk widths), and the classic and producer-warp tiles of Q6_K would then sum differently (codex P1 on #1126).
- A/B, both dense kernels (05f53a01b, the form that keeps the contract), two runs against master 7b1215e4e:

  | board | `w4a8ws.128x64.p4` | classic Q6_K tiles, T 32 / 64 (run 1 / run 2) | Q4_K control | gate |
  |---|---|---|---|---|
  | RTX 4060 Ti (sm_89) | 0.841-0.897 | 0.922-0.998 (mean of the two runs) | 0.996-1.010 | does not fire |
  | RTX 3090 (sm_86) | 0.880-0.917 | 64x64 n 12288 T 32: 1.067 / 1.121; the rest 0.919-1.000 | 0.965-1.041 | fires |
  | RTX 5090 (sm_120a) | 0.882-0.946 | n 4096 T 64: 32x128 1.050 / 1.050, 64x64 1.048 / 1.041; 128x128 0.914-0.923, 128x64 0.958-0.962, 64x128 0.964-0.970 | 0.994-1.043 | fires |

  - The gate (frozen 20.11 23:20) is a stop rule. Once it fired on two architectures, the remaining three boards were not run on this head.
- Decision: removed. The both-kernels variant fails its gate on sm_86 and sm_120a, and the producer-warp-only one
  breaks the byte contract. An sm_89-only variant would choose the architecture from these results (no counted fact
  separates sm_86 from sm_89: both spilled at 168 registers), so it is not proposed. What would reopen it: a counted
  term for why the classic 64x64 / 32x128 tiles lose with the integer halves on sm_86 / sm_120a (registers, the
  producer's decode chain) that a variant can remove on every arch.
- The law as measured covers the producer-warp kernel only, and differently by arch:
  - sm_86 / sm_89: the gain is the spill going, not issue.
  - sm_120a, with no spill: 3 % fewer instructions and 8 % less time at 0.38 waves, a dependent-chain reading not counted here.
  - No measured term explains the classic tiles' losses on sm_86 / sm_120a. The entry claims no law for them, which is why the proposal is removed and not narrowed into a variant.

### S. The vector family's few-row int8 MMA tile, `ggml_vec.mma` (#1162): built before its entry
- **Process breach, stated first.** The kernel (PR #1188) was built and timed before this entry
  existed (codex review of #1188, AGENTS.md). No time prediction was frozen before its grids, so
  the grids below are measurements, not an A/B against a prediction. This entry freezes what comes
  next: the selector's admission.
- **Regime.** Decode linears, Q4_K / Q5_K / Q6_K, T 5-8, plain and gated. Boards: RTX 5070 Ti,
  3090, 3060, 4060 Ti, 4090. There the dp4a vector kernel is SM-bound, not DRAM-bound
  (analyzer_cov AUDIT 11 and 17).
  - Its trip issues the decode once per row and a dp4a per token and 32 values, so the SM side
    grows with T.
  - At T 5-8 it runs 1.65-3.6x its bytes time on the 3090 and 5070 Ti, with no_instruction and
    issue stalls.
- **Law.** The tile moves the T-dependent work to the tensor pipe.
  - A warp decodes one 256-value super-block of 16 rows once, then issues eight m16n8k32 int8 MMAs
    (sixteen k16 for Q6_K) for up to 8 tokens.
  - So its issue per weight byte does not grow with T. The time is the larger of the bytes term
    (the DRAM window, #771) and the decode issue: the `vecmma` kernel-facts section, k_iter 256.
  - It loses where few CTAs fill the SMs (16 rows a CTA) and at T 1, where the vector kernel
    issues no more per byte.
- **Measured** (fm grids, branch feat/1162-few-mma, 31 shapes, T 1-8, route_tune median of
  samples; analyzer_cov `few_score.py`):
  - it is the fastest route at T 5-8 in 80 of 124 cells on the 5070 Ti (median 0.975 of the next
    best, best 0.864);
  - 21 cells on the 3090, 34 on the 4060 Ti and 8 on the 4090 (counts at T 5-8 against the other
    routes of the same cell);
  - never at T 1.
  - Not run: an ABBA against master. The route is new, so no master time exists for it; the
    grids rank it against the routes master already has.
- **Prediction, frozen 24.11 07:45 before any admission A/B.** Admitting `ggml_vec.mma` at T 5-8
  where the analyzer prices it cheapest moves e2e decode by:
  - +0.5 to +2.0 % on the RTX 5070 Ti, Qwen3.5-9B Q4_K_M at C 5-8 (the linears' share of a step
    times the cells' median gain of 2.5-3.5 %);
  - between -0.3 % and +1.0 % on the 3090, 3060 and 4060 Ti;
  - 0 % on the 4090 and at C 1-4 (the tile is not taken there).
- **Acceptance / refutation, frozen with it.**
  - Admit on a board only if its e2e A/B (ABBA, two runs) gains at least +0.3 % at C 5-8 with
    C 1-4 within +-0.3 %.
  - A board below 0 in both runs refutes the price there.
  - The summation order is the tile's own (`summation_order`: Own), so the byte rule is the KLD
    bound: mean KLD within 15 % of master's on the quick corpus.
- **Decision.** Kept as a route that route_tune, coverage and the analyzer time and price. Not
  admitted by the selector until the A/B above (analyzer round 17, product change 2).

### T. NVFP4 on Volta's HMMA kernel, the `HNV4` decoder (#1165, #1210): built before its entry
- **Process breach, stated first.** The decoder was built before this entry existed (codex
  review of #1210, AGENTS.md). Its prediction was written before the grids ran, but after the
  code, so it is recorded here as the run's, not as a frozen proposal.
- **Regime.** Decode and verify linears in NVFP4, T 1-16, sm_70 (Quadro GV100). Before this
  change the dispatch took the register-MMA tile there. On sm_70 that tile multiplies on the
  emulated BF16 MMA (`NINFERNO_FMA_MMA`: FP32 FMAs and shuffles, 551 SASS instructions a call), so
  the call ran at 6-15x its bus time.
- **Law.** Volta's HMMA kernel (`generic_volta_hmma.cu`) streams a weight once at the DRAM rate.
  - Each code becomes an exact f16 operand of `mma.m8n8k4` once (twice the E2M1 value, HX4's
    table), and the tensor cores multiply eight or sixteen token columns with it.
  - So the time is the bytes term (k / 2 code bytes and k / 16 scale bytes a row), not issue.
  - The block scale (half its E4M3 value) and the tensor divisor (`row_scale`) are applied in
    FP32 after the group's sum, so no weight value is ever rounded to f16.
- **Variant.** The `HNV4` fragment decoder:
  - a quad-pair takes four 16-value blocks, 32 contiguous code bytes;
  - their four scales are one aligned word;
  - each set's divisor is applied on its own rows (gate and up of a stacked plane).
- **Prediction (written 24.11, before the grids).** 3.5-6x faster than master on the release
  NVFP4 shapes at T 1-16 (the bytes term against the emulated tile's measured time).
- **Acceptance / refutation.** Acceptance: at least 2x on the release shapes in every band T 1,
  T 2-4, T 5-8. Refutation: any band slower than master. Byte rule: token-invariant over 1-16
  (byte-identical windows), and within one bf16 ulp of an FP64 reference of the reduced |w x|.
- **A/B.** GV100, route_tune grids, branch against master, the best route a cell, summed per band.
  - Release NVFP4 shapes (160 cells): 0.262 / 0.231 / 0.190 of master at T1 / T2-4 / T5-8, so
    3.8-5.3x faster.
  - Qwen3.5-9B calls (48 cells): 1.001 / 0.987 / 0.698. At T 1-4 those calls are best on other
    routes, so they do not move.
  - Accuracy: max 9e-05 at K 4096, 4e-05 at K 17408; the two-divisor SwiGLU check within the bound.
- **Open.** Under AllowA8, `volta_hmma_route` leaves T 1-4 to R8 (W4a8Nvfp4 on dp4a), as for the
  K-quants. That boundary (kVecRuleMaxTokens) was measured on the K-quants, not on NVFP4. The
  R8-against-HMMA grid for NVFP4 at T 1-4 runs on the GV100 (cov nvr8gv), and its numbers go here.
- **Decision.** Kept, on the HMMA route of the NVFP4 calls the dispatch takes it for.

### Process two independent Inkling 2 control channels per thread

The screen found packet loads pay for the lost parallelism once there is enough work. Keep the 256-value block and scalar code under eight blocks per SM, i.e. 32 packet warps per SM. Check totals at the crossover and near the caller limit. Expect 7 to 17% on aligned even calls above that threshold, >=5% on two architectures and identical BF16 data. Keep odd and misaligned calls on the scalar path.

Measured against 81784a18b on generated inputs. All / 3.446 / 3.050 / 1.130× / 326/428 / 19 / 0.993× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). At H=2304 below two tokens per SM the active subset measured 1.109× across 33 cases, minimum 0.999×. The table includes boundary losses. This is a kernel result, with no estimate of hit frequency.

### U. The Inkling 2 family's own kernels (`src/ops/inkling2/inkling2.cu`, PR #1226): built before its entry
- **Process breach, stated first.** The family's kernels were built and timed before this entry
  existed (codex review of #1226, AGENTS.md). No time prediction was frozen before their first
  measurement, so the numbers below are measurements, not an A/B against a prediction. What
  this entry freezes is the next step's prediction and acceptance (below).
- **Regime.** Inkling-2-Mini decode, T 1-8 a stream, C 1-8, on one card (RTX 4090 first). The
  model has ops no other family has: the depth mix over at most 9 states, the loop controller,
  the norm pair, the short convolution with dynamic taps, and attention with a relative bias
  table and a sink. These are the new kernels: `depth_mix_sums_kernel` / `depth_mix_out_kernel`,
  `control_kernel`, `norm_pair_kernel`, `conv_kernel`, `prepare_kernel`, `attention_kernel` /
  `attention_join_kernel`. The linears and the experts are the generic and MoE paths (their
  kernel facts and the analyzer), with one MoE epilogue added: `MoeActivation::Situ`.
- **Law.** Every new kernel at decode reads at most a few KiB a token, except attention, so the
  first form's time is the launch floor (a graph node, `launch_probe` node_ns) and one DRAM
  latency a dependent load, not bytes.
  - The depth mix as one block a token waited on its loads one after another over H (9.8 us a
    call on the RTX 4090). Split into 9 blocks a token (kMixThreads channels a block), the loop
    keeps 9 loads in flight, and the call falls to the floor of two launches.
  - Attention reads the cached keys and values, 2 x D x 2 bytes a key a KV head, so its time is
    those bytes / the bus once the key splits cover the SMs (flash decoding, twice the SMs, at
    most kAttnMaxSplit splits). Below that, the time is one block's serial walk over its keys.
- **Measured** (RTX 4090, Inkling-2-Mini UD-Q4_K_M, greedy, 256 tokens a stream, wall clock;
  llama.cpp llama-server on the same GGUF, `-np 8`; PR #1226 comments):
  - C 1 / 2 / 4 / 8: 109.6 / 179.9 / 280.7 / 412.7 tokens/s, against 79.1 / 129.4 / 170.9 /
    252.4 for llama.cpp (+39 / +39 / +64 / +64 %);
  - a 2949-token prompt: prefill 0.830 s against 1.425 s (1.72x); 128 decode tokens after it at
    9.64 ms a token against 13.0 (+35 %).
  - Not run: a per-kernel ABBA against a prediction. The kernels are new, and no master time
    exists for them.
- **Prediction, frozen 25.11 23:00 before the next speed step.** The packed projection (q,
  gate, relative and sink from one input as one linear; k, v and taps as another; the analyzer's
  sealed prices, `analyzer_r20/sealed_inkling2.json`) cuts a visit's seven attention
  projections from ~44 us to 24-30 us on the RTX 4090. That saves 0.67-0.96 ms of a
  ~9.1 ms token at C 1 (48 visits), +8 to +12 % decode.
- **Acceptance / refutation, frozen with it.** Accept if the e2e A/B (ABBA, two runs) on the RTX
  4090 gains at least +5 % at C 1 with C 2-8 not below -0.3 %. Below +2 % at C 1 in both runs
  refutes the latency-bound reading of these calls. The byte rule is the KLD bound: mean KLD
  within 15 % of the unpacked form's on the quick corpus.
- **Decision.** The first form is kept, because it is exact, and because its numbers are
  qualified against llama.cpp mainline (`docs/maintainer/inkling2-model.md`). The packed
  projection waits for the A/B above.

### Overlap two native E4M3 packet conversions on paged batch prefill

- **Regime.** Native E4M3 targets, D256 FP8 batch append, 128 to 1024 columns, 2 or 4 heads. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  kv_cache/append/kernel.cuh at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** In the software encoder, pressure from two live packets cost up to
  seven percent at width 1024. Keep that path unchanged. Native E4M3 takes
  a float pair per instruction. Issue loads and scale work on the two planes
  together and keep their original represented FP16 scales.
- **Prediction.** 0.60 to 0.90 of the existing time on aligned native batch prefill. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 1200 target cases, median stage time moved from
  3.9450 to 3.1013 us. The geometric mean paired speedup was 1.277x.
  The confirmation ranged from 1.186x to 1.357x per GPU.
  1200 cases cleared 1.05x, 0 lost and the weakest reached 1.091x.
  Both arms passed the independent reference and byte checks.

### Flatten contiguous FP8 block packing and fold positive maxima in hardware

- **Regime.** FP8 B128 prefill with a single G128 activation pack per call.
  One warp consumes precisely 128 values. With a dense source and destination,
  that warp already knows all its addresses. Pitched input keeps row arithmetic.
- **Prediction.** Direct offsets plus a warp magnitude fold should reduce launch
  cost by 15–35% before saturating memory bandwidth. Include pitched rows,
  tails, exceptional inputs and large working sets.
- **Acceptance.** Byte check every code and scale, guards, zeros and nonfinite
  inputs versus stock, plus a CPU oracle on finite data. Require a 5%
  win on two devices, with a second seed and a stock self-race. Include
  weak cells and avoid changing dispatch on a repeatable regression.
- **Final comparison.** 1.209x, 268/288 at 1.05x or better, 7 below 1.0x, minimum 0.991x. Weakest RTX 4060 Ti fp8block K=16384, rows=768.

### Overlap two native E4M3 packet conversions on paged batch prefill

- **Regime.** Native E4M3 targets, D256 FP8 batch append, 128 to 1024 columns, 2 or 4 heads. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  kv_cache/append/kernel.cuh at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** In the software encoder, pressure from two live packets cost up to
  seven percent at width 1024. Keep that path unchanged. Native E4M3 takes
  a float pair per instruction. Issue loads and scale work on the two planes
  together and keep their original represented FP16 scales.
- **Prediction.** 0.60 to 0.90 of the existing time on aligned native batch prefill. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 1200 target cases, median stage time moved from
  3.9450 to 3.1013 us. The geometric mean paired speedup was 1.277x.
  The confirmation ranged from 1.186x to 1.357x per GPU.
  1200 cases cleared 1.05x, 0 lost and the weakest reached 1.091x.
  Both arms passed the independent reference and byte checks.

### V. Block-scaled FP8 prefill tile, `generic_fp8_block.cu` (#1254, PR #1263): built before its entry
- **Process breach, stated first.** The tile was built and timed before this entry existed (codex
  review of #1263). One prediction was written in the session notes before the first A/B (below);
  it was not frozen here. No acceptance or refutation criterion existed before the runs, and none
  can be frozen now: the decision below rests on the A/B against master alone.
- **Regime.** Linears of FP8 E4M3 checkpoints with 128 x 128 block scales
  (`FP8_E4M3FN_B128_F32`, Qwen3-8B-FP8), prefill (T >= 17, K a multiple of 128), under a policy
  that allows A8, on chips with FP8 `mma.sync` (AD10x, GB20x). C1 comparison: prefill 0.44-0.78x
  of vLLM / SGLang.
- **Law.** Today's route is the A16 register MMA with the `Fp8B128Decoder`: each weight byte is
  decoded to BF16 in registers and multiplied at the BF16 tensor rate, half of the FP8 rate on
  these chips, with the decode on the issue path (RTX 4060 Ti: GEMM 10.10 s of a long prefill).
- **Variant.** Activations quantized to E4M3 per token x 128-value block (one activation scale a
  block), then a 128 x 128 x 128 tile on `mma.sync` e4m3 (three stages, XOR swizzle), and the
  per-K-block fold `acc += part * a_scale[token, kt] * w_scale[block, kt]`; Store, AddResidual
  and SwiGLU epilogues through `store_output`.
- **Prediction (session notes, 30.11 16:00, before the A/B).** RTX 5090 Qwen3-8B-FP8 long
  prefill 7588 -> >= 9500 tok/s (+25-35 %), GEMM ~1.9 s -> ~1.1 s.
- **A/B** (master against the branch, two runs each, the C1 campaign's long-prefill job):
  - Protocol (`c1ab.sh`, every C1 A/B of V-Z): fresh Release builds of master and the branch, then
    four runs in the order master, branch, master, branch, each a new server process of the
    campaign job's exact command: a warm-up pass (short chats; never the measured long prompt, so
    no prefix-cache hit), then the measured pass (one ~24K-token prompt, prefill + 32 tokens)
    under an nsys capture. The kernel times quoted are that capture's sums.
  - V, W and X ran ABAB, not the ABBA the page asks for (`c1ab.sh` defaulted to it; ABBA is its
    default since 01.12); Y and Z were re-run ABBA. Drift is bounded by the spread of the two
    runs a side, at most 1 % in V and W, against their gains of +44 to +99 %. X's +7.5 to
    +8.8 % is re-measured ABBA (under X).
  - RTX 5090: 7611 / 7541 -> 12433 / 12304 (+63 %); GEMM 1.90 + 0.24 s -> ~0.8 s.
  - RTX 4090: 4510 / 4506 -> 8982 / 8970 (+99 %).
  - RTX 4060 Ti: 1540 / 1539 -> 2474 / 2473 (+61 %); GEMM 10.10 s -> 4.86 s (2.08x); decode
    unchanged (24.71 tok/s).
  - The prediction was wrong on the low side: the A16 register MMA was further from its peak at
    prefill than the law assumed, and the FP8 tile runs 2.1-2.4x it.
- **Byte rule.** Bounded error, not exact (E4M3 activations): `check_fp8_a8` bounds the
  relative error at 0.05 (SwiGLU 0.07), activation magnitudes from 2^-4 to 2^4 a block. KLD of
  the model on the quick corpus (`ninferno-perplexity`, Qwen3-8B-FP8, context 4096, stride
  2048; RTX 4060 Ti at 56589ea44, this tile against the exact reference): mean KLD 0.0031,
  median 0.0008, p99 0.035; top-1 agreement 97.8 %; PPL ratio 1.0011.
- **Decision.** Kept, as an intercept in `generic::run`; its route on the selector side (describe,
  goldens, manifests) is #1265.

### Elect only draft ids that can affect the two token stripes of a warp

- **Regime.** Speculative partial sampling with count-based penalties at K=7 through 15, with
  two resident tokens per lane and positive temperature.
- **Counted law.** In a vocabulary of 131072 through 262144 tokens a warp sees only 64 ids. For
  a uniform 15-step history, fewer than one warp in a hundred needs to adjust either count. Read
  one prefix id in each of the first K lanes and ballot matches in the two stripes. Visit the
  set bits, preserving duplicates and adding any own side token as before.
- **Prediction.** Expect 8 to 20% off the full partial kernel when presence or frequency
  penalties are active. Report shorter lists, repeated-id collisions, bias-only and raw controls
  separately.
- **Check.** Check exact partial keys, including rankings of tied and repeated tokens and
  inactive columns, a host reference for count scores, and the complete verifier state. Require
  exact results and at least 5% paired speedup on multiple GPUs in the stated regime. Report
  slower cells and controls separately.
- **Measured.** Confirmation on 7 GPUs gave 121.913 to 115.409 us, 1.057x paired and 1.054x
  against the faster stock repeat. 220/518 primary cells reached 1.05x, 2 were slower. The
  lowest primary ratio was 0.957x on RTX 5090 at `131072_1_7_0_1`. Other confirmation groups
  include bias-control 0.999x (355/714 slower, minimum 0.948x), collisions 1.065x (13/210
  slower, minimum 0.933x), greedy 1.094x (12/126 slower, minimum 0.941x), raw 0.991x (161/210
  slower, minimum 0.907x), short-prefix 1.003x (76/196 slower, minimum 0.959x).

### W. W4A4 128 x 128 tile: two K tiles a stage, token-fast grid (#1262, PR #1269): built before its entry
- **Process breach, stated first.** The variant was built and timed before this entry existed
  (codex review of #1269). Its predictions were written in the session notes before each
  measurement (below); they were not frozen here. No acceptance or refutation criterion existed
  before the runs, and none can be frozen now: the decision below rests on the A/B against master
  alone.
- **Regime.** The generic W4A4 tile at prefill on sm_120a (NVFP4 weights and activations), the
  wide SwiGLU gate/up of Gemma 4 31B NVFP4 ([43008, 5376], T 2048) first. C1 comparison: RTX 5090
  prefill 5117 tok/s against vLLM's 5919.
- **Law.** ncu on the gate/up call (RTX 5090): 126 registers, occupancy 33 %, IPC 0.35, MIO
  throttle 20.9 of 44.9 cycles a warp: shared-memory instruction issue binds, at 280 TFLOPS
  against 1080-1405 for the native NVFP4 kernel on the same chip.
- **Variant.** Two K tiles a stage (kKSteps = 2), two stages, 36.9 KB of dynamic shared memory,
  the swizzle widened to the stage row; then a token-fast grid (blockIdx.x = token tiles) so the
  CTAs that share a weight tile run together and read it from L2. Sums and bytes unchanged.
- **Prediction (session notes, before each measurement).** Gate/up 3389 us -> <= 2400 us with the
  MIO throttle under 10 cycles; then <= 1300 us with the weights read once; e2e long prefill
  5117 -> >= 6800 tok/s.
- **A/B** (RTX 5090; kernel times from ncu with `--clock-control none` on the branch and master
  builds, e2e by `c1ab.sh` as under V): gate/up 3389 -> 1756 us (MIO stall gone, IPC 0.35 -> 1.0, DRAM 70 %), then
  1095 us (868 TFLOPS, L2 hit 97 %); 32 x 128 tile 11843 -> 3165 us, 64 x 128 6290 -> 2074 us;
  e2e 5083 / 5050 -> 7346 / 7318 tok/s (+44.7 %; vLLM 5919). Every prediction held.
- **Byte rule.** Exact against the old tile: the per-element sums run in the same order
  (invariance test at K = 1088, a partial last stage).
- **Decision.** Kept.

### X. KV4 tiled attention on sm_80-89 (#1256, PR #1268): built before its entry
- **Process breach, stated first.** The variant was built and timed before this entry existed.
  Its prediction was written in the session notes before the A/B; it was not frozen here. No
  acceptance or refutation criterion existed before the runs, and none can be frozen now: the
  decision below rests on the A/B against master alone.
- **Regime.** Prefill attention over an NVFP4 (KV4) cache on GA10x and AD10x. C1 comparison: KV4
  prefill 0.87-0.88x of the BF16-cache prefill on GA106 / AD106, the grouped KV4 kernel 2.2-2.3x
  the BF16 tiled kernel's time.
- **Law.** The grouped kernel decodes each KV4 block once a query group and runs its products on
  register fragments; the BF16 tiled kernel streams keys and values through producer warps into
  shared memory. The KV4 tiled kernel was built only with the native NVFP4 kernels (sm_90+), so
  sm_80-89 had only the grouped one.
- **Variant.** The tiled KV4 kernel on sm_80-89: four producer warps, `kv_mbarrier_*` helpers
  that poll `mbarrier.test_wait.parity`, and `setmaxnreg` only in a tree with the native NVFP4
  kernels.
- **Prediction (session notes, before the A/B).** RTX 3090 Qwen3.5-9B AWQ KV4 long prefill
  +10-15 % (attention 2.2x faster).
- **A/B** (master against the branch, two runs each, `c1ab.sh` as under V): RTX 3090 4259 / 4244 -> 4633 / 4618
  (+8.8 %), attention 1220 -> 809 ms (1.5x); RTX 4090 10433 / 10410 -> 11205 / 11206 (+7.5 %),
  attention 450 -> 321 ms. The prediction was wrong on the high side: attention gained 1.4-1.5x,
  not 2.2x. The binding term of the four producer warps (decode issue or the barrier wait) is
  not counted yet; ncu on that cell is the next step.
- **Byte rule.** The conformance points of `ninferno_softmax_attention_test`: passed in the full
  sm_89 ctest of master 9fdbce5cb, which holds X, on the RTX 4090, and in its full sm_86 ctest on
  the RTX 3060 (440/440 each).
- **Law, counted after the A/B (#1273).** ncu on the RTX 4070 Ti (AD104): one CTA an SM (255
  registers, 98 KB of shared memory), so one consumer warp a scheduler; the tensor pipe is active
  33 % of the cycles. The kernel is latency-bound: the producer warps' issue is not the term
  (`__nanosleep` in their wait loop: 0.0 % on AD104 and AD106, -0.1 % on GA102), nor the MMA rate
  (P V on the FP16-accumulate MMA, twice the rate: kernel -2 % on AD104, e2e -0.6 % on the RTX
  4090). The next variant raises the consumer warps a scheduler (#1273).
- **A/B re-run, ABBA** (01.12, master 3fb4ba45d before #1268 against its merge eb299f3bf, the
  Qwen3.5-9B Q4_K_M KV4 long-prefill job): RTX 3090 4340 / 4324 -> 4696 / 4696 tok/s (+8.4 %);
  RTX 4090 10385 / 10389 -> 11176 / 11171 (+7.6 %). The ABAB result holds.
- **Decision.** Kept on its A/B (+7.6-8.4 % ABBA on both chips, no regressed cell); the latency
  term is counted and its variant is #1273's.

### Y. Volta HMMA kernel at 32 columns (#1260)
- **Regime.** Volta (GV100) speculative verify at T 17-32 of the formats the HMMA kernel reads
  (Q4_K / Q5_K / Q6_K, Q8 G32, NVFP4): MTP3 at C = 8 and DFlash7 at C = 4 verify 32 columns. C1
  comparison: Qwen3.5-9B Q4_K_M MTP3 C = 8 at 174.7 tok/s on the V100 (0.39-0.74x of the
  reference engines; RTX 4090 1517).
- **Law.** From 17 tokens these calls take the tiled route: the weight is decoded to an f16 copy
  (`decode_rows`, 21.7 s of the job's kernel time) and a CUTLASS GEMM reads it again (25.5 s),
  82 % of 57.5 s. A 4-bit weight costs about 0.56 bytes a value read once; the copy costs that
  plus 2 bytes written and 2 bytes read, ~8x. The HMMA kernel at 16 columns reads it once and is
  issue-bound (one superblock ahead, `vhmma` kernel facts).
- **Variant.** `volta_hmma_kernel` with four column groups (NG = 4), run as two passes of two
  column groups over each scale group (the partial sums of two groups live at a time; the weight
  fragments are decoded once a pass). One superblock ahead whatever the grid. The selector keeps
  the HMMA kernel through 32 tokens (`kVoltaHmmaMaxTokens`), ahead of the tiled route and of a
  pin, as the tiled route. sm_70 registers (ptxas): Store / AddResidual 235-255, no spills;
  SwiGLU at 255 with 28 bytes of spills (Q4_K), 172 (Q6_K), 216 (Q5_K).
- **Prediction (frozen 30.11 18:30).** Qwen3.5-9B Q4_K_M MTP3 C = 8 on the GV100: aggregate
  174.7 -> >= 260 tok/s; the verify calls' kernel time (decode_rows + CUTLASS, 47.2 s) -> <= 15 s
  of HMMA; the gate/up verify call <= 0.45 ms.
- **Acceptance / refutation (frozen with it).** Accept at >= +30 % aggregate (ABBA, two runs a
  side). Under +15 % refutes the bytes reading: then the HMMA pass at 32 columns is issue-bound
  past the copy's price, and the SwiGLU spills are the first term to count. No-regression bound:
  decode (T 1-16) runs the same kernel instances (8 and 16 columns keep their code order);
  prefill chunks above 32 keep the tiled route.
- **Byte rule.** Exact per column: a token's bytes depend on its own column only, in the same
  order at 8, 16 or 32 columns. Checked by `check_volta_hmma_invariance`
  (`ninferno_linear_generic_test`): the T = 32 call (NG = 4, two passes of 16 columns) is the
  reference, run twice equal, its first 16 tokens byte-equal to the T = 16 call's (NG = 2), and
  every window of 1..32 columns at offsets 0..8 byte-equal to it, for Q4_K / Q5_K / Q6_K / Q8 on
  Add and SwiGLU, A16 and A8 policies. The 32-column path thus gives the bytes of the 8 / 16-column
  paths that the FP64-oracle checks validate. Passed in the full sm_70 ctest at e0182becc (#1274)
  on the GV100 (440/440).
- **A/B** (master against the branch, two runs a side, `c1ab.sh` as under V: the order was
  master, branch, master, branch, not ABBA as the gate said; the C = 8 short-chat job, its warm-up
  the same chats): GV100 aggregate 185.0 / 183.2 ->
  389.5 / 386.1 tok/s (+111 %). Accepted: past the +30 % bound.
- **Kernel predictions, measured after the A/B** (the A/B's own capture recorded no kernels: the
  system nsys does not trace sm_70; re-run with nsys 2025.1.3 at f4dfaea84, the head with the band
  under the speed profile only, `c1ab.sh` as under V): aggregate 167.6 / 168.8 -> 358.9 / 358.6 tok/s
  (+113 %); the verify calls' copy route (`decode_rows` + CUTLASS) 49.9 s -> 4.0 s (the wider calls
  that keep it), the HMMA kernel 5.1 -> 19.7 s: the verify widths now cost 14.6 s of HMMA against
  the frozen <= 15 s; the gate/up verify call (`volta_hmma_kernel<HK45<4>, SwiGlu, 4, 1>`) 419 us
  on average against <= 0.45 ms. Both held.
- **ABBA re-run** (the frozen order, after the first A/B's master-branch-master-branch order;
  master 944cb142a against e0182becc, the merged head, nsys 2025.1.3, the same job): aggregate
  163.8 / 166.9 -> 360.9 / 365.4 tok/s (+120 %). Accepted under the frozen gate.
- **Decision.** Kept (PR #1274, merged).

### Use shared signed and asymmetric nibble packets on full prefill waves

- **Regime.** Q4 G64, Q5 G64 and U4 G32, G64 and G128, 2048 through 6144 features, 1048576 or
  more outputs.
- **Counted law.** A four-byte word holds eight low nibbles. A compile-time codec chooses the
  sign bit or group zero point, and the optional Q5 sign plane. Recover exact pair differences
  at 1024 in half precision and scale in FP32. Preliminary 256-block dispatch was marginal on
  wider cards. Keep at least 1024 blocks for concurrent row reads on current high-SM parts.
- **Prediction.** Expect 8 to 22% less time per full gather. Inspect every format and compare 64
  and 128 thread schedules on repeated and scattered rows.
- **Check.** Check outputs against stock and a host scalar byte-plane decoder. Include short,
  repeated and offset controls, ids and guards. Require exact results and a conservative gain of
  5% across the primary grid on at least two GPUs. Reject repeatable control regressions above
  2% in the aggregate. Report slower cells and controls separately.
- **Measured.** Confirmation on 4 GPUs gave 8.306 to 7.404 us, 1.122x paired and 1.109x
  against the faster stock repeat. 710/1000 primary cells reached 1.05x, 96 were slower. The
  lowest primary ratio was 0.884x on RTX 4090 at `2048_5_512_1_16`. Other confirmation groups
  include offset 1.001x paired and 0.992x strict (156/200 slower, minimum 0.923x), short
  1.000x paired and 0.987x strict (1457/1800 slower, minimum 0.886x).

### Z. Volta BF16 KV prefill attention on mma.m8n8k4 (#1255)
- **Regime.** Prefill attention over a BF16 cache on Volta (GV100), head dim 256, causal, the full
  layers of the Qwen 3.5 / 3.6 / 3.8 hybrids. C1 comparison: prefill 2.1-2.8x behind llama.cpp
  on the V100. Qwen3.5-9B Q4_K_M, one 21,283-token prompt: 1,311 tok/s, kernel time 16.8 s, of
  which `bf16_kv_tiled_mma_kernel` 10.32 s (61 %).
- **Law.** sm_70 has no m16n8k16 MMA: each of the tiled kernel's BF16 / F16 products runs as
  `mma_bf16_fma_call` (FP32 FMAs over warp shuffles, ~100 instructions a product for 16 rows).
  The 8 full layers' causal work (QK and PV, 2 FLOP a product, half the square) is 2 x
  21,283^2 x 16 heads x 256 x 8 = ~3.0e13 FLOP;
  3.0e13 / 10.3 s = 2.9 TFLOPS, against ~125 TFLOPS of HMMA.884 on the V100: the issue of the
  emulated products binds.
- **Variant.** A Volta kernel of the same partition (64 query rows a CTA, 4 warps of 16 rows,
  32-key steps): Q held as f16 in shared memory, K and V staged from the BF16 / FP16 cache and K
  converted to f16 there (padded rows, no swizzle); S = Q K^T on `mma.m8n8k4.row.col` (a warp's
  16 x 32 scores as eight 8 x 8 tiles, two a quad-pair), the online softmax on the accumulators
  (row reductions over lanes ^2 and ^8), P rounded to f16 through shared memory, O += P V on
  `mma.m8n8k4.row.row` (FP32 accumulation, 16 x 256 a warp, 128 registers a lane).
- **Prediction (frozen 30.11 18:40).** The 21,283-token prompt's attention 10.3 s -> 0.5-1.5 s
  (20-60 TFLOPS effective: f16 operand loads from shared memory bind, not the HMMA pipe);
  prefill 1,311 -> 2,600-3,300 tok/s.
- **Acceptance / refutation (frozen with it).** Accept at >= +60 % prefill on that job (ABBA,
  two runs a side). Under +30 % refutes the reading that the emulated products bind (then the
  staging or the softmax is the next term, from ncu). No regression: decode keeps its kernels
  (the key-major Volta decode, #877); other arches keep theirs (the kernel is sm_70 only).
- **Byte rule.** Not exact against the emulated kernel (f16 K and Q operands instead of FP32
  emulation of BF16; Qwen 3.5's q_norm / k_norm keep them in f16 range): the KLD bound on the
  quick corpus, and `ninferno_softmax_attention_test`'s conformance points against FP64.
- **A/B** (master 29b6db1e0 against b4b076ed1, ABBA, the C1 long-prefill job on the GV100):
  prefill 1311 / 1251 -> 2543 / 2536 tok/s (+98 %). Accepted: past the +60 % bound; the
  prediction's lower bound (2600) was 2 % high.
- **Attention prediction, measured** (ABBA re-run with nsys 2025.1.3: master da2f736f0 against
  13240a263, the same job): prefill 1159 / 1241 -> 2523 / 2522 tok/s (+110 %); attention kernel
  time 11.50 s (`bf16_kv_tiled_mma_kernel`, two runs) -> 1.91 s (`bf16_kv_tiled_volta_kernel`)
  against the frozen 0.5-1.5 s: missed, 0.4 s above the upper bound (about 15.8 TFLOPS effective,
  below the 20-60 assumed). The prefill gate holds (+110 % against +60 %); the attention bound did
  not: the kernel is 6x faster, not 7-20x (#1278 lists its remaining terms: a stale price, 2-way
  bank conflicts, one-stage loads, spills).
- **Accuracy (the byte rule's two checks).** FP64 conformance: `ninferno_softmax_attention_test`
  holds its points in the full sm_70 ctest at 13240a263 on the GV100 (440/440). KLD on the quick
  corpus (Qwen3.5-9B Q4_K_M, KV BF16, context 4096 / stride 2048), against master e94eb2e30's
  exact route as the reference: master fast 0.001168 (top-1 99.130 %); Z exact 0.000000
  (top-1 100 %: the same logits as master's exact route); Z fast 0.001057
  (top-1 99.135 %, PPL ratio 1.0001). Within the bound: Z's f16 operands add no measurable error.
- **Decision.** Kept (PR #1277).

### AA. R8's pre-quantized activation laid group-major (#1248, PR #1348): built before its entry
- **Regime.** R8 (the W4A8 / k-quant dp4a decode kernel) at verify widths T 2-8, where it reads
  the quantizer's pre-quantized codes and scales from global memory. Profile of q6k add 4096 x
  12288 at T 4 (ncu, `--clock-control none`; shares, not absolute times):
  - GA102: w4r1 L1/TEX 88 % busy, DRAM 40 %; T 4 runs 1.65-1.97x its T 1 time on the same weight
    bytes;
  - AD102: L1 67 %, DRAM 58 %.
- **Law.** A warp's lane `group` read block `group * kGroup + j`, so its 16-byte loads were kGroup
  blocks apart: Q6_K's 128-byte rows made 32 lines a load where 8 would do. The L1 bytes moved are
  the same on both dies: L1 busy time (share x duration) is 105 us against 48.5, a ratio of 2.17
  against the L1 capacity ratio (SMs x clock) of 2.3. So on GA102 the L1 datapath binds.
- **Variant.** The quantizer lays a row's blocks group-major for the R8 call's codec: block b at
  `(b % group) * (blocks / group) + b / group`, with `codec_traits.h` `r8_group_blocks` = span x
  stride. The kernel reads in that order, 8 lines a load whatever the codec. The prepared rule
  carries the group as its variant, so only a group of one matches W4A8's layout. The analyzer's
  activation L1 term counts 8 lines a code load and 1 a scale load.
- **Prediction (in #1248 before the change; not frozen with acceptance criteria).** The bound: if
  T 4 streamed at T 1's DRAM share, GA102's R8 on that call would take about 64 us instead of
  106-120 (ncu durations). No acceptance criterion was written before the A/B. This entry records
  that.
- **Measured** (RTX 3090, route_tune, graph timing, best R8 route of each cell; before → after):

  | cell | before (us) | after (us) | change |
  |---|---:|---:|---:|
  | q6k add 4096 x 12288, T 4 | 96.0 | 68.4 | -29 % (the bound's 64 us, read at ncu's clocks: within 7 %) |
  | q6k add 4096 x 12288, T 2 | 71.4 | 65.0 | |
  | q6k store 4096 x 4096, T 4 | 32.6 | 24.2 | |
  | q4k add, T 4 | 59.8 | 46.9 | |

  T 1 is unchanged: there the quantization runs inside the CTA.
- **End to end.** Selector picks move on three boards only (L4, RTX 4060 Ti, unknown-sm120-48sm),
  mostly between R8 schedules. On GA102, R8 stays slower than rmma and ggml_vec at T 2-8 (q6k add
  T 4: rmma.w1x8 60.4 us against R8's 72.4), so Qwen3.5-9B decodes the same there (C1-C8 within
  0.5 %). The gain reaches the models only where R8 is the pick at verify widths (q8 / NVFP4 T 2-4,
  #1207).
- **Byte rule.** Exact: the same codes and scales in another order. `check_r8_invariance`
  (`test_generic_linear.cpp`) holds the pre-quantized T 2-8 output byte for byte equal to the
  in-kernel path, for every format with the pre-quantized form.
- **Decision.** Kept: a layout fix whose kernel-level gain was measured and whose output is exact.
  The acceptance was not frozen beforehand, and is named here as missing.

### Map suppression controls to fixed groups of lanes

- **Regime.** Checkpoint token suppression on 8 to 128 logits columns in speculative decoding.
  Lists one through sixteen ids long.
- **Counted law.** A single CTA divides each thread index by a runtime packet length and walks
  all columns serially beyond 128 stores. Split the column grid into groups of eight or
  thirty-two. A lane then addresses one fixed id slot. Read the by-value list as grid constant
  to avoid private copies. Preserve packet order and the exact suppressed BF16 bit pattern.
- **Prediction.** Expect 8 to 25% on the suppression kernel. Include short single-token decode
  and longer multi-launch lists separately.
- **Check.** Compare with all CPU edits including guards, first and last ids and repeated ids in
  different packets. Test odd shapes and an empty edit list outside timing. Require exact
  results and at least 5% paired speedup on multiple GPUs in the stated regime. Report slower
  cells and controls separately.
- **Measured.** Confirmation on 4 GPUs gave 1.381 to 1.052 us, 1.314x paired and 1.302x
  against the faster stock repeat. 243/360 primary cells reached 1.05x, 79 were slower. The
  lowest primary ratio was 0.885x on RTX 3080 at `248077_8_16_0_0`. Other confirmation groups
  include packets 1.363x (39/168 slower, minimum 0.914x), small 1.088x (67/144 slower, minimum
  0.872x).

### Complete a projected sixteen-way shortlist inside one block

- **Regime.** LinearTopK projected BF16 shortlist, 131072 through 262144 head rows and one to
  128 columns. The producer emits one sorted list per 1024 rows.
- **Counted law.** Up to 256 lists of sixteen ordered BF16 keys fit in 4096 words when the local
  id tie-break is represented by the list position. Every pair of lists covers disjoint, ordered
  id intervals. A single block can merge independent sets of two or four pairs per half warp
  then complete the tree without an extra launch or a global intermediate. Compare retaining the
  full-key lookup at the end and staged ids.
- **Prediction.** Expect 10 to 30% less time per full merge chain. Include partial producers,
  remapped and ordinary columns, all-equal scores and native controls.
- **Check.** Verify all sixteen score/id pairs against host order, including ties at a shortlist
  boundary and remapped ids. Exercise the actual dispatch, unsorted Q4, FP32 producers and small
  projected controls. Require exact results and a conservative gain of 5% across the primary
  grid on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate.
  Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 4.166 to 3.201 us, 1.303x paired and 1.283x
  against the faster stock repeat. 359/360 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.033x on RTX 5090 at `131072_32_1024_0_131072`. Other confirmation
  groups include native 1.000x paired and 0.994x strict (147/170 slower, minimum 0.955x),
  small 1.001x paired and 0.982x strict (33/45 slower, minimum 0.919x).

### Map suppression controls to fixed groups of lanes

- **Regime.** Checkpoint token suppression on 8 to 128 logits columns in speculative decoding.
  Lists one through sixteen ids long.
- **Counted law.** A single CTA divides each thread index by a runtime packet length and walks
  all columns serially beyond 128 stores. Split the column grid into groups of eight or
  thirty-two. A lane then addresses one fixed id slot. Read the by-value list as grid constant
  to avoid private copies. Preserve packet order and the exact suppressed BF16 bit pattern.
- **Prediction.** Expect 8 to 25% on the suppression kernel. Include short single-token decode
  and longer multi-launch lists separately.
- **Check.** Compare with all CPU edits including guards, first and last ids and repeated ids in
  different packets. Test odd shapes and an empty edit list outside timing. Require exact
  results and at least 5% paired speedup on multiple GPUs in the stated regime. Report slower
  cells and controls separately.
- **Measured.** Confirmation on 4 GPUs gave 1.381 to 1.052 us, 1.314x paired and 1.302x
  against the faster stock repeat. 243/360 primary cells reached 1.05x, 79 were slower. The
  lowest primary ratio was 0.885x on RTX 3080 at `248077_8_16_0_0`. Other confirmation groups
  include packets 1.363x (39/168 slower, minimum 0.914x), small 1.088x (67/144 slower, minimum
  0.872x).

### Let selecting warps finish the Gemma 4 small-token expert map

The current SmallT grouping launches 32 warps even for T2. It
spills the selected ids and intra-expert ranks to two shared arrays
before another set of lanes writes the packed and inverse maps. The
T8 Gemma 4 NVFP4 graph paid 97 µs in 30 group calls on a 5090,
including any dependency wait. Keep publish_group_rank from #2084
unchanged. At most sixteen warps are needed in the public route.

Keep each winner and rank in its selecting lane across the prefix
scan. Compare a compact block with a token membership mask per
expert. There is at most one assignment per token to a given expert,
so a popcount gives the size and another over lower bits gives the
intra-expert rank. This also makes the internal order deterministic.
Compare against an atomic counter and against a smaller CTA alone.
A third option writes the one-bit memberships without atomics from
the warp that owns each token. Test the original prefix and a packed
assignment and nonempty prefix. The prefill scan of #2017 covered
different outputs, so the prefix alone cannot count as a finding.

Predict 10–22% for T2–8, and a smaller gain near T16. Include
congested and distinct expert sets, saturated logits, ties and
all-invalid inputs. Require identical ids, weights, ordered expert
list and offsets. For every run validate both maps as inverse
permutations, the owning expert and a rank-ordered endpoint. The
old map grants ranks via atomics and does not guarantee their raw
order. Keep the 17–128 forced route and the PDL handoff unchanged.

### Remove the late expert-scale read from Gemma 4 grouping

The compact S2 prototype took 1.813 µs at T8 with random
scores on a 5070 Ti, down from 1.942. Near T16 the single CTA
only gained 3%. The 128 expert gains are read-only model weights.
Their current load depends on the final winning id, after all
eight exchanges, and sits ahead of the barrier before the scan.

Compare three independent placements. Load the complete 512-byte
table once per CTA before the existing dependency wait. Let the
warp keep the normalized weight while counting assignments, then
publish the gain-adjusted value after the prefix scan. Or let
the winning lane carry its gain using a shuffle. Preserve every
FP32 operation and retain the original ballot as one control.
Another control replaces ballot and slot broadcast by an exact
minimum over matching ids after the maximum rank. Do not fetch
the router partials before the dependency wait.

Use master, the strongest lane-local variant from the first
screen and a compact block alone as controls. Expect 5–12% on
top of the compact group and larger gains when the table misses
L2. Compare all ids, actual route weights, metadata, inverse
maps and endpoint FMAs. Cover ties, signed zero, nonfinite
values and the unchanged forced route in the same trials.

### Fill adjacent small QSA pool masks in subwarps

- **Regime.** Qwen4 QSA all-pools prefix, 128 to 1023 rows, up to 8 mask words. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  qwen4_qsa/index.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** A CTA of four warps emits four rows with at most eight active lanes each.
  Assign eight lanes per row to emit sixteen rows in one CTA, with one
  32-byte sector per full subwarp. The policy leaves small grids alone.
- **Prediction.** 0.46 to 0.93 of the original bitmap time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 396 target cases, median stage time moved from
  1.2610 to 1.0932 us. The geometric mean paired speedup was 1.180x.
  The second sweep ranged from 1.116x to 1.190x per GPU.
  316 cases cleared 1.05x, 9 lost and the weakest reached 0.987x.
  Both arms passed the independent reference and byte checks.

### Share four DSA index butterflies on grids with at least 32 warps per SM

- **Regime.** DSA standalone BF16 index key normalization on prefill grids with 2048 or more keys and 32 or more warps per SM. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/dsa/dsa.cu at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The unbounded prototype helped only when enough warps were active
  to hide a final broadcast. For eight or more blocks per SM, keep
  the XOR tree but discard half of the duplicate partials at each
  of the first two levels and finish each sum in a different octet.
  A broadcast from each octet restores the original stripe order.
- **Prediction.** 0.73 to 0.94 of the current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 298 target cases, median stage time moved from
  5.3500 to 4.5440 us. The geometric mean paired speedup was 1.183x.
  The confirmation ranged from 1.114x to 1.228x per GPU.
  292 cases cleared 1.05x, 1 lost and the weakest reached 0.998x.
  Both arms passed the independent reference and byte checks.

### Fill adjacent small QSA pool masks in subwarps

- **Regime.** Qwen4 QSA all-pools prefix, 128 to 1023 rows, up to 8 mask words. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  qwen4_qsa/index.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** A CTA of four warps emits four rows with at most eight active lanes each.
  Assign eight lanes per row to emit sixteen rows in one CTA, with one
  32-byte sector per full subwarp. The policy leaves small grids alone.
- **Prediction.** 0.46 to 0.93 of the original bitmap time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 396 target cases, median stage time moved from
  1.2610 to 1.0932 us. The geometric mean paired speedup was 1.180x.
  The second sweep ranged from 1.116x to 1.190x per GPU.
  316 cases cleared 1.05x, 9 lost and the weakest reached 0.987x.
  Both arms passed the independent reference and byte checks.

### Queue each lane's four exact keys before selecting eight experts

The first lane-local map by itself is insufficient and was also
tried before #2084. Its best follow-up delayed publication until
after counting assignments, gaining only 1.043× over those
controls on one SM120. Keep this as a comparator. Change the
rank recurrence itself. Stably sort four full-width monotone
keys inside each lane using adjacent exchanges, preserving
relative order for ties. Elect by the leading key and shift the
winning lane's queue once. Use a register carrying its original
slot so that every raw logit remains unmodified, including NaNs
and signed zeros. An alternative shifts the raw values too.

Compare identifying the winning lane by an elected-lane equality
and by the absence of a match in the lower lane mask. The latter
removes first-bit detection from the next rank's dependencies.
Test moving the index-to-gain read behind the scan against the
previous control. No lossy score representation, full-word
rebasing, approximate buckets, duplicate detection or fallback.
Predict an additional 5–12% on short groups. Validate ids, raw
weights, grouped offsets, packed maps and a rank-ordered endpoint
on every run. Compare saturated scores, adjacent values, infinities,
tie permutations, signed zeros and all-invalid rows.

#### Measurement and limits

Each lane owns four consecutive experts. Sort the four full-width keys once using strict
adjacent exchanges, carrying the original logits and slots with them. A ballot elects the
lowest tied lane. No lane with a winning predecessor may advance its queue. A zero key sorts
below the key for negative infinity. The next maximum can start before the owner index and
two payload shuffles are ready.

Direct comparison with 2206ee76a at T2–16 on both SM120 GPUs. 1.815 → 1.548 µs, 1.170×
paired, 300/300 ≥1.05×, minimum 1.0652×. With the PDL attribute on, 1.682 → 1.465 µs, 1.179×
paired, 150/150 ≥1.05×, minimum 1.0755×. The forced calls at T1 and above T16 gave 2.385 →
2.384 µs, 1.000× paired, 20/80 ≥1.05×, minimum 0.9925×.

C uses the compact map and deferred gain with the original election. It measured 1.815 →
1.687 µs, 1.071× paired, 198/300 ≥1.05×, minimum 0.9966×. D uses the new queue inside the
original 32-warp map. It measured 1.815 → 1.686 µs, 1.073× paired, 276/300 ≥1.05×, minimum
1.0070×. Source builds for SM120a use 40 registers and 1,024 shared bytes for the new path
compared with 64 registers and 9,220 shared bytes before.

Against the fastest of A, C and D per case, 1.676 → 1.548 µs, 1.086× paired, 251/300 ≥1.05×,
minimum 0.9990×. This includes the two partial implementations in the same experiment. 3
cases fell below parity against these controls.

The lane-local map alone was also investigated in #2084. Its packed-prefix version measured
1.061× here, against 1.002× for membership masks. The deferred gain gave 1.042× over the
best preceding control. Having the queue wait for the owner index gave 1.008× against the
earlier controls. A lower-lane mask with shifted raw values reached 1.078×. The election is
the additional mechanism beyond the compact CTA. The packed prefix by itself is not a
separate gain.

The group map does not require the atomic slot rank to match across launches. Every
assignment recovers its own slot through packed_index. At forced T17–128, B measured 2.641 →
2.657 µs, 1.000× paired, 0/60 ≥1.05×, minimum 0.9925× against A. It was 0.911× against the
strongest experimental control. D also tests queue election beyond T16. Those calls are
outside the public SmallT route.

The isolated 4090 smoke test gave 2.174 → 2.037 µs, 1.099× paired, 150/150 ≥1.05×, minimum
1.0557× against A. This is a kernel-only check outside the product coverage above.

Gemma 4 26B-A4B NVFP4 on a 5090. Sum 30 launches per graph replay. 4/4 graph signatures
reached 1.05× with a median of 1.281×. The lowest ratio of the faster A run to the slower B
run was 1.2118×. The matched groups covered 399/402 candidate replays and 399 belonged to
groups reaching 1.05×. 3 candidate replays at T5 lacked a four-way match.

Unprofiled requests (BAAB) matched 2/2 output hashes and counters. Steady generation per
step measured C1 2.6520 → 2.6525 ms (0.9998×), C4 4.2185 → 4.2025 ms (1.0038×), C8 5.5445 →
5.5230 ms (1.0039×). Prompt ratios were 1.0028×, 1.0019×.

### AB. Qwen4 hyper-connection mix, two fused kernels a mix (`src/ops/qwen4_hc/qwen4_hc.cu`)
- **Regime.** Qwen4-35B-A3B decode and verify, T 1-8 (16), one card (RTX 5090 first). Each of the
  82 sublayers and the head runs an HC mix (`ninferno/ops/qwen4_hc.h`): combine of the previous
  sublayer, grouped RMSNorm of the 4 x 2048 FP32 residual, down 8192 -> 260 (Q8_0 in every UD
  quantization's trunk), SiLU, up 256 -> 8192, sigmoid gate times the norm, mean of the 4 streams.
  No kernel exists for it; the unfused form is 2 linears + 4-6 elementwise launches a mix.
- **Law.** The weight bytes bind: down 260 x 8192 and up 8192 x 256 at 34/32 B a value (Q8_0) are
  2.262 + 2.228 = 4.49 MB a mix, 373 MB for 83 mixes; at the RTX 5090's 1674.5 GB/s read probe
  that is 2.68 us a mix, 0.223 ms a token. Everything else is L2-resident and small: R in and out
  32 KB a column each, the block output 4 KB, gamma 32 KB, the slices' partials 16 KB a column
  at most. Launches: 2 graph nodes a mix (166 a token).
- **Variant.** `down_kernel`: 13 row groups x 16 K slices (208 CTAs), weight loads issued first,
  the entry update and the slice's squares from L2, the per-stream 1/rms applied to the slices'
  partial dots, a last-CTA ticket per row group sums the 16 slices in a fixed order (deterministic)
  and applies SiLU. `up_kernel`: 256 CTAs of 8 channels, a warp a channel's 4 gate rows, the
  gate x norm x stream-mean epilogue. Weights read once for all T columns.
- **Prediction (frozen 04.12 before the first run).** Per mix in an 83-mix graph chain (distinct
  weights): T 1: 4.5-7.0 us (DRAM 2.68 us + two node floors and the ticket's dependent L2 round
  trip); T 8: 5.0-8.0 us. A token's 83 mixes: 0.37-0.58 ms at T 1. Against the unfused form's two
  linear() calls alone (no elementwise kernels): at least 1.3x faster a mix at T 1.
- **Acceptance / refutation (frozen).** Accept if T 1 is inside 7.0 us a mix and T 8 inside
  8.0 us, and the chain beats linear(down) + linear(up) at every T 1-8. Above 9 us at T 1 refutes
  the two-floor reading (find the term with ncu). Byte rule: FP64 oracle conformance
  (`ninferno_qwen4_hc_test`), no exactness against llama.cpp (which quantizes xn to Q8_1).
- **A/B.** Not run yet.
- **Decision.** Open.

- **A/B** (RTX 5090 l5090, `ninferno_qwen4_hc_bench`, 83-mix graph chain, distinct random
  weights, median of 31 replays; f4d9e1104). Q8_0 / Q8_0, us a mix (DRAM bound 2.68):
  T 1 / 2 / 4 / 8 / 16: 7.01 / 7.87 / 9.08 / 11.99 / 25.6. linear(down) + linear(up) alone (no
  elementwise kernels) on the same chain: 7.77 / 7.16 / 7.23 / 7.25. Other formats (T 1 / 8):
  Q8_0 / Q4_K 7.21 / 12.1, Q5_K 9.20 / 13.0, Q6_K 7.43 / 12.8, BF16 7.35 / 11.6.
  - Refuted: T 1 is at the 7.0 bound, T 8 is 50 % over its 8.0, and the chain loses to the two
    linears at T 2-8. ncu (T 1 / 8, cold): down 7.4 / 11.6 us, up 4.0 / 7.9 us. The missing terms:
    (a) the ticket reduction is three dependent memory steps after the dots (part store and
    fence, the atomic, the reducer's L2 reads), about 1.5-2 us at every T; (b) issue latency,
    not bytes, binds the per-column work: 10-12 warps an SM (1664 down warps, 2048 up warps), 23
    cycles an issued instruction, so each column adds ~0.7 us.
  - The first form's column-conditional loads (one L2 round trip a column) and per-column
    5-shuffle sums made it 3.3 us a column (31.7 us a mix at T 8); batching the loads and a
    reduce-scatter brought it to the numbers above.
- **Decision.** Open: kept as the correct form; next, the row group's slices as a thread-block
  cluster reducing through distributed shared memory (sm_90+, the ticket below it), and 4x the up
  kernel's warps (a warp a gate row, the stream sum through shared memory).
- **Round 2 (orchestrator targets, Q8_0 a mix: <= 4.5 us at T 1, <= 6 us at T 8).**
  - Step 1, tensor-core forms (`down_mma_kernel`, `up_mma_kernel`: weight codes as exact BF16
    MMA operands, the activation as hi + lo BF16, the row group's 16 slices reduced through
    distributed shared memory in a 16-CTA cluster on sm_90 on, the ticket below). Process breach:
    run before its prediction was written. Measured (same bench, 5090): T 1 / 2 / 4 / 8 / 16: 6.49 /
    7.23 / 7.50 / 9.03 / 14.86 us a mix. ncu (cold, T 1 / 8): down 6.6 / 9.8 us, up 5.4 / 6.2 us;
    the up kernel issues ~2.6 k instructions a warp at one warp a scheduler (128 CTAs x 4 warps).
  - Step 2 (prediction frozen before its run): decode every weight fragment into its BF16 MMA
    words and scales before the programmatic wait, so only the activation loads, the MMAs and the
    epilogue follow it. Predicted chain: T 1 5.0-5.8 us, T 8 7.0-8.0 us a mix. Accept below 5.8 /
    8.0; above 6.2 at T 1 refutes "decode after the wait is the post-wait cost".
  - Step 2 measured: T 1 / 8 6.86 / 9.15 us a mix: refuted (no gain). The law found instead
    (same bench, one kernel type alone in the chain): up alone 3.41 us at T 1, 1.68 us with every
    instruction after the programmatic wait removed (1.33 us its DRAM bound): the time after the
    wait, serial from kernel to kernel, is the cost, not the weight stream (a bare dependent hop
    is 0.47 us on this card, `hop.cu`). The cluster reduction is worth 1.7-2.0 us (ticket in its
    place: 8.56 / 10.88); triggering after the wait instead of before costs 1.6-1.9 us.
  - Step 3 (prediction frozen before its run): shorten the post-wait path. Each lane reads its own
    B operands from L2 and applies the entry update in registers (no shared staging, no barrier);
    the cluster pushes each partial to its owner rank's shared memory (one cluster barrier, no
    trailing one); the up kernel splits K over 4 warps (512 CTAs, 4x the warps). Predicted chain:
    T 1 5.0-5.8 us, T 8 6.0-7.5 us a mix.
  - Step 3 measured: T 1 / 8 7.80 / 10.48 us a mix: refuted (worse; up alone 3.56, down alone
    4.10 against step 2's 3.41 / 3.70). Truncating the up kernel after the wait: the L2 loads
    alone add 1.05 us at T 1 (the chain then 2.73 us), the MMAs 0.46, the epilogue 0.37: loads
    after the wait run at the loaded latency of a bus the next kernels' weight streams fill.
    Triggering the next launch only after the weights arrived changed nothing (7.77).
  - Step 4 (prediction frozen before its run): step 2's kernels with step 3's push reduction only
    (one cluster barrier, the owner reads its own memory). Predicted T 1 6.0-6.5, T 8 8.3-8.8.
  - Step 4 measured: T 1 / 8 7.21-7.33 / 9.99-10.04 against step 2's 6.94 / 9.08-9.11 re-measured
    beside it: refuted (remote stores before the barrier cost more than remote reads after it).
  - Kept: step 2's form (tensor cores, decode before the wait, the cluster reduction with remote
    reads). T 1 / 2 / 4 / 8 / 16: 6.49-6.94 / 7.30 / 7.60 / 9.1 / 15.4 us a mix: the targets (4.5 /
    6.0) are not met. The binding term is serial latency after each programmatic wait (an L2 load
    of the previous kernel's output at the loaded bus, the MMAs, the reduction, the hop), about
    3.5 us a kernel against a 1.35 us weight stream; the weight bytes are not the bound.
  - Per-width form (fused against linear(down) + linear(up) with the entry/norm, SiLU and gate-mix
    kernels; same chain; `--form`): RTX 5090 fused 6.86 / 7.30 / 7.60 / 9.15 / 15.4 against
    unfused 18.4 / 18.6 / 18.9 / 19.2 / 20.8 at T 1 / 2 / 4 / 8 / 16. Fused at every T <= 16 on
    every class (detail::qwen4_hc_form); sm_89 measured fused and the linears alone only (above).
- **Round 3 (Ampere, sm_86; no programmatic launch, no clusters).** E's nsys on the RTX 3090
  (Qwen4 decode, C 1): down_mma 8.8 us + up_mma 5.9 us a mix against ~4.6 us of bytes.
  RTX 3060 (l3060, 28 SMs, 360 GB/s), same chain bench at e840ea047, Q8_0, us a mix: fused 28.7 /
  28.8 / 29.5 / 37.5 / 60.9 at T 1 / 2 / 4 / 8 / 16; unfused 31.7 / 34.4 / 35.0 / 35.8 / 40.1; the two
  linears alone 18.4 (T 1), 22.5 (T 8). ncu T 1: down 20.3 us (DRAM 41 %, 87 registers: 2 CTAs an
  SM, 144 CTAs in 2.6 waves on 28 SMs), up 14.3 us (55 %, 159 registers, 1.5 waves); stalls on the
  weight loads. Tried: the FFMA kernels (24.0 at T 1, 92.8 at T 8), decoding in the loop when no
  early start hides it, the slice sum as a second small kernel (29.0 against the ticket's 27.5 at
  T 1): no win.
  - Step (prediction frozen before its run): the unfused form with its elementwise kernels spread
    over more CTAs (entry/norm a CTA a stream a column, four channels a thread; gate-mix two
    channels a thread in 128-thread CTAs). Predicted 3060 T 1: 22-24 us a mix (from 31.7).
  - Measured: unfused 25.6 / 30.3 / 29.2 / 30.6 / 36.8 at T 1 / 2 / 4 / 8 / 16 (fused 27.5 / 28.7 /
    30.0 / 36.0 / 61.4): T 1 missed its band (refuted at 25.6); the elementwise kernels still
    cost ~7 us of the form.
  - Step (prediction frozen before its run): compile the tensor-core kernels for 4 down / 8 up
    CTAs an SM below sm_90 (64 registers), so the 3060's 144 down CTAs run in 1.3 waves, not 2.6,
    and up in one. Predicted 3060 fused T 1: 21-24 us, T 8: 28-32 us.
  - Measured: fused 24.24 / 27.67 / 29.48 / 38.33 / 77.4 at T 1 / 2 / 4 / 8 / 16 (ncu T 1: down
    16.7 us, DRAM 51.5 %, occupancy 54.7 %; up 12.5 us, 68 %): T 1 just outside its band (24.24
    against 21-24), T 8 refuted (38.3), T 16 worse (the 16-column kernels spill at 64 registers).
    Kept for the 8-column instantiations only (T 16 back to 61.3). No spills at TB 8 (cuobjdump:
    64 registers, no local memory); ncu T 4 -> T 5 (TB 4 -> 8 kernels): down 19.4-21.4 -> 23.4-27.1
    us, up 13.0 -> 16.3 us: per-column work on 5 CTAs an SM.
  - Per-width table (same chain, both forms, T 1 / 2 / 3 / 4 / 5 / 6 / 8 / 16): fused 24.2 / 27.7 /
    28.1 / 29.5 / 38.5 / 36.2 / 38.3 / 61.3, unfused 25.5 / 30.2 / 30.6 / 30.6 / 31.1 / 31.4 / 32.0 /
    38.9. No early start and more than 2 down CTAs an SM (the 3060): fused to T 4, unfused beyond;
    the 4090 (one down CTA an SM, fused 14.3 against 17.1 for the linears alone at T 8) keeps fused
    to 16, and so does a 3090 by that line (not measured there).
  - Verification (prediction frozen before its run): `--form auto` on the 3060 picks the faster
    form at every width: predicted 24.0-24.5 / 27.5-28.0 / 29.2-29.8 / 31.5-32.5 / 38.5-39.5 at
    T 1 / 2 / 4 / 8 / 16.
  - Verification measured: auto 24.26 / 27.70 / 28.23 / 31.98 / 38.95 (T 5 31.13): in the bands
    except T 4 (28.23, under its band: run-to-run spread). RTX 3060 before -> after, us a mix:
    T 1 28.7 -> 24.3, T 2 28.8 -> 27.7, T 4 29.5 -> 28.2, T 8 37.5 -> 32.0, T 16 60.9 -> 39.0.
  - RTX 3090 (E, same bench at a4b073d39, us a mix, T 1 / 5 / 8 / 16): fused 13.89 / 21.63 /
    21.37 / 31.90, unfused 18.29 / 29.67 / 32.77 / 22.83 (DRAM bound 5.16). The decode in the model
    (nsys, C 1): 13.8 us a mix against 14.7 before. The 16-column fused kernels lose there, so
    without early start the fused form stops at T 8 (T 4 on the 3060 class); the 4090's T 16 (fused
    21.4 against 13.8 for the linears alone) agrees.
- **Round 4 (24.12, one arithmetic at every width; [decision 142](decisions.md)).** The exact mode
  needs a column's bytes from its values alone. `down_wide_kernel`: 17 warps of 16 rows by 32
  columns of one 512-value slice, so a slice's activation is staged once; the quarters' and slices'
  sums keep `down_mma_kernel`'s order. `down_reduce_kernel` adds the slices up and `up_mma_kernel`
  takes 16 warps by 32 columns. Where four times the CTAs still about fit the SMs (`wide_bands`), a
  CTA has a quarter of the rows and four warps a tile, one a quarter of the slice, and the up kernel
  its narrow CTAs of 4 warps. Us a mix, Q8_0, at 32 / 64 / 256 / 1024 columns: RTX 5090 23.2 / 28.8
  / 64.0 / 209 (39.6 / 43.2 without the bands), RTX 4090 26.5 / 34.1 / 81.6 / 291 (46.5 / 52.8); the
  chain through linear() 17.3 / 21.4 / 50.5 / 147 and 19.4 / 26.0 / 62.3 / 231 in the default mode,
  281 and 406 at 1024 in the exact one. ncu of the down tile (RTX 4090, 1024 columns): 0.89
  instructions a clock of 4, 4.2 warps a scheduler, a third of the stalls on L1/L2 loads, a quarter
  on a busy math pipe, tensor pipe 17 %. Tried first: the narrow tiles in passes of 16 columns side
  by side, 514 and 503 us at 1024; one CTA over all sixteen slices, 268 and 350, but 87 and 131 at
  32.

### Bypass the speculative tree join when there is no competing copy

- **Regime.** Speculative verification with one or more draft places and a copy at four or more
  columns. Inspect divergent and matching rows separately, and inspect no-copy, bypass and
  two-column controls.
- **Counted law.** Two 272-entry workspaces hold one chance per branching slot and only one per
  copy-only place. Independent warps choose the two trees when the copy diverges. Earlier work
  always published a choice through shared memory even for a single tree. Let the original warp
  publish its own result immediately when the copy agrees or is absent. Use the same FP32
  products and a half-unit bias on a bounded reciprocal for slot decoding.
- **Prediction.** Expect 15 to 35% less full tree time on copies and neutral or faster no-copy
  cases. Include one-draft sequential joins and both clipped and full budgets.
- **Check.** Compare all ids, positions and counters against the current kernel and the FP64
  oracle on all non-ambiguous rows. Include tied, invalid and clipped distributions. Require
  exact results and a conservative gain of 5% across the primary grid on at least two GPUs.
  Reject repeatable control regressions above 2% in the aggregate. Report slower cells and
  controls separately.
- **Measured.** Confirmation on 4 GPUs gave 9.137 to 6.911 us, 1.322x paired and 1.318x
  against the faster stock repeat. 2208/3008 primary cells reached 1.05x, 409 were slower. The
  lowest primary ratio was 0.944x on RTX 3060 at `1_8_4_1_4`. Other confirmation groups
  include bypass 1.003x paired and 0.992x strict (53/80 slower, minimum 0.907x), other 1.009x
  paired and 1.004x strict (722/1376 slower, minimum 0.915x), small 1.001x paired and 0.995x
  strict (216/320 slower, minimum 0.915x).

### Specialize row transitions inside a Gemma 4 gate warp

S3 streams 352 packets of 32 hidden values per warp. A packet
index divided by 88 determines one of four accumulators. Only
three of eleven warp loads cross a row boundary, at lanes 24, 16
and 8. The other eight have a uniform destination. Build those
bounds into the unrolled loop. Resolve the 88-packet modulo by
one conditional subtraction on the crossing steps. Use the same
geometry when requesting the adjacent E4M3 scale pair.

Preserve each lane's addition sequence including the final add
of positive zero after the last nonzero contribution whenever its
row ends early. Do not remove the warp sum or change the gelu
epilogue. Compare an address-only arm and an accumulator-only
arm with both together. Separately test making the inactive
ordering explicit in a fixed three-contribution row traversal.
No approximation or producer/consumer layout change.

The T8 NVFP4 graph paid 2222 µs across 30 S3 calls on SM120.
Predict 5–12% on repeated experts and less with disjoint weights.
Treat both SM120 boards as required for adoption. Compare all
activation words with the unmodified S3 for repeated, mixed and
disjoint experts at T2–16, forced widths, prefetch on and off as
in production. Require the exact choice to survive a real graph.

### Read each two-bit K-quant embedding plane once across four stripes

- **Regime.** Q2_K and Q3_K prefill with at least 1048576 outputs, 2048 to 6144 features.
  Measure short and misaligned controls separately.
- **Counted law.** Both codecs place two-bit fields from four length-32 stripes in each byte.
  Decode an aligned 32-bit word per lane as four 8-byte writes. Q3_K adds one word of sign bits.
  Use compile-time stripe ids instead of per-element dynamic shifts and extract each scale only
  once per quartet. Retain at least 1024 64-thread CTAs or 2048 32-thread CTAs.
- **Prediction.** Expect 15 to 45% less full gather time on both formats. Compare 32- and
  64-thread schedules and choose before confirmation.
- **Check.** Exercise the packed launcher and independently reconstructed host codes and signs.
  Check all BF16 outputs against the original and the CPU. Include repeated ids, offset outputs
  and short prompts. Require exact results and a conservative gain of 5% across the primary grid
  on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate. Report
  slower cells and controls separately.
- **Measured.** Confirmation on 4 GPUs gave 12.302 to 7.418 us, 1.659x paired and 1.644x
  against the faster stock repeat. 399/400 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.044x on RTX 4090 at `2048_0_512_1_16`. Other confirmation groups
  include offset 1.000x paired and 0.992x strict (70/80 slower, minimum 0.947x), short 1.000x
  paired and 0.989x strict (585/720 slower, minimum 0.904x).

### Decode a packed gate word once for two tokens

Within S3 all tokens in a CTA use the same eleven E2M1 chunks.
The block stages two tokens at a time but decodes each chunk
independently for each token. Test folding the item loop into
the chunk dot for complete pairs. Decode eight weights, run the
unchanged eight-value inner product on each staged token, and
discard the weights. Keep the scalar path for the last singleton
so it never reads the second shared tile. Preserve the FP32
addition order within each lane, between lanes and in GeGLU.
Keep the opaque register barrier before each packed decode so the
external loop never carries widened E2M1 weights.

Compare the pair loop alone, its combination with static row
transitions and an unconditional two-token variant that aliases
item zero when the second token is missing. Expect a 5–15% gain
on repeated experts and possible regressions on disjoint tokens
from instruction-cache footprint or register spills. Reject
regressions on mixed or disjoint rows. Inspect ptxas and verify
all activation words and guards on both SM120 boards.

### Double-buffer partitioned DSA score CTAs in the resident two-wave band

- **Regime.** DSA BF16 score, H4/H8 narrow panels using eight pages with more than one and up to two CTAs per SM. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/dsa/dsa.cu at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The unguarded double buffer cost a third CTA of residency. Keep the
  full-page staging only when two buffers still admit the entire grid
  in two CTAs per SM. For no more than one CTA per SM the separate
  shorter-grid experiment was faster. Neither relies on the other.
- **Prediction.** 0.55 to 0.88 of current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 396 target cases, median stage time moved from
  25.9840 to 17.8133 us. The geometric mean paired speedup was 1.517x.
  The confirmation ranged from 1.453x to 1.685x per GPU.
  393 cases cleared 1.05x, 3 lost and the weakest reached 0.988x.
  Both arms passed the independent reference and byte checks.

### Keep the S3 working set in registers with two resident blocks

The SM120a compiler spills 36 bytes each way per lane with the
original three-CTA bound. The fixed scale addressing cuts that
to 28 bytes. Pair decode spills at least 68 bytes of stores and
136 bytes of loads. Compare allowing two resident CTAs, then
partition staging into two sets of four warps so the front half
of shared memory holds one token only. The latter is a separate
experiment if register pressure remains the limiting resource.

Use the same 32 controls and 28 timed probes across repeated,
mixed, disjoint and 16-way pools. Test three-CTA and two-CTA
bounds for the original, row-only, address pair, and decoded
pair variants. Inspect registers, spills and occupancy before
recommending any version. Expect 5–10% for repeated pairs,
with a possible loss to exposed DRAM latency when experts are
mostly singletons.

#### Measurement and limits

Allow two resident 256-thread blocks and simplify the unrolled row transitions in
small_t_gate_up_kernel. One lane carries eleven packed code words across the token loop. On
SM120a, ptxas moved from 80 registers with 36 bytes each of spill stores and loads to 123
registers with no spills. Shared storage stays at 25,600 bytes. This trades a third resident
CTA for more registers per lane.

Direct comparison with 2206ee76a at T2–16 on both SM120 GPUs. 92.513 → 82.797 µs, 1.069×
paired, 158/240 ≥1.05×, minimum 0.9996×. With the PDL attribute on, 89.645 → 82.667 µs,
1.068× paired, 76/120 ≥1.05×, minimum 0.9996×. The forced calls at T1 and above T16 gave
188.536 → 178.755 µs, 1.081× paired, 36/48 ≥1.05×, minimum 1.0224×.

C changes only the block bound. It measured 92.513 → 83.412 µs, 1.061× paired, 148/240
≥1.05×, minimum 1.0079×. D uses the new geometry with the original bound and measured 92.513
→ 88.537 µs, 1.037× paired, 42/240 ≥1.05×, minimum 1.0088×. Most of the gain comes from
eliminating spills. The geometry was worth 1.008× over the best control and does not qualify
as a second optimization.

Against the fastest of A, C and D per case, 83.412 → 82.797 µs, 1.008× paired, 0/240 ≥1.05×,
minimum 0.9713×. This includes the two partial implementations in the same experiment. 13
cases fell below parity against these controls.

Decoding each E2M1 word once for two tokens looked useful when experts repeated. With three
resident blocks the pair implementation reached 0.981× overall and the worst case reached
0.8433×. Even after relaxing that bound the paired implementation with fixed scale
addressing gave 1.012×, minimum 0.8845×. Disjoint rows lost too much. Keep the original
one-token decode.

Gemma 4 26B-A4B NVFP4 on a 5090. Sum 30 launches per graph replay. 4/4 graph signatures
reached 1.05× with a median of 1.113×. The lowest ratio of the faster A run to the slower B
run was 1.0800×. The matched groups covered 398/401 candidate replays and 398 belonged to
groups reaching 1.05×. 3 candidate replays at T5 lacked a four-way match.

Unprofiled requests (ABBA) matched 2/2 output hashes and counters. Steady generation per
step measured C1 2.6520 → 2.6520 ms (1.0000×), C4 4.2175 → 4.0510 ms (1.0411×), C8 5.5360 →
5.2820 ms (1.0481×). Prompt ratios were 1.0026×, 1.0000×.

### Shorten medium QSA panels on grids resident in two CTAs per SM

- **Regime.** Qwen4 score tiles of 9–12 rows with no more than two initial 64-pool blocks per SM. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/qwen4_qsa/index.cu at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The unbounded variant lost as much as 10% at partially occupied
  later waves. The wide kernel needs 48 KiB per CTA. Shorten it to
  twelve rows only when the initial grid needs no more than two CTAs
  per SM and no repeated key steps. Saving two MMA fragments per
  panel then shortens the critical path.
- **Prediction.** 0.75 to 0.94 of current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 672 target cases, median stage time moved from
  4.0277 to 3.7675 us. The geometric mean paired speedup was 1.066x.
  The confirmation ranged from 1.052x to 1.081x per GPU.
  518 cases cleared 1.05x, 3 lost and the weakest reached 0.985x.
  Both arms passed the independent reference and byte checks.

### AC. Qwen4 QSA union-sparse attention (agent C, feat/qwen4-c)
- Regime: Qwen4-35B-A3B attention layers (D256, 16/2), decode and verify, T 1..16, B 1..8, contexts
  above 2051 keys, BF16 / FP8 / INT8 paged KV; first boards RTX 4070 Ti (sm_89).
- Law: the dense causal kernel is DRAM-bound on the KV it reads: N x 2 heads x 1 KB (BF16) per
  sequence and layer, 8 / 16 / 64 MB at 4K / 8K / 32K. QSA attends at most 2051 keys a row, so the
  bytes it must read are the union U of the rows' selected 4-key blocks, U x 8 KB, plus the
  indexer's pooled keys (N / 4 x 256 B) and launch latency of its stages (prepare, score, select,
  append, attention, merge: 6 nodes).
- Variant: `src/ops/qwen4_qsa/sparse_attention.cu`: one CTA per (KV head, split, sequence) over a
  contiguous run of the union list, 32 keys a tile, per-block row masks, BF16 MMA; split-K merge.
- Prediction (frozen 2026-12-04, RTX 4070 Ti, 504 GB/s, B = 1): sparse attention alone
  U x 8 KB / ~450 GB/s + ~5 us (append, merge): T 1 ~ 14 us at every context above 4K; the
  indexer stages ~10-20 us (score reads 0.26 / 0.5 / 2.1 MB, select is latency-bound). Dense: 20-25 /
  38-45 / 140-160 us. QSA total against dense: 4K about even (T 1), 8K 1.3-2x, 32K 3-5x; at T 8
  the union of correlated rows is 1.5-3 rows' worth, so 32K stays above 2x and 4K may lose.
- Acceptance: QSA total below dense at 8K and 32K for T 1 and T 8; at 4K report as measured.
- Measured (2026-12-04, RTX 4070 Ti, B = 1, cold L2, graph timing; QSA chain / dense, us): 4K
  42.0 / 34.7 (T 1), 49.6 / 45.5 (T 8); 8K 41.5 / 59.3, 51.2 / 69.1; 32K 49.8 / 206.7, 65.3 /
  217.4. FP8 KV 32K: 53 / 119, 71 / 135. Accepted at 8K and 32K (1.4x and 4.1x at T 1); 4K loses
  by ~7 us: the chain is latency-bound (prepare, score, select and the attention's append, main
  and merge each ~5-8 us), as predicted "4K may lose". Dense was ~1.4x slower than predicted at
  32K (cold L2), QSA ~1.5x slower (select latency).

### Read packed BF16 pairs in the top-16 stripe search

- **Regime.** DFlash2 proposal logits, at most 32 columns and a vocabulary of 131072 to 262144.
- **Counted law.** A stripe on each lane advances by 512 words. Group two adjacent rows into one
  word and keep the two highest scores with the row within the stripe. The second-best
  certificate still detects every stripe needing a rescan. Halve load and loop instructions.
- **Prediction.** Expect 8 to 25% below the current top-16 kernel for aligned columns. The
  rescan cost can dominate colliding maxima.
- **Check.** Compare ids and original BF16 values with a full host order including NaN, signed
  zero, repeated scores, strided collisions and odd tails. Benchmark natural and colliding
  stripes separately. Require exact results and at least 5% paired speedup on multiple GPUs in
  the stated regime. Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 47.662 to 35.452 us, 1.345x paired and 1.341x
  against the faster stock repeat. 98/100 primary cells reached 1.05x, 2 were slower. The
  lowest primary ratio was 0.949x on RTX 5090 at `131072_131072_4_0_0`. Other confirmation
  groups include collision 1.322x (0/100 slower, minimum 1.209x).

### Issue aligned BF16 key and value packets before projected prefix rotation

- **Regime.** DFlash D64 and D128 BF16 projected prefixes, standalone and grouped on flat rings or pages. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/kv_cache/append/projected_prefix.cuh at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The first early-store version left the key loads after the stores.
  The projected slices and strides have 16-byte alignment. Load
  consecutive pairs of both operands together, keep bias loads
  scalar, and write values while the phase and normalized keys are
  still independent. Keep the key sum in original feature order.
- **Prediction.** 0.72 to 0.94 of current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 2240 target cases, median stage time moved from
  1.9873 to 1.8157 us. The geometric mean paired speedup was 1.094x.
  The confirmation ranged from 1.074x to 1.104x per GPU.
  1872 cases cleared 1.05x, 19 lost and the weakest reached 0.957x.
  Both arms passed the independent reference and byte checks.

### Distribute the return projection reduction and store adjacent BF16 pairs

On recent E2B and E4B profiles the PLE return projection with K256 costs 71–261 µs
per replay. A single token tile uses w1x8 or w1x4. Assisted rows also use w2x2 with
one or two token tiles. There are exactly eight 32-element K steps per output tile.
For w1x8 a warp has only one MMA step and the final warp still reduces 7×4 floats
per lane. Does moving each eight-row output half to its own reducing warp pay?
Pass two float2 terms through shared memory per lane, preserving warp order.
Exchange partner rows with one xor shuffle before storing each contiguous BF16 pair.
Test this against a float4 one-warp control, split reduction without shuffle, and
the real selected unclustered BF16 register-MMA Store. Keep the final round in BF16.
The gate fusion is separate and there is no activation or other post-operation here.
No change to the sliced-K source of #1888 or to the embedding lookup of #1980.

Expect 5–20% over the current call at T1–8 and up to 10% for assisted rows. Separating
the halves may lose to vector partials when the shuffle and additional writers cost
more than they save. Require exact agreement at every width, including tail tokens,
and a separate comparison against the full Store menu before proposing a change.

### Validation of the split reduction on the K256 BF16 return projection

The first five-card screen favoured a pair of reducing warps with two adjacent
token partials per lane. Exchanging partner rows with a shuffle before storing
them together gave no consistent gain and is dropped. Freeze the two-reducer
scheme across all four observed unclustered schedules. Compare against all 18
or 20 available register-MMA BF16 Store schedules at the actual model widths.
The 8-, 4- and 2-way partial sums are compared separately and never exchanged
as a selector shortcut. Expect >10% versus a matching schedule when the grid
fits in cache. Watch for bandwidth limits with many independent weight sets.

### Bound single-row-tile returns by their token span

The generic target uses relocatable code for BF16 Store. The first six boards
in the corrected comparison lost 16 paired cells in the 1- and 24-set sweep.
Fifteen of the sixteen used w1x4, all across multiple eight-token tiles. The
first schedule wave may issue 160 blocks for a 2560-row projection even with
one token. A single 16-row CTA requests its whole K256 partition for only eight
tokens. For another eight tokens the next CTA reads it again. The split reducer
has no cross-CTA reuse. At 32 rows per CTA the same projection uses 80 blocks
per token tile and w2x2 can also use two tiles in a block.

Keep the one-row-tile schedules only on a single token tile. No schedule is
substituted, no data is collected at runtime and there is no board test. Keep
the measured multi-row schedules unchanged. Expect no loss of coverage on
the existing E2B and E4B profiles. Report the full rejected grid and remaining
misses. Require direct boundary tests and the same output checks as before.

**Result against 2206ee76a.** Keep two reducing warps per row tile. Drop the shuffle that
combines adjacent output rows. Keep the selected warp split, N tile count, MMA step order,
BF16 rounding and original fallback. Store a pair of adjacent token partials for each
eight-row half. This leaves both reducers busy and halves the number of additions per reducing
lane.

Matched Gemma 4 graph groups with the final guard gave 149.521 → 133.039 µs, 1.166× median
group ratio, 40/40 ≥1.05×, minimum 1.0522×. In the initial screen before the host guard,
209.793 → 187.226 µs, 1.113× median group ratio, 29/30 ≥1.05×, minimum 0.9960×. 0 matched
groups took an unchanged projection. 26 entries failed the four-way match. In the guarded
comparison, across the two candidate runs, 4051/4051 identifiable replays (100.0%) took the
new kernel. The four-way match retained 4018/4051 replays, including 4018 changed ones. Of
these, 4018/4018 (100.0%) belonged to groups reaching 1.05×. 28 request checks had identical
output hashes and non-timing counters across all four runs. C1/4/8 wall-time ratios span
0.9973–1.0143×. No whole-request speedup claim.

On 8 GPUs with PDL disabled, 16 mirrored rounds and 1 or 24 weight sets, forcing all four
schedules and all shapes gave 2.907 → 2.302 µs, 1.235× paired, 2137/2176 ≥1.05×, minimum
0.8028×. The one-row-tile schedules now stop at eight tokens because additional CTAs repeat
the same weight reads. Filtering by this span leaves 2.708 → 2.080 µs, 1.251× paired,
1518/1536 ≥1.05×, minimum 0.9629×. This rescores the same sweep used to choose the bound.
Device kernels are unchanged. Each observed split in the real traces met the bound. Take only
timed rows matching the observed GPU, width, token count and schedule. Against the same split
and tile count, 2.582 → 2.107 µs, 1.218× paired, 44/44 ≥1.05×, minimum 1.0615×. Against the
fastest schedule with the same K partition, 44/44 ≥1.05×, median 1.215×, minimum 1.0636×.
Against the fastest BF16 RMMA Store schedule including other orders, 44/44 ≥1.05×, median
1.205×, minimum 1.0558×. The separate 160-set stress test on those routes gave 4.224 → 3.803
µs, 1.118× paired, 16/16 ≥1.05×, minimum 1.0537×. Other schedules and unobserved hardware can
differ.

All timed cases and 288 edge cases per GPU passed the byte checks. In the harness, BF16 Store
uses relocatable code on generic targets and whole-program compilation on 120a. The new TU
uses the existing non-RDC archive, preserving all device-link groups. PDL reads only immutable
weights before the wait.

### Keep a G32 expert activation in a lane group

- **Regime.** MoE prefill, contiguous W4A8 activation packs beyond the two short
  waves of warp_pack. Current non-short row task gives one thread four 16-byte requests at a
  64-byte stride. Each spans 32 sectors a warp, twice the packed request count. A single thread
  scans 32 magnitudes and sums 32 quantized values before publishing one scale.
- **Prediction.** Split each G32 block over four or eight adjacent lanes. A lane reads one
  aligned packet, two or three exchanges broadcast the peak, and packed signed dot products add
  four codes together. Expect at least 15% for 128 to 1,024 token Qwen/Gemma activations and
  at least 10% at 2,048 and 4,096.
  The production launch is unchanged at short sizes and on padded rows.
- **Acceptance.** Compare against stock, the one-warp pack and the one-thread pack. Require a
  geometric mean speedup of 1.05 or more against the fastest control on at least two GPUs for
  each retained format. Check every code, scale and sum, boundaries and nonfinite inputs,
  plus an independent host reference on finite rows. Report regressions and repeat with a
  separate seed. Timing claims apply to the preparation alone.

- **Revised plan.** The 4- and 8-lane packs failed against the fastest alternative. Separate
  instruction count from memory coalescing. Keep one or two lanes per group and replace four
  scalar shift/add chains with three byte permutations and one signed DP4A. For finite products
  adding 1.5 times 2^23 with an explicit nearest rounding gives the original low bytes. Keep
  exceptional products on the original convert and clamp. Test a direct integer conversion
  and a four-lane version as controls. Expect at least 10% at 2,048 and 2,816 while resident.
  Compare stock, stock repeat, independent warp and independent serial flat pack as above.

- **Regime after screening.** The two-lane direct integer path was the best variant.
  It lost on small packs and tied the baseline once streaming. Keep the current path unless
  a pack has enough work for 2,048 threads per SM and the input, codes, sums and scales fit
  in the L2 size of the device. Retain the original integer conversion on every lane.
  Check the same grid, extra shapes around both boundaries and a fresh seed. Expect 10% or
  more for selected cells. Include the CPU oracle and report all controls.
- **Measured.** Final operator comparison across 4 boards in the selected regime,
  1.303x, 146/154 at 1.05x or better, 0 below 1.0x, minimum 1.000x. The weakest cell was RTX 5080 INT K=2816, rows=1024.

### Prepare QSA rotary pairs and row sums in their owning warp

- **Regime.** QSA index preparation. In the local graph traces the
  long-prompt Qwen4 35B decode graph on RTX 5090 has eleven prepares
  taking 26.4 us per replay. The recorded launch for width four has
  six blocks, one per query row and two for completed pools. Short
  calls, tail-only updates and three-axis rotation all remain valid.
- **Law.** With 128 thread blocks each head has four 32-lane sums.
  The current code publishes 16 such sums through shared memory,
  then four 32-value high rotary halves. This costs two barriers.
  A warp owning one head can perform all four independent reductions
  at the same offsets in registers and add their results left to right.
  Each lane already holds both rotary coordinates. A completed pool can
  also use one warp, at the cost of 16 BF16 inputs per lane and more
  loads in flight. Per-head rotation repeats the phase four times.
  Measure the actual balance with an independent phase warp as control.
- **Forecast.** B changes the query owner only. C changes both paths.
  D issues one warp per CTA to place the heads on independent SMs.
  E overlaps the unmodified query reductions with a dedicated phase
  warp. F uses head warps with a separate phase warp and one barrier.
  Expect 5–20% at small batches if the removed barriers dominate. In
  long prompts redundant phase evaluations and the smaller CTAs could
  erase the gain. This differs from #1896, which moved the existing
  phase ahead of normalization without changing head ownership.
- **Acceptance.** Compare all query and pooled cache bytes with master
  on fragmented cache tables, every starting rank modulo four, query
  and pool-only calls, padded sequences, axes one and three and various
  batches. Require at least 1.05x on several cards and no systematic
  loss over 1% in the retained regime. No phase approximations, cache
  format, workspace change or summation reorder.
- **Second pass, before timing.** The sm75 prepare screen hit a BF16
  high rotary coordinate difference in C at byte 4446. PTX shows that
  nvcc fused different products for the upper coordinate between the
  shared and register paths. Pin that fused operation for the new path
  only. Quarantine any arm with differing bytes and discard all timing
  records of that arm, even those before a mismatch.

- **Failed approaches.** The extra phase warp in F cost a wave at
  252–256 query items on RTX 3060. Four query warps in G solved that
  case only partly. On RTX 3090 at 656 rows G took 3.733 us against
  3.541 us. Packing four pools in a CTA lost at B8 T63 on RTX 4090,
  2.411 us against 2.261 us. P put one pool per CTA before the query
  CTAs. A call of W columns with L keys cached completes at most
  floor(((L mod 4) + W) / 4) ≤ ceil(W / 4) pools. Thus T4 needs one
  such CTA per batch row, previously two. With joint calls limited to
  the sparse width (16) and arbitrary B, P still lost at B32 T15 on
  RTX 3060, B64 T8 on RTX 4070 Ti and B128 T16 on RTX 5090. The issue
  is total block count. In joint calls, each full-sized pool block
  retires three warps early.
- **W forecast before timing.** Use P's warp ownership when the joint
  grid fits in half the device thread budget, reserving headroom for
  register pressure and overlapping work. Larger grids keep the
  original balanced launch. Pool-only launches use one warp at all
  widths. Predict 5–15% on small grids, no systematic change above
  the cutoff. Keep the byte and speed checks and add shapes on both
  sides of that cutoff at batches 1, 2, 4, 8, 16 and 32.

**W results against 2206ee76a.** Rebuild both index.cu translation
units and call the public prepare operation. Compare every query
and pooled cache byte before timing. Include 1024 untimed inputs
per device with widths 1–64, all four tail lengths, zero live rows,
one and three axes, shuffled pages and both query and pool-only
requests. The timed sweep includes batches up to 256 and positions
up to 123456 plus batch offsets. Record 24 alternating ABBA/BAAB
rounds, 48 calls per graph, up to 24 different input sets, seed
59111. For each shape divide A's sum of both legs by B's and take
the median over rounds. The counts use unrounded ratios. Loss
means B takes over 1% longer. Times in us are medians of individual
shape medians, so their ratio can differ from the paired speedup.

| Device | Changed, ≥1.05x | Median | Min | Losses | Unchanged, ≥1.05x | Median | Min | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2080 Ti | 186/221 | 1.089x | 0.999x | 0 | 0/124 | 1.001x | 0.965x | 14 |
| 3060 | 208/218 | 1.096x | 1.011x | 0 | 0/127 | 1.000x | 0.997x | 0 |
| 3090 | 197/244 | 1.077x | 1.000x | 0 | 0/101 | 1.000x | 0.996x | 0 |
| 4060 Ti | 185/222 | 1.083x | 0.987x | 1 | 0/123 | 1.000x | 0.995x | 0 |
| 4070 Ti | 219/242 | 1.093x | 1.029x | 0 | 0/103 | 1.000x | 0.995x | 0 |
| 4070 Ti Super | 237/244 | 1.101x | 1.030x | 0 | 0/101 | 1.000x | 0.998x | 0 |
| 4090 | 252/263 | 1.097x | 1.022x | 0 | 0/82 | 1.000x | 0.996x | 0 |
| 5070 Ti | 208/244 | 1.110x | 1.026x | 0 | 0/101 | 1.000x | 0.992x | 0 |
| 5090 | 223/263 | 1.109x | 1.000x | 0 | 0/82 | 1.000x | 0.997x | 0 |
| Quadro GV100 | 248/265 | 1.104x | 0.996x | 0 | 0/80 | 1.000x | 0.991x | 0 |
| All | 2163/2426 | 1.095x | 0.987x | 1 | 0/1024 | 1.000x | 0.965x | 14 |

The changed path measured 1.995 to 1.792 us. Its slowest ratio was
0.9870x on 4060 Ti, B8 T4. The full sweep, controls included,
had 2163/3450 at 1.05x, median 1.072x, minimum 0.965x. The worst unchanged
ratio was 0.9654x on 2080 Ti at B1 T545. On CUDA 13.2 the
retained kernel's encoded instructions matched master in sm75, sm86,
sm89 and sm120a builds. The new kernel also matched P's instructions
in all four builds. At sm86 both use 35 registers. Static shared memory
fell from 720 to 256 bytes. The warp version has a 32-byte stack frame
for the library's large-angle path and no spill traffic reported by ptxas.

**Recorded Qwen4 35B-A3B UD-IQ1_S.** Capture query and key inputs,
norms, positions, completed pool outputs and tail keys in two single
requests on RTX 3060. Reconstruct the cache page bindings and replay
the isolated operation. Eight single-token groups, five width-four
groups (one to eleven layers), first positions 181–190 and 3019–3025.
Use four separate allocations per layer, two cycles and 24 paired
rounds. Every A and B output matched the recorded bytes.

| Device | A us | W us | ≥1.05x | Median | Min | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2080 Ti | 3.265 | 3.055 | 13/13 | 1.088x | 1.063x | 0 |
| 3060 | 2.432 | 2.228 | 13/13 | 1.086x | 1.073x | 0 |
| 3090 | 2.624 | 2.432 | 13/13 | 1.079x | 1.062x | 0 |
| 4060 Ti | 1.984 | 1.792 | 8/13 | 1.072x | 1.030x | 0 |
| 4070 Ti | 1.920 | 1.792 | 13/13 | 1.071x | 1.071x | 0 |
| 4070 Ti Super | 1.975 | 1.856 | 11/13 | 1.067x | 1.034x | 0 |
| 4090 | 2.103 | 1.920 | 13/13 | 1.093x | 1.061x | 0 |
| 5070 Ti | 1.792 | 1.587 | 8/13 | 1.100x | 1.000x | 0 |
| 5090 | 1.785 | 1.642 | 13/13 | 1.082x | 1.062x | 0 |
| Quadro GV100 | 3.828 | 3.648 | 10/13 | 1.118x | 1.044x | 0 |
| All | 2.024 | 1.880 | 115/130 | 1.079x | 1.000x | 0 |

The recorded median was within the forecast. At width one,
79/80 at 1.05x, median 1.086x, minimum 1.046x. At width four,
36/50 at 1.05x, median 1.070x, minimum 1.000x. The smallest
recorded gain was on 5070 Ti, width 4 at position 3019.
These measurements cover only the prepare kernel in CUDA graphs.
They exclude host dispatch time, overlap and request throughput.

### Plan independent expert copies directly in expert order

- **Regime.** Offloaded MoE when cache admission and CPU splitting are
  inactive, without file fetches or carried prestage slots. The general
  one-CTA planner builds and scans a compact list, ranks each active
  miss by its assignment count and expert ID, then flattens the planes.
- **Prediction.** Give each expert a key of its count and inverse ID.
  This removes list compaction, tie branches, a second lookup of the
  expert and the flattened plane division. For up to 32 assignments also
  compare grouping IDs with MATCH and ranking the warp's leaders. Expect
  25–50% less time per plan on dense calls, 10–30% on small batches.
- **Acceptance.** At least 5% faster across two GPU families and a
  separate seed. Verify the whole writable plan, tables and counters
  against an independent CPU priority sort, including short capacity,
  ties, repeats and empty caches. Include losses and unsupported cases.
- **Follow-up.** A full expert-space rank walk regressed badly on sparse
  requests. Compact active expert keys by warp before ranking, with one
  atomic range reservation per warp. Expect work proportional to active
  experts even on skewed prompts. Time hot subsets, many repeated IDs,
  held-only and mixed cache states including narrowly underfilled CTAs.
- **Second follow-up.** The compact-key trial improved dense work yet could
  still regress with very few distinct experts. Keep the existing prefix
  scan to measure the true number of active experts on device, and enable
  direct publication only from 64 active experts. Screen the rank independently.
  The rank keeps the original unbounded integer counts. Each 16-expert
  tile fully before a tie uses >=, each later tile uses >. Only the tile
  containing the expert needs the tie comparator. Expect 10–20% gains
  from each stage separately on dense data and 25–45% combined.
- **Final fusion.** The two components separately regressed at 64 active
  experts. Reuse the stock prefix scan, then rank and publish a complete
  expert immediately in the same lane when at least half the CTA is
  active. Compare against the original planner on both sides of 128
  distinct experts and heavily skewed calls. Keep the existing consumer.
- **Confirmation.** Change the expert sets, vary slot counts and seed,
  compare complete and sparse planes, include 127, 128 and 129 distinct
  experts and calls with a single miss window. Check large and small
  active sets with stats on and off.
- **Measured.** Final operator comparison across 3 boards in the selected regime,
  1.435x, 2285/2328 at 1.05x or better, 0 below 1.0x, minimum 1.007x. The weakest cell was RTX 4060 Ti stage6h0d4a128s128 K=512, rows=4096.

### Fused BF16 GDN control, independent norm packets and warp partials

Forecast on 2206ee76a before code. The registered 5120 / 48 launch reached 1.63% of a 4090
profile in 48 layers. Four existing thread and token tile shapes cover 1–42 columns. Preserve
each thread's input order, warp tree, final sum order, epilogue arithmetic and output layout.
Keep gate and normalized output overlapping as in #1935. No change to operation selection.

* The warp partial records are float4. Eight warps make successive tokens alias shared banks
  during the final sum. Place tokens beside one another inside each warp instead. Expect a small
  1–4% gain by itself, measurable on the four-column tile.
* The normalized output currently assigns all tile tokens to each lane of a 14-vector head
  slice. Use full contiguous warps over the 640 packets of one column. Distribute whole packets
  across head CTAs and token columns. A warp with one assigned column can reuse its CTA's sum
  by broadcast from shared memory, without a lane shuffle or a partial vector. Alternatively keep
  several tokens per packet in the first 20 CTAs and pipeline loads ahead of the barrier. A third
  option spreads the 14-packet slice over two tokens at once. Expect 5–15%, sensitive to register
  usage and the number of scheduling waves.
* Separately share normalized inputs between two independent control heads. Both dots still reduce
  in their original order. Expect 5–20% where a grid spans multiple waves, a risk for short
  decodes. Check exact normalized BF16, both FP32 outputs, odd tile tails, guards and extrema.
* Compare to all existing numerically identical tile widths at the selected thread count.
  Thread counts differ in arithmetic, so keep each registered thread count. Profile multiple
  layer working sets alongside a single hot layer.

Follow-up forecast before a second bench. H, the two-head version, was the most promising in
the first six boards. However the four-token original can already beat the two-token original
at 15–28 columns with identical arithmetic. Include all baseline tile widths one through four.
Try H at two, three and four columns, folding the two gate warps into one with adjacent lanes,
and varying the register budget for two-resident 512-thread CTAs or three 256-thread CTAs.
Expect 5–15% over the best re-tiled original for large calls. Reject any launch losing to the
production choice. Look for an occupancy or input-traffic explanation before dispatch changes.

- **Observed against 2206ee76a.** Two-head input reuse alone
  could lose to a re-tiled original. The final CTA uses one shared
  gate warp and leaves room for two 512-thread or three 256-thread
  CTAs. The launch keeps the original one-head calls for T1–4.
  On 10 GPUs the paired kernel reached 1.05× in 752/760
  direct-object cases at T5–42, median 1.254×. Minimum
  1.0288×. T15–42 gave 560/560. Every case matched BF16 h
  and both FP32 outputs byte for byte. Hot and rotating sets of
  24 layers, 22 mirrored rounds. Control median 1.000×.
- **Harder control.** The exploratory prototype passed 1.05×
  in 414/430 cases against the best original width 1–4
  per shape and device with the same reduction tree. Its worst
  case was 0.9259× against the unpublished three-token
  tile on Quadro GV100 at T15. No per-device dispatch.
- **Profile.** Qwen3.8 27B NVFP4 on a 4090 in B/A/A/B order.
  Five matching graph groups with 48 calls each improved
  1.090–1.343×. Excluded two unmatched graph groups.
- **Layer replay.** T16/24/28/30/32, three captured layers per
  width on 9 devices. Baseline, candidate and engine outputs
  matched byte for byte. 45/45 reached 1.05×, paired median
  1.296×, minimum 1.0513×. Whole-request ratios on the
  4090 ranged from 0.9989× to 1.0022×.

### AD. The Qwen4 PLE / engram kernels (`src/ops/qwen4_ple/qwen4_ple.cu`)
- **Regime.** Qwen4-35B-A3B (GGUF `qwen4exp`) layer 1, T 1-8 a stream (decode and verify), plus
  prefill chunks. The ops have no counterpart in another family: the n-gram hash and the gather
  of 16 rows of a 160M-row engram table (`qwen4_ple_embed` / `_rows` / `_gather`), the gate,
  norms, dilated causal conv and residual add (`qwen4_ple_post`), and a round's commit
  (`qwen4_ple_commit`). The two projections (`ple_key` 8192 x 2048, `ple_value` 2048 x 2048,
  BF16, 42 MB a step) are `ops::linear` calls and are not part of this entry.
- **Budget, stated before the code** (bytes a call at T = 1 / T = 8, one sequence):
  - embed: 16 rows x 72 B (IQ4_NL) = 1.2 / 9.2 KB of table reads, 4 / 32 KB written; one node.
    The table is 11.5 GB, so it lives in mapped pinned host memory (`materializer.cpp` maps it
    with `cudaHostGetDevicePointer`), and the time is the PCIe round-trip latency, not bytes.
  - post: weights 3 x 32 KB of norms + 128 KB of conv taps; key 16 KB, value 4 KB, residual 32 KB
    in and 32 KB out per column; state 288 KB read and 288 KB written (the 9 x 8192 FP32 shift).
    About 0.9 / 1.5 MB, or 1.0 / 1.6 us of DRAM at 936 GB/s. One cooperative node (one grid
    barrier between the gate's partial sums and the elementwise conv).
  - commit (speculative rounds only): at most 9 rows of `u` + 288 KB of state in and out; one node.
- **Law.** Each kernel reads well under the bytes a microsecond of DRAM moves, so the floor is one
  graph node plus one dependent latency: the post's grid barrier, and for embed the PCIe read.
- **Probe** (RTX 3090, PCIe 4.0 x16, 11.52 GB fake IQ4_NL table in `cudaHostAlloc` mapped
  memory, 16 random rows a token dequantized to FP32, a 20-node graph chain; empty node 0.65 us):
  zero-copy 3.1 / 5.8 / 28.8 / 906 us at T 1 / 8 / 64 / 2048, against 2.1 / 2.1 / 2.8 / 31 us
  from a device-resident table and 5.8 / 7.0 / 24.8 / 940 us for a host gather plus one H2D copy.
  The zero-copy time follows PCIe read requests and their latency, not bytes: 64 B and 128 B rows
  cost the same as 72 B ones. A 64 MB address window takes ~30 % off, so TLB misses are a minor
  term; transparent huge pages behind `cudaHostRegister` change nothing. `ulimit -l` (8 MB) does
  not bind CUDA pinning (21.5 GiB as root, 10.8 GiB as an unprivileged user); an impossible pin
  returns `cudaErrorMemoryAllocation`.
- **Placement.** Zero-copy from pinned host memory, with the embed launched on a forked graph
  branch at the step's start and joined before layer 1's post. This hides its 3-6 us behind the
  token embedding and layer 0. The fallback, used when pinning fails, gathers on the host into pinned
  staging, makes one H2D copy and runs `qwen4_ple_gather` over the compact rows. It cannot serve
  an in-graph draft chain, whose tokens exist only on the device.
- **Prediction (frozen before the first timing):** embed at the probe's zero-copy times; post
  2.5-4 us at T 1-8 (node + barrier + ~1.5 MB); commit 1.5-2.5 us.
- **A/B.** None: the kernels are new.
- **Measured** (RTX 3090, `ninferno_qwen4_ple_test --time`, a 20-node graph chain; T 1 / 8 / 64,
  one sequence):
  - embed from the 11.5 GB host-mapped IQ4_NL table (GgmlPlanes, the published hash): 2.9 / 4.5
    / 21.4 us (1.65 ms at T 2048, where the planes' two reads a row double the probe's request
    count); from a device table 2.4 / 2.4 / 2.7 us. As predicted.
  - post: a plain call 5.7 / 9.8 / 27.6 us, a round 3.8 / 7.3 / 30.8 us; over the prediction
    (2.5-4 us). The first form walked each thread's rows one after another (10.8 us at T 8); one
    row an item brought the round to 7.3 us. A plain call pays ~2 us more for its second grid
    barrier (the state shift must follow every read of the state). The residual at T 8 is the
    two barriers and the gate's reduction chain, not bytes. Not yet profiled.
  - commit: 2.6 / 2.9 / 2.9 us (predicted 1.5-2.5).
  - the projections, one BF16 [10240, 2048] `ops::linear` call (the generic route): 49.4 / 49.8 /
    64.8 us, i.e. 849 GB/s at T 1. They are 85-90 % of the layer's time at decode.
- **Decision.** Kept as the first form. Open: a double-buffered conv state (two 9-column halves
  and a parity word) would remove the plain call's second barrier (~2 us a step, 0.02 % of a
  ~10 ms token); not worth the state-contract change before the family runs e2e.

### Gemma 4 router locality in pairs of token blocks

Follow-up to the full router blocks. A transposed grid won for complete public blocks on
multiple layer sets, but a three-block hot call lost 8% once and longer forced small-T
runs regressed by up to 12%. The same expert may occupy the fast grid axis for too long.
Bound adjacency to pairs of blocks. Lay full pairs of runs next to each other on a 1D grid,
then schedule an unpaired complete run contiguously by expert. Compare no adjacency, complete
pairs, promotion of an odd run by scheduling it first, and rectangular grids with two and four
equal runs. Test the invariant that every expert/run coordinate occurs once. Compare to the
entire original menu under hot and rotating layer weights. Keep the public small-T frontier
and incomplete blocks in view. Expect 5–15% if router issue width is preserved and any
pattern robust to unseen token widths wins. A hot loss invalidates a candidate.

### Gemma 4 router in two equal token runs

Complete runs of 2, 4, 6 and 8 tokens won the full-block trial on one SM120a board. Use
their invariant of two equal runs per expert, regardless of T, and test the other half of
the represented domain. A fixed T/2 items on the inner loop avoids token predicates, and
two adjacent CTAs read one expert row. The amount of scratch used by one CTA remains at most
704 bytes for T up to 16. Expect 5–20% at 4–16 tokens, with a risk of losing at T=2 when
twice as many CTAs are launched. Odd widths still need predicates. Use the existing kernel
for odd T and for larger benchmark-only calls. Check T=1–128 including both end points.
Test doubled parallelism at T=2 separately. A failure at T=2 would support restricting
the paired route to at least two tokens per run.

### Specialize role loops for the contiguous coded Gemma 4 call buffer

- **Regime.** D256 coded prefill, no page table, bindings or stored-count tensor, single sequence, complete groups of 8 query and KV heads, one CTA per token. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  gemma4_fused/gemma4_fused.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** Paged rows were inconsistent on Ampere. A long sliding call
  uses call_storage with one contiguous image of the request and a slot
  per token. Reuse its slot across separate Q, K and V loops without
  bringing any binding, mask or page-table branches into the CTA.
- **Prediction.** 0.78 to 0.96 of the QKV kernel time for slot images, including rotated INT8. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 452 target cases, median stage time moved from
  19.0862 to 16.8613 us. The geometric mean paired speedup was 1.109x.
  The confirmation ranged from 1.038x to 1.198x per GPU.
  359 cases cleared 1.05x, 27 lost and the weakest reached 0.978x.
  Both arms passed the independent reference and byte checks.

### Fold IQ2 sign selection into paired BF16 embedding writes

- **Regime.** Bulk GGML IQ2_XXS, IQ2_XS and IQ2_S embedding, 262144 or more outputs, D 2048
  through 6144. Compare both repeated and scattered ids.
- **Counted law.** One 8-value codebook lookup shares its index, scale and signs. Read a full
  grid entry, sign the exact integer values in their packed byte lanes and use the exact half
  spacing at 1024 for conversion. Perform the existing final product in FP32. An earlier
  eight-wide scalar decode slowed wide GPUs, so also try 64-thread CTAs.
- **Prediction.** Expect 8 to 25% less time per full gather. Compare aggregate gains on all
  three codecs without GPU-name dispatch.
- **Check.** Use an independently parsed host table, including sign parity, the explicit IQ2_S
  sign plane and scale order. Verify every output and extent. Include offset and short controls.
  Require exact results and a conservative gain of 5% across the primary grid on at least two
  GPUs. Reject repeatable control regressions above 2% in the aggregate. Report slower cells and
  controls separately.
- **Measured.** Confirmation on 5 GPUs gave 6.994 to 4.906 us, 1.426x paired and 1.411x
  against the faster stock repeat. 1474/1560 primary cells reached 1.05x, 12 were slower. The
  lowest primary ratio was 0.976x on RTX 5090 at `2048_6_384_1_16`. Other confirmation groups
  include offset 1.000x paired and 0.991x strict (129/150 slower, minimum 0.945x), short
  1.000x paired and 0.987x strict (427/540 slower, minimum 0.922x).

### Specialize role loops for the contiguous coded Gemma 4 call buffer

- **Regime.** D256 coded prefill, no page table, bindings or stored-count tensor, single sequence, complete groups of 8 query and KV heads, one CTA per token. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  gemma4_fused/gemma4_fused.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** Paged rows were inconsistent on Ampere. A long sliding call
  uses call_storage with one contiguous image of the request and a slot
  per token. Reuse its slot across separate Q, K and V loops without
  bringing any binding, mask or page-table branches into the CTA.
- **Prediction.** 0.78 to 0.96 of the QKV kernel time for slot images, including rotated INT8. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 452 target cases, median stage time moved from
  19.0862 to 16.8613 us. The geometric mean paired speedup was 1.109x.
  The confirmation ranged from 1.038x to 1.198x per GPU.
  359 cases cleared 1.05x, 27 lost and the weakest reached 0.978x.
  Both arms passed the independent reference and byte checks.

### Complete Gemma 4 router blocks without increasing the grid

The two-run experiment won every isolated case at T4 through T16, but in the live graph
its T4 ratio reached 1.042 instead of the earlier single-block variant's 1.141. Doubling
the number of CTAs doubles requests for router rows, which matters more with other layers
in flight. Cap the number of runs at two and never increase the grid above the original
four-token schedule. When the runs are equal, schedule complete unpredicated CTAs. Expect
5–15% at T4, neutral to 8% at T1/2/3. Test under the original standalone and graph rules.
Keep the small-T boundary, odd-width fallback above T4 and the existing arithmetic.

**Decision.** Keep a full four-token CTA intact. Use two equal full runs for larger even widths.
The earlier T2 experiment reached only 0.985× hot on the RTX 5090. Decode, odd widths, T2 and
larger internal calls keep the old layout. Preserve #1934's ownership and all additions.
The six new SM120a forms use 38–40 registers and 38,528 bytes of instructions in total.
Two T4 runs gave a 1.0421× ratio for the router in the 26B graph and doubled row reads.
Cases below 1.05× in the final test — 5070 Ti T4 layers=1 1.0223×.

**Validation.** Compare complete SIMT objects against 2206ee76a. FP32 dot and square bytes
match for T1–128 on both boards. Time 24 mirrored rounds with 72 calls per graph, either hot
or rotating 24 independent layers. Results over the 28 changed cases follow.

| GPU | A µs | B µs | Paired median | ≥1.05× | Minimum |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5070 Ti | 4.227 | 3.091 | 1.322× | 13/14 | 1.0223× |
| 5090 | 3.771 | 3.173 | 1.145× | 14/14 | 1.0698× |
| All | 3.819 | 3.091 | 1.164× | 27/28 | 1.0223× |

The 148 measured fallback controls had median 1.000× and minimum 0.9983×.
Matched router groups on RTX 5090 were 1.1422–1.1662×.
The full gemma4_moe correctness test passed on 5070 Ti, 5090.

### Count channel waves before splitting the GDN prefill

The first confirmation found a 0.66x minimum on 170 SMs. Where the old grid has at most two CTAs per SM it can retire in two waves without rereading taps. Keep it through that point. On three or more waves with 25 to 32 tokens, C at least 4096, save a block barrier and reduce duplicated input loads. Expect 1.2 to 2.8x on 30 to 50 series GPUs. Confirm on fresh seeds, all admitted means at least 1.05x per generation. Report both controls and every outlier. Check CPU SiLU samples and exact BF16 outputs and state.

Measured against 4f786813b on generated inputs. All / 6.068 / 2.786 / 2.178× / 912/912 / 0 / 1.318× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). An unrestricted screen lost at 9–12 tokens and the initial 25–32 test reached only 0.66× on a 4098-channel RTX 5090 case. The channel-wave guard keeps such cases on master. The table covers only the new dispatch. An earlier harness saw inconsistent state or output twice on a 4070 Ti. Its pageable uploads on the default stream could race a nonblocking test stream. After ordering and synchronizing the uploads, both original seeds passed the replay on 4070 Ti. Only synchronized runs are counted.

### Stage scores only once for standalone prompt selection

- **Regime.** The standalone prompt selector currently gathers each
  picked score and scale from all of a lane's candidates by shuffle.
  With 257–512 experts this is 32 warp shuffles after the tournament.
  The general case also tests expert bounds and may spill live scales.
- **Prediction.** Stage scores once per warp before rank selection,
  read the winners by ID and load only their scales. Compare against
  a direct tournament and the existing short-plan rank helpers on
  wider rows. Expect 10–30% on full-width rows with bias and scales
  and allow no change of a rank, tie, sum or weight bit.
- **Acceptance.** Compare against today's actual standalone dispatcher.
  Require a 5% improvement on multiple GPU families with a separate
  seed. Verify equal ranks, near-ties, extreme or invalid logits,
  optional bias/scales and independent host winners. Include small
  prompt tails and report any unfavorable regimes.
- **Revision.** The sorting network won below 257 experts and
  bucket certification regressed with softmax bias. Retain the full
  exact tournament at every input and reuse the wide score scratch
  with no fused planner writes. Limit the new four-row blocks to a
  single CTA per SM on average and at least eight picks. Verify
  ties, narrowing spans, extreme values and controls across the
  grid boundary.
- **Final grid check.** Near a full first wave of four-row
  blocks some long sweeps lost up to 6%, and a single point below
  that on a board with much larger variation in the unchanged
  controls. Keep the four-row grid only where the previous eight-row
  grid occupies at most a quarter of the available SMs. Verify both
  sides of that boundary and repeat with more samples and a new seed.
- **Measured.** Final operator comparison across 4 boards in the selected regime,
  1.205x, 6333/6336 at 1.05x or better, 0 below 1.0x, minimum 1.005x. The weakest cell was RTX 5090 activeK8f7m0 K=320, rows=340.

### AE. MoE router top-k select on four warps at small widths (#1359, PR #1403): built before its entry
- **Regime.** The generic MoE's SIMT router (`router_simt_kernel`) at T 1-4 (and the fused
  select-and-plan at T up to 8), E 256, k 8: Qwen3.6-35B-A3B and Qwen4-35B-A3B decode and verify
  rounds, every board. Share of the round: 10 % of Qwen4's plain C1 step on the RTX 3090
  (0.62 ms of 6.07, #1366), 7.4 % of its speculating C1 round on the RTX 5090 (#1365).
- **Law.** Phase stamps inside the real kernel (RTX 4090, T 1, 785K calls, #1359) put 3.42 of its
  7.4 us in the last CTA's top-8 select: one warp walks a token's 256 experts, about 1600 dependent
  instructions (ncu SASS executed counts), a latency chain, not bytes (the 1 MB BF16 read is 1.97
  us). The generic `select_token<kPerLane>` held the kernel at 250 registers: 2 CTAs an SM, so the
  64 CTAs run in two waves on small-SM cards (RTX 3060, 28 SMs: +4.9 us of CTA start skew).
- **Variant.** `select_warps<Wpt>` (`moe_route.cuh`): each of Wpt warps takes the top-k of a
  64-expert slice with select_token's arithmetic and warp t merges them (Wpt 4 / 2 / 1 at
  T 1 / 2 / 3-4); E > 256 or k > 8 selects in its own launch. Registers 250 -> 116.
- **Prediction (not frozen before the micro-bench, which came first in #1359; the end-to-end
  predictions were written before each A/B, in #1359 and on the PR).** Kernel: the select chain
  cut to about a quarter at T 1, so the router 7.4 -> ~5 us on the RTX 4090 and the second wave
  gone on the RTX 3060. End to end, C1, written before the runs: RTX 3090 auto +2-3 %; RTX 3060
  plain +2-4 %, auto +1-2 %; RTX 5090 plain +1.5-3 %, auto +1-2 %.
- **Acceptance (not frozen beforehand; this entry records that).** Exact: expert ids, weights and
  the plan bit-identical to select_token (`check_router_route`, 1440 cases; the routing router
  against the standalone select and plan, bit for bit). No card slower beyond its spread.
- **Measured.** Router kernel (moe_bench, Qwen3.6 geometry, cold L2): RTX 3060 T 1 15.1 -> 10.3 us,
  T 4 19.3 -> 11.4; RTX 5070 Ti 5.99 -> 6.24 (T 1), 8.38 -> 7.01 (T 4); RTX 4090 in situ 7.4 -> 6.2
  (select 3.42 -> 2.27: under the quarter predicted). End to end, short chat C1, ABBA:

  | card, model | plain C1 | auto C1 | predicted |
  |---|---:|---:|---|
  | RTX 4090, Qwen4 UD-IQ3_XXS | +3.0 % | +2.9 % | (none written) |
  | RTX 4070 Ti SUPER, Qwen4 UD-IQ2_XXS | +1.0 % | +1.3 % (C4/C8 +0.1 %) | (none written) |
  | RTX 3090, Qwen4 UD-IQ3_XXS | +3.6 % | +0.4 % (C4/C8 -0.6 / -0.1 %) | auto +2-3 %: missed |
  | RTX 3060, Qwen3.6 UD-IQ2_XXS | +1.9 % | 0.0 % | plain +2-4 % (at the edge), auto +1-2 %: missed |
  | RTX 5090, Qwen4 UD-IQ3_XXS | +0.06 % | +0.5 % | plain +1.5-3 %, auto +1-2 %: missed both |

  The speculating rounds gain less than the plain steps: at T 3-4 the variant runs one or two
  warps a token, and the round's other kernels hide part of the router. On the RTX 5090 (170
  SMs) the router is 7.4 % of the speculating C1 round, yet neither form moves: one wave of CTAs
  there, so the select was not the round's critical path (the RTX 5070 Ti micro-bench already
  showed T 1 slower, 5.99 -> 6.24 us). Neither term was in the predictions.
- **Decision.** Kept: exact, no card slower beyond its spread, plain decode faster on the four
  cards below 170 SMs and neutral on the RTX 5090. The missed auto predictions are recorded here; the router's share at verify widths is
  the next term to count before another router variant.
- **Superseded (24.12).** `select_warps` is gone: a short call routes by counting, in code an SM
  holds when the kernel starts (`moe_route_short.cuh`, DECISIONS 148).

### Gemma 4 small-token expert output traffic

Small-token down (S4) and its consumer (S5) spend 814–1563 and 212–246 µs per graph respectively
in the real T3,T4,T7,T8 profiles on SM120. These ranges include dependent launch waits.
Unlike the single-token down operation, S4 always stages activations. Reorder four-float packets
within a 16-channel group to avoid aliasing the shared banks, and try omitting synchronization
before the very first write to shared memory. Expect 5–12% on repeated experts, less on sparse
traffic. Separately test writing the same down values in assignment order, resolving the inverse
permutation once in S4 instead of a dependent gather in S5. Compare vector loads of the indices
and route weights as a smaller alternative. The existing stripe policy (#1925) stays fixed.
Expect a 5–20% reduction gain if indexed loads dominate. A slower combined pass disqualifies a
layout conversion. Compare every FP32 partial and BF16 output exactly in cold and hot sets, with
repeated, mixed and disjoint expert choices. No model-specific approximation.

- **Observed against 2206ee76a.** On RTX 5070 Ti and 5090 the
  S4 packet exchange reached 1.05× in 81/100 cases, median
  1.193×, minimum 1.0023×. S4 with dependent S5 gave
  81/100, median 1.173×. Same, mixed and disjoint
  expert sets, T2–16, 18 mirrored rounds. Repeated experts won
  more than disjoint sets. Equal FP32 partials and BF16 outputs
  through T128. The barrier change and the S5 layout lost or
  added little and were dropped.
- **Model.** Gemma 4 26B-A4B NVFP4 on 5090 gave 1.056–1.083×
  over 30 S4 calls per graph at T3,4,7,8. Four matched groups in
  B/A/A/B order. No whole-request speed claim.

### Single-tile Q8 HC up for a short fast call

- **Regime.** AP, the rank-256 hyper-connection mix of a Qwen4 35B-A3B
  layer, Combine entry, RowSplit Q8 up on the int8 form. Test H2048 and
  T1 through T16. Rank 320, a separate inject projection, the invariant
  route and the BF16 kernels use other paths.
- **Law.** A 2048-channel mix has only 32 CTAs of 16 warps. Even if each
  lands on a distinct SM, a 128-SM board can use at most one quarter of
  its SMs. A lane asks for two rows of eight codes and their scales in
  each of eight steps. The row scales occupy 16 bytes a row, yet take
  sixteen scalar loads for the two rows, eight shared writes by one lane
  in four and eight shared reads. The final cross-stream sum is between
  lanes 16 apart in the same warp, but takes a second CTA barrier.
- **Variant.** One tile, both scale vectors in registers, the same IMMA
  products, high/low code correction and FP32 accumulation order. Compare
  the shared epilogue, a warp exchange and tiles of 16, 8 and 4 warps.
  Keep the reduce work inside the CTA wherever it fits. If reduction
  becomes a separate launch, include that launch in the comparison.
  Retain the current down grid, cut and PDL dependency.
- **Forecast before timing.** Cutting the scale loads 16 to 2 and removing
  their shared round trip should save 5–12% on a narrow call. Shorter
  blocks expose 64 or 128 independent CTAs, for a combined 12–30% gain
  at 82–170 SMs. Losing half or more of the L2 reuse of the reduction can
  erase the gain at T3–4. A separate reduction can cost a launch.
- **Acceptance.** Measure a forced production control for each width,
  randomized reversed pairs, cold independent layers and warm replay.
  Keep bitwise equality of the residual, mixed BF16 and any inject
  output. Include controls on both sides of any narrower rule and report
  all losses. Require at least 1.05× over the faster existing valid
  control on the switched cases on multiple devices and check a fresh
  sample before proposing dispatch. No inference speed claim.
- **Refutation.** The first replay on real Q8 weights (seed 921367)
  rejected the broad form. T2 with four warps on RTX 5090 was 1.294×
  in isolation but 0.879× when launched under the preceding mix's tail.
  On RTX 3090 two tiles per call overfilled the board and T16 fell to
  0.933× in isolation.
- **Before independent replay.** One tile of up, no early launches.
  Stage all eight columns of codes in four warps. If up also reduces
  down's partials, use at least four warps per live column, rounded
  up to a power of two. Retain the shared epilogue. Do not send more
  than two of the smallest CTAs to an SM. Require aligned rank-256
  Q8 rows and the Combine entry. Predict at least a 5% median gain on
  affected isolated up calls and a positive median on chained mixes
  against the faster production control. Repeat all widths 1 to 16
  with seed 286951. Check the full down, reduce and up sequence for
  identical bytes on the changed and unchanged routes.
- **Confirmation.** Seed 286951. For the changed Up cases, 1.1120×
  median over the faster control across 32 runs, 27 at least 1.05×,
  minimum 1.0430×. The complete mixes reached 1.0599× median,
  minimum 1.0162×. Replayed 83 distinct addresses, cycling eight
  pairs of Qwen4 35B-A3B weights with generated block outputs. Compared
  residual, inject and mixed bytes, including unchanged widths 9–16.

## Decode two IQ4_NL halves before separating the columns

Gemma 4 26B UD-IQ3_XXS has 29 IQ4_NL Down banks of 30, 704 by
2816 per expert. The register Down under the exact profile is a
different kernel. In grouped W4A8 a 64 by 128 step holds 256
blocks of 32 values. Each word in the block has four low and
four high nibbles. Today both sets are separately masked,
folded and gathered by iq4nl_s8. Each use does a shift and OR,
a permutation, two masks, a selector shift and OR and three
permutations. Try applying the selectors to the intact adjacent
nibbles in each halfword. Unzip only the two final lookup words.
This should replace about twenty integer operations by fourteen,
without shared memory, rounding or new register loads. Measure
with and without an early weight load. Test an equivalent selector
formed by shifting the high bits before and after splitting, and
two more warp layouts. If decode occupies one quarter of issue
time and saves a quarter of that, expect 1/(1-1/16) or 1.067x.
Demand 5% over the best current 16/32/64 equivalent within a
claimed group on several boards and all bytes equal including
K padding. Reject occupancy regressions. Use actual expert banks.

## Grouped IQ4_XS Down with four complete K tiles

- **Seen.** Qwen3.6 35B-A3B UD-IQ4_XS has 37 full Down banks of K512. The 128-value
  loop visits both shared buffers twice and tests K and the row on each weight load.
- **Try.** Start the activation copy before weight decode. Unroll the four visits and keep
  only the loader's task bound on a full grid. Retain the active-slot and paired-store checks.
- **Prediction.** 1.06–1.20x with fewer address dependencies and a fixed drain. Larger code
  and register pressure can cost more on other builds or at the widest tile.
- **Measured.** The combined variant lost on SM86/89. On SM120, an independent replay with
  the real layer 8 bank on four boards gave 1.104x geometric mean against the selected launch.
  Against the best regrouped width and repeat, 83/92 cells clear 1.05x. Uniform random T1024
  favors regrouping to 64 slots on all four. Keep job selection unchanged. The 64-slot variant
  spills four bytes in each direction on CUDA 13.4.59. These are isolated operator timings.

## Paired Q4_K scales and live rows in a grouped Down warp

The Qwen4 35B-A3B UD-IQ3_XXS tensor table has eight trunk Q4_K Down
banks. At K512 the direct fragment-order 64-slot CTA visits four
K tiles. A lane owns two adjacent rows, each needing a scale and a
minimum. A warp owns two groups of 16 slots. Even a one-slot job
decodes the whole weight tile and originally multiplied all 64 slots.

Try extracting both K32 headers at once, storing the adjacent rows'
factors for a single float4 read and skipping only warp-private MMAs
for unused slot groups. Keep every cooperative copy, store and barrier
and use the existing 64-slot paired-store guard. The two-change trial
without the paired factors reached 1.0462x vs the best of the
installed widths. Predict 1 to 3 percent more with paired factors,
then rerun with a fresh seed and a rotating order of controls.

On 4 boards and 76 placements with Qwen4 layer 16 weights,
the interleaved check gave 1.0632x vs the production dispatch and
1.0594x vs the strongest installed 16, 32 or 64-slot control.
49 reached 1.05x vs that control, minimum 1.0162x.
On synthetic K256 to K1536, 2 of 32 missed parity vs another
width. Minimum 1.0515x vs the selected width.
All 1128 full-output comparisons matched. Generated inputs and
job assignments. Isolated kernel times only.

## Plan contiguous MoE windows with global expert counts

Forecast before the holdout. At 2K–4K prompt tokens, independent windows
should take 1.5–3x less time than asking one CTA to assign all slots.
Count earlier and later assignments into the outer quarters of the prefix
table. Its middle warps then have global offsets for exactly one disjoint
window, so the slot order stays token-major within every expert. Limit
rereads to 32 windows. Keep the existing planner below 2,048 assignments
and above 512 experts. A larger CTA fits when there are at most 256 experts
and becomes useful as the grid reaches its round limit.

The isolated standalone planner measured 2.210x over the strongest tested
stock schedule on 465 shapes with 128/256/512 experts across five GPUs.
All 465 passed 1.05x, worst 1.173x. The extreme concentrated test averaged
1.597x. Three of 490 low-fan-in stress cases lost, worst 0.929x.
All slot maps, job lists, counts and tickets matched a CPU stable grouping.

## Specialize full standalone MoE rows for eight picks

The generic standalone prompt selector runs one warp per row. With
128 or 256 experts, every lane reads exactly four or eight logits and
eight winners use the same eight elections and ordered sum. Supply the
constants so the compiler can unroll the elections and remove each
expert bound. Use four warps per CTA so partial scans expose more CTAs,
and remove unused bias and scaling from plain softmax. Forecast 10–30%
over the current kernel for prompts beyond the 16-token fused route.

The final replay on five GPUs and 480 cases measured 1.314x over the
stronger current control, including 1.372x for 256 experts. Two of the
128-expert cases on RTX 4070 Ti at T17 were slower, worst 0.929x.
All output words matched. A prior prefix proposal had only 1.047x
and a 0.821x minimum, so the existing ranking network stays intact.

## Store both rows of an aligned W4A8 Down lane together

The first IQ4_NL permutation screen gained 2.8% on a 5080,
but lost 0.5% on a 3090. The int8 MMA gives each lane two
contiguous output rows for each of two slots. On a 64 by 64
Down tile, 32 scalar BF16 stores per thread revisit the same
addresses in adjacent halfwords. When the base is aligned to
4 bytes, the stride is even and rows are whole tiles, write
16 pairs instead. Test as a separate change with the stock
decoder. Also test a branch-free unit-stride, no-bias body,
an omitted final CTA barrier after the last iteration (it has
no shared-memory reuse), and the combined decode. The goal is
5% over the best matching control on multiple boards with equal
bytes, not a change to the quantizer. At 12% epilogue cost,
halving its stores would save up to 6% if they dominate.

### IQ4_NL confirmation

Changing only the store and hoisting its biases won on all 180
real-weight cells over the current 64-slot execution, with its
decoder and barriers unchanged. Compare to the fastest of that tile,
the two-step prefetch and the narrower 16/32-slot subtiles at the
same jobs. The geometric mean was 1.125x for Gemma 4 (K=704),
1.075x for Inkling 2 (1152) and 1.039x for Nemotron 3.5 Lightning
(1856) over 60 cells each on the 3090, 4080 SUPER, 4090, 5070 Ti
and 5080. Three lost to a narrower subtile, the worst at 0.956x.
For the 180 cells pooled, 125 cleared 5% and the mean was 1.079x.
No permutation change is needed. The lane pair needs a four-byte
aligned base, even output stride, unit row step, whole row tiles
and a direct bank. The 16- and 32-slot entries keep scalar stores.

### Same Down lane on the Qwen4 35B-A3B expert banks

- **Regime and prediction.** IQ3_S, IQ4_XS and Q4_K Down in both
  published and fragment order, 512 to 2048 features, top eight over
  256 experts, grouped W4A8 with a 64 by 64 output tile. Four visits
  of 128 features leave a larger share of the work in the 32 stores
  and, when present, 16 row biases per lane. Pair the stores and
  read each bias once. Predicted 1.05 to 1.25 times, requiring 5%
  over the best eligible control on several devices, equal bytes
  and no change to the routing threshold or the activation codes.
- **Second prediction.** On Ada the first Q4_K pair lost to the
  unmodified epilogue with one set of prefetched weights. With four
  K visits only two can prefetch a second tile ahead. Late decode
  keeps both sets live and spills. Predicted 1.13 to 1.22 against
  the shipped kernel and 1.05 to 1.13 over the shorter prefetch
  control by pairing the stores there. Keep double lookahead with
  mid-tile decode. Check 256, 768, 1024 and 1536 input features too.
- **Result.** In 13 real-weight width and routing cells per layout
  on each of five boards, geometric mean speedups over the shipped
  launch were 1.122–1.237 for IQ3_S, 1.112–1.168 for IQ4_XS and
  1.181–1.340 for Q4_K. Against the best stock, opposite prefetch,
  16-slot or 32-slot control, 223 of 260 cells cleared 1.05, all
  160 at T of 2048 and above. The 32-slot planner still won 24
  shorter cases. The new launch applies only where the existing
  planner already uses 64 slots. The 3090's repeated baseline
  medians varied by more than 10% in 37 of 52 cells. Compare
  within-sample ratios. These are isolated stage timings.

- **Measured in the engine.** RTX 5090, the call in 8K-token prompts, us: 583 to 457 in Qwen3.6 35B,
  550 to 423 in Qwen4 35B. Served with the IQ2_S and IQ3_S entries below: prompts +3 to +5.5 % on
  three boards.
- **Decision.** Kept, the nibble change of the entry above not: [397](decisions/397.md).

## Place the heat cache's admitted misses in parallel

- Regime: offloaded MoE in decode and verification, with a partially held cache, admission and no CPU split. Decision 344 ranks slots by decaying heat. A call whose experts are all held takes the early return.
- Law: one thread still scans N routed experts, insertion-sorts M misses in as many as M(M-1)/2 shifts and chooses M destinations. A lane per miss needs N shared comparisons and one destination. The separate slot ranking costs up to S comparisons per thread for S slots fitting a CTA, and more for larger caches.
- Variant: rank misses by descending assignment count then increasing expert ID. Pair each with the same rank in the existing cold list, staging any excess in order. Keep the CPU split, heat, prefetch semantics, shared storage and all pointer formats.
- Prediction (frozen 2026-12-31): 1.15 to 1.6 times as fast in planner replays of 32 and 64 assignments at about one third or half held, with less gain for eight assignments. The PCIe transfer itself should be unchanged.
- Acceptance: at least 1.05 times as fast at both 32 and 64 assignments on each of two GPUs by geometric mean of layer ratios, with identical owners, table and data bytes on valid inputs. Check the all-hit path and smaller calls separately. No end-to-end gain inferred from planner time.
- A/B on RTX 4080 SUPER and RTX 4090, before any transfers. With 32 and 64 assignments the plan ran 1.263x and 1.516x as fast. All 48 graph pairs beat the prior plan by at least 5%. Eight assignments gave 1.065x. The smallest all-hit ratio was 0.9996x. A host sort checked placement and the GPU payloads matched.

## Share separate HC injection weights across prompt columns

- **Regime.** Qwen3.8-Flash-Next's separate FP32 injection, entry AI
  (#1592). Each HC mix requests four FP32 rows over K=10240 per column.
  The Q8_0 down has rank 320 and no injection rows.
- **Law and prediction before timing.** Eight independent outputs request
  48 operand bytes per k, or 40 sharing inputs between two rows as in
  a2adb5f45. Share FP32 weights across four tokens and BF16 inputs
  across two rows to request 16 bytes before caching and tails. Expect
  10 to 25% over the faster control from 512 columns. Keep one dot
  per CTA for small grids. Reject any change in injection bits.
- **A/B.** For 7 GPUs with held-out GGUF banks, T512+ measured 194.61 to
  80.38 us, +108.1% over the stronger control, 33/35 cells at least 5%.
  The 2-row, 4-column tile also covers grids with at least two columns
  per SM and 16 lane iterations. Across those public-bank cases it
  gained +68.8%, minimum -3.3%. The first complete RTX 5090 run missed
  at 4095 and 4096 columns. Keeping the preceding SiLU in the same graph
  gave +61.2% over both controls on the enabled public-bank cases.
  These are kernel measurements with generated activations.

## Long Qwen4 QSA splits over INT8 keys

Qwen4 35B uses ten QSA layers. On INT8 KV from sm_80 both fast
and exact give a short verify call 17 split CTAs per KV head and
row. The row can select 512 pools and a tail. For words >64
(8192 keys and up), every split scans the full bitmap. The second
pass currently walks even the bits in other, earlier splits. In
a cluster of 32 set bits one thread does that serial loop for
at least 16 other CTAs per head. Logical pool IDs and physical
addresses reuse one array and require a barrier around table reads.

Try pruning words by their rank range, using spare storage for
the intermediate ID list, and loading Q during the bitmap scan.
Try recording only the first rank per word. One warp can then
broadcast the word to all its selected ranks and issue one FNS
and a page-table read per output lane. Also test distributing
the page lookup over the producing lanes directly. Avoid these
changes for whole CTAs and the two existing small bitmap versions.
Keep MMA and reduction order, mask semantics and split boundaries.

Expect 1–7% from pruning, 2–9% from a spare array and early loads,
5–20% from rank expansion for clustered masks but possibly a loss
on uniform masks. Compare a native query magnitude reduction alone
as another control. Use full producer plus merge timing, random
and clustered selections and physical pages, ragged and padded
rows. Require byte-identical partials and outputs. A candidate
should clear 1.05× on two boards over the current route without
systematic losses and save about 21 µs over ten layers at a useful
verification width.

### Holdout for split-local rank expansion

The first 54-cell pilot on each of RTX 3090, 4080 Super and 5070 Ti
gave 1.275, 1.271 and 1.302× for H, 1.109, 1.096 and 1.110× on the
uniform subset. The concentrated-mask gains exceeded the forecast.
Early Q or native maxima alone yielded at most 3.2%. Skipping old
rank ranges alone reached 2.6–3.4%. A separate address list with
early Q gained 14.9–17.0% overall but <5% on uniform masks.
Choose one leader per intersecting word plus early Q and REDUX.
Do not add another dispatch branch. Use the existing non-warp split
path. This also covers one-word and some 33–64 word cases, so time
those distinctly. Whole and the one/two-word-per-lane methods must
remain unchanged.

Use both real launched head pairs, full workspace, B up to 8, W up
to 16, valid masks and ungated calls, all four sequence tails and
loose envelopes. Exercise shuffled, correlated and partly clustered
selections. Predict +5–12% on uniform selections, +8–25% clustered,
+5–12% correlated. Expect the 33–64-word route to benefit from the
higher density. Watch one-word results and report any regressions.
Keep the original byte, gain and round-value acceptance.

- Measurement. CUDA 12.8 with nine pairs of ABBA and BAAB trials over populated pages, the
  production launch and merge. At 8,192–262,144 keys RTX 3090, 5070 Ti and 5080 reached 1.1277,
  1.1813 and 1.1710×. Uniform, clustered and correlated selections gave 1.0971, 1.2612 and
  1.1275×. All 648 cells improved, 565 by at least 5%. At width 3, batch 1, 65,536 keys and
  16/2 heads the paired savings over ten layers were 21.50, 35.84 and 14.76 µs, median across
  masks. The 144 shorter affected cells also improved.
- Checks. The original randomized 5080 run lost 10 of 264 affected cells, worst 0.8525×. The
  first graph sometimes paid about 35 µs extra whichever arm ran first. Both a separate
  same-seed repeat and the balanced repeat improved every affected cell. Keep all raw results.
  The frozen launcher checks, including controls, made 5,196 matching whole-workspace and
  output comparisons. The in-tree row_pairs case also crosses 128 to 129 words.

- **Measured in the engine.** Four rows at 32K keys, us a call: 20.4 to 18.6 on an RTX 5070 Ti, 21.1
  to 19.6 on an RTX 4090, 22.3 to 19.9 on an RTX 3090. Served with the scoring change below, Qwen4
  35B UD-IQ2_XXS on the RTX 5070 Ti, one chat behind 58K tokens: +1.0 to +1.1 %.
- **Decision.** Kept: [398](decisions/398.md).

## Rank the heat cache's slots with ordered comparison ranges

- Regime: offload admission, a partial cache with at least one miss. This is the slot ranking of decision 344, independent of how misses get their destinations. The planner already publishes the heat array with empty slots below all residents and protected slots at positive infinity.
- Law: for S slots, a thread scans S values up to ceil(S/256) times. Every comparison tests heat and the slot index for ties. For a slot numbered s, compare inclusively before s and strictly after s. In a group of contiguous targets, only that group's own small tile needs explicit tie handling. The hot path does no global reads in this loop.
- Controls: upstream after decision 344 and the parallel miss placement of #2375, against the faster of the two per graph. Try direct floating-point comparison with earlier or later ties, uniform tiles, and redistribution of spare lanes when fewer than 256 slots fit. No new storage or persistent state. Test exactness with an independent host stable sort, both signs of zero, empty and protected slots, rescaling, payload and plane holes.
- Prediction (2026-12-31, frozen before implementing or timing): with at least one warp of slots per CTA warp (S >= 256), removing most tie checks and unrolling the uniform range gives 1.10 to 1.40 times faster planning for 8, 32 and 64 assignments. S < 128 leaves little work to remove and may lose. At full hits the planner should stay within 2%. No change expected to transfers or model arithmetic.
- Acceptance: at least 1.05 times as fast by geometric mean of paired graph ratios on S >= 256 for each assignment width on each of two GPUs, identical state and bytes. Also measure S < 256 and all-hit controls. Prefer an unguarded candidate only if both groups reach parity on each GPU within 2%. Otherwise keep the original short loop and retest a geometry-only dispatch. Any implementation chosen by screening requires a new seed with independent slot sizes and a production integration check. Report slow cases alongside wins. No end-to-end inference claim.

- A/B for slot ranking on RTX 2070, RTX 3070, RTX 3090, RTX 4090 and RTX 5090. At 256 or more slots, 8, 32 and 64 assignments, the planner ran 1.1974–1.8872× as fast by device and width. 165/165 graphs cleared 5% against the faster of #2358 and #2375. Below 256 slots the aggregate was 1.0868×, worst 0.9510× on RTX 5090, 8 assignments and 17 slots (4.522 → 4.752 µs). Full hits were 0.9994× on this holdout. A Turing screen showed a full-hit regression in a combined binary. With the production translation unit in separate processes the all-hit planner and stage groups were 1.0004–1.0008× against #2375. An independent stable sort checked routing and the copied bytes. No transfer or model timing.

### Widen a padded expert input with a single cooperative copy

- **Regime.** Nemotron-H IQ3_XXS can have a 2688-value BF16 input and a gate/up
  bank of width 2816. Register-MMA experts currently copy the live rectangle,
  then clear the separate tail rectangle. This is a fixed cost even for T=1.
  W4A8, Volta HMMA and R8 paths have their own input preparation.
- **Prediction.** One tiled kernel can copy eight values per lane or write the
  padding at the same time. Avoid the second launch and the small strided
  D2D copies. Compare 128 and 256 threads per CTA. Expect at least 1.2x on
  short calls and better use of bandwidth in long runs.
- **Acceptance.** Compare against the original two CUDA operations and a repeat
  at 2688+128 and other widths and pad sizes. Require 1.05x geomean or more
  on two GPU families and no repeatable losses over 5%. Compare every byte
  to both stock and host, check guard regions, misalignment and more rows
  than the grid height limit. Hold out a seed and widths. No throughput claim.

- **Confirmation plan.** 128 threads was the stronger choice in initial runs.
  Recheck with extra widths, a fresh seed and a different set of boards.
  Include misaligned addresses in the timing sweep as unchanged controls.
- **Streaming cutoff.** A 34 MiB source and destination on a 32 MiB L2
  regressed twice (0.917x and 0.946x). Separate D2D copies can use a
  copy engine instead of evicting the two planes from L2. Retain the prior
  path whenever the combined footprint exceeds cache or its size is
  unknown. Repeat all widths and additional large calls on a fresh seed.
- **Measured.** Final operator comparison across 4 boards in the selected regime,
  1.721x, 921/921 at 1.05x or better, 0 below 1.0x, minimum 1.092x. The weakest cell was RTX 5090 pad256 K=2816, rows=135.

### Publish all borrowed expert planes from one owner lookup per cache slot

- **Regime.** A prompt can borrow VRAM cache slots from the offloaded experts.
  The lend and return metadata launches currently divide a flattened index by
  six or nine and read the same slot owner once per plane. A temporarily
  empty slot on return still contributes one copy from bank index zero.
- **Prediction.** Assign a thread to a slot and publish all planes together.
  A constant plane index can address the appropriate table directly. Expect
  10–30% shorter metadata launches in both directions. Compare one CTA of
  256 against a shorter 32-thread loop and the current implementation.
- **Acceptance.** Compare against stock and its own repeat. Require a 5%
  margin on two GPU families and a fresh seed. Verify the complete table,
  staged pointers and payload, untouched words, empty slots, offsets and
  both six- and nine-plane layers against CPU. No claim for PCIe bandwidth.
- **Follow-up.** The shortest spans leave idle lanes in the slot mapping.
  Keep stock below two whole slot warps. Confirm at 63/64/65 slots, with
  more widths, empty owners and both sparse and full plane sets.
- **Measured.** Final operator comparison across 3 boards in the selected regime,
  1.953x, 1008/1008 at 1.05x or better, 0 below 1.0x, minimum 1.278x. The weakest cell was RTX 4060 Ti lend6e25full K=256, rows=65.

### Widen a padded expert input with a single cooperative copy

- **Regime.** Nemotron-H IQ3_XXS can have a 2688-value BF16 input and a gate/up
  bank of width 2816. Register-MMA experts currently copy the live rectangle,
  then clear the separate tail rectangle. This is a fixed cost even for T=1.
  W4A8, Volta HMMA and R8 paths have their own input preparation.
- **Prediction.** One tiled kernel can copy eight values per lane or write the
  padding at the same time. Avoid the second launch and the small strided
  D2D copies. Compare 128 and 256 threads per CTA. Expect at least 1.2x on
  short calls and better use of bandwidth in long runs.
- **Acceptance.** Compare against the original two CUDA operations and a repeat
  at 2688+128 and other widths and pad sizes. Require 1.05x geomean or more
  on two GPU families and no repeatable losses over 5%. Compare every byte
  to both stock and host, check guard regions, misalignment and more rows
  than the grid height limit. Hold out a seed and widths. No throughput claim.

- **Confirmation plan.** 128 threads was the stronger choice in initial runs.
  Recheck with extra widths, a fresh seed and a different set of boards.
  Include misaligned addresses in the timing sweep as unchanged controls.
- **Streaming cutoff.** A 34 MiB source and destination on a 32 MiB L2
  regressed twice (0.917x and 0.946x). Separate D2D copies can use a
  copy engine instead of evicting the two planes from L2. Retain the prior
  path whenever the combined footprint exceeds cache or its size is
  unknown. Repeat all widths and additional large calls on a fresh seed.
- **Measured.** Final operator comparison across 4 boards in the selected regime,
  1.721x, 921/921 at 1.05x or better, 0 below 1.0x, minimum 1.092x. The weakest cell was RTX 5090 pad256 K=2816, rows=135.

### AF. MoE expert offload: miss staging, a device CLOCK cache, CPU experts (PR #1568): built before its entry
- **Regime.** Generic MoE (`moe.cpp`) of a model whose routed experts do not fit the Device
  (Qwen4-35B-A3B UD-Q4_K_M, 19.7 GiB of experts, on 12 GB cards; UD-IQ3_XXS, 13.6 GiB, on 24-32
  GB cards with the KV the user wants), every call width; RTX 3060, 4070 Ti, 3090, 4090, 5090.
  Not in the gap map: without it these models do not start, or start with a tenth of the KV.
- **Law.** A call reading an expert in mapped host memory pays its bytes at the PCIe read rate the
  GEMM's access pattern reaches (scattered 16-byte reads: a few GB/s); copied first, it pays them
  at the link's copy rate (measured with `zc2.cu`, 8 experts: 10.5-16.7 GB/s by a copy kernel,
  12.3-21.7 by DMA), once per miss, plus the slot's Device read. A miss costs about
  `expert bytes / copy rate` (Q4_K_M expert 1.9 MB: ~0.15 ms at 13 GB/s); the round's cost is
  `misses x that`, so the hit rate decides, and the policy that keeps the hit rate is the term.
  The CPU computes a K-quant expert in place at 25-30 GB/s of host DRAM (ggml AVX2 dots), an IQ3
  expert at 13-18 (compute-bound), beside the copy, both on one host memory (33-35 GB/s).
- **Variant.** `stage_plan_kernel` (one CTA): a call's distinct experts, its misses by tokens,
  CLOCK victims in Device memory (a routed expert is protected), admission while the call has
  <= 256 assignments (a prefill chunk stages without admitting), table rewrites, the copy plan and
  the CPU mailbox; `stage_copy_kernel` copies the plan in 16-byte pieces; `cpu_merge_kernel` adds
  the host's FP32 sum after the combine. Off unless `--expert-offload`; the expert GEMMs are
  unchanged (they read where the tables point).
- **Prediction (written before each A/B in `NIGHTLY_prediction.md`, not frozen in an entry).**
  Staging over reading in place: decode +10-40 % by card; CLOCK over the host-side Strata rule at
  4 GiB: +15-25 %; CPU experts for K-quants +5-15 %, for IQ3 a loss; prefill staged 2-4x in place.
- **Acceptance.** Exact for staging and the cache: every expert's bytes equal the bank's
  (`ninferno_moe_test` relocation case: relocated, staged incl. 192/320-assignment calls, CLOCK
  slots and tables consistent, a repeated call copies nothing; sm_86/89/120a), served texts
  byte-equal to experts on the Device. CPU experts are not exact (quantized activations) and make
  the output depend on what earlier requests left in the cache: opt-in (`--expert-cpu on`), off by
  default (deterministic decisions). With offload off: ABBA within spread.
- **Measured** (Qwen4-35B-A3B, MTP 3, short chats C1, ABBA where marked):

  | card, model, cache | in place | staged | CLOCK | + CPU |
  |---|---:|---:|---:|---:|
  | RTX 5090, IQ3_XXS, 4 GiB | 78.1 | 113.2 | 167.5 (Strata rule 129.8, ABAB) | -9 % |
  | RTX 4090, IQ3_XXS, 4 GiB | 66 | 75.5 | 93.7 (73.9) | -18 % |
  | RTX 3090, Q4_K_M, 4 GiB | | | 70.5 (57.4) | 77.4 |
  | RTX 3060, Q4_K_M, auto 5.3 GiB | does not start | | 63.6 | 70.6 |
  | RTX 4070 Ti, Q4_K_M, auto 5.3 GiB | does not start | | 90.4 | 98.6 |

  Prefill, 22K prompt, RTX 5090 8 GiB: in place 2555, staged 7281, chunk 16384 9440 (Device
  16431). Offload off, RTX 5090: master 537.6/537.2, branch 536.3/535.8, texts equal.
- **Decision.** Kept, opt-in (`--expert-offload`). Open: a history-independent CPU assignment (a
  fixed CPU set per layer, never cached) to make CPU experts deterministic; overlap of prefill
  copies with compute; the miss price in the cost model.

### Let one CTA publish the entire masked draft row

On DFlash and DFlash2, full or clipped proposals, batch 1 to 8, the anchor lookup gates metadata writes and scatters positions across 1 to 16 CTAs. Dedicate one CTA to the 1 to 16 metadata pairs, entirely parallel to the dependent table reads. Dense masks now use the same four-column reuse as the quantized ones. Count one extra CTA per group with only the first doing work. After the failed single-CTA broadcast screen, expect 7 to 17% across BF16, Q6, Q8 and FP8 widths 4 to 16 on RTX 30 through 50. Require 5% geometric on multiple generations for actual rows, exact CPU outputs and no mean loss above 1% in any device group. Check boundary widths separately and rotate source rows.

Measured against 4f786813b on generated inputs. All / 1.350 / 1.212 / 1.114× / 6974/7920 / 345 / 0.870× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). Reuse alone did not clear the multi-GPU threshold in screening. Cycling 16 addresses varies locality without guaranteeing cold cache. The extra CTA can cost more than it saves on individual shapes. The controls and slow cases are retained.

### Publish wide expert picks directly to the short assignment planner

The generic fused route above 256 experts reloads each selected id
from global memory to form the planner words. Qwen3.8 Flash-Next Q2_0
traces show 48 select_plan launches per decode graph on a 4070 Ti
Super, about 451 µs at T1, 512 experts. A token warp already owns
each id and its token. Send the packed words directly to shared
memory while publishing the public ids. For at most 128 assignments
the planner does not need its large expert counters.

Keep the rank and score arithmetic of #2053. Test a launch sized to
the active token warps, direct shared publication, a shared score
lookup in place of the lane-by-lane shuffle gather, and overlap of
weight normalization and short planning. Keep the existing plan_short
and ticket clearing protocol. Do not change the router, short_route,
large-assignment or standalone select paths.

Expect 8–20% at E257–512, T1–8 and up to 128 assignments, less with
expert scales or many equal ranks. Check all ids, weights, forward
and inverse slot maps, packed job lists and zeroed tickets. Cover
ties, tiny scores, infinities, shared bias, sigmoid, expert scale,
different job widths, boundary counts and consecutive graph replay.

### Compress only a provable top window of exact expert ranks

The first E257–512 short-plan pass still spent two local scans and
two warp maxima per pick. With score and planner words in shared
memory it reached 1.064× at T1, E512, K10 on the 5070 Ti. Try a
different representation of the rank tournament. Get the largest
monotone 32-bit rank and measure each rank's unsigned distance below
it. A 28-bit distance leaves four bits for the local expert number.
A 23-bit distance leaves nine bits for the full inverse expert id.
A packed local maximum now carries its tie key in the same word.

Use a packed window only when it contains at least top_k experts.
Fall back to the original exact tournament otherwise. Never discard
rank bits or change the score summation. Keep an uncompressed arm as
a control and test both widths, fixed-window and adaptive. Expect
10–30% at wide top-8/10 sigmoid and softmax with moderate logits.
Probe tied values, tiny positive differences, mixed signs, large and
subnormal bias spans, all-invalid logits and windows too narrow for
the requested count. Compare all output words and the plan to master
and the best short-plan prototype.

### Certify top-k with exact ranks after a coarse tournament

The 9-bit id window hit 193/3456 token rows from Flash-Next E512
top-10. The 4-bit local id window covered every row, but still needs
two dependent warp maxima per pick. Try grouping 32-bit ranks by
their upper 23 bits and temporarily using the low 9 bits to break
ties by inverse expert id. This grouping preserves the order
between different buckets regardless of exponent range.

Certify every tentative list before use. Either prove that the first
K+1 buckets all differ, or check the original rank of every pick in
order and compare the last pick against the largest unpicked rank.
Within equal ranks, bucket order already gives the lower id first.
Fall back to the full tournament on a failed certificate. Preserve
the original score sequence for normalization, including NaNs.
Measure against master and the fastest exact packed-window option
on captured inputs and broad synthetic cases. Predict a further
5–12% on E512 K10 softmax with separated ranks and up to 35%
loss for near-equal, differently ordered ranks. Reject on broad
regressions. Include ties, adjacent representable values, a swapped
boundary at K, mixed signs and all-invalid rows.

### Separate the sigmoid and softmax rank checks

On two Blackwell cards the short-plan sigmoid branch lost up to
2.4% on the weighted rows. Keep the existing sigmoid dispatch in
the first patch. Test the previously proposed 28-bit exact window
for sigmoid only, while retaining the bucket certificate for
softmax. Predict 6–16% for sigmoid and below 2% change for softmax
versus the retained softmax-only patch. Compare the earlier direct
shared sigmoid gather on the same inputs. Include broad logits,
narrow windows, softmax controls and assignment bypasses.

### Keep the sigmoid window out of the softmax control flow

The 28-bit exact window for sigmoid won 359/360 cases by 5% or
more on the first two devices, but compiling it into the same
entry point also changed softmax code generation. The slowest
softmax pair was 0.939×. Give each score law its own instantiation
of the same selection and plan. Predict no material change in
softmax (±2%) versus the softmax-only patch, and 5–20% over master
on sigmoid. Check the two softmax CTA disassemblies and rerun all
word comparisons and activation bypasses.

#### Measurement and limits

Publishing direct planner words, staging exact scores and selecting 1, 2 or 4 planning warps
reached 1.176×. Packing a 9-bit inverse id and a 23-bit rank difference reached 1.347× on
bounded synthetic logits, but hit only 241/4704 actual rows. With broader logits, a 4-bit
local id and 28-bit exact difference reached 1.262×, 1264/1323 ≥1.05×, minimum 1.0031×.

Checking only distinct buckets fell to 0.8184×. Checking every original rank fixed the
ordering ambiguity, but a sigmoid saturating near 1 often failed the check and repeated the
tournament (0.8127× worst case). Leaving sigmoid on a shared full scan also lost on Blackwell
(0.9762× minimum). Combining the two new checks in one entry point changed softmax to 0.994×,
0/630 ≥1.05×, minimum 0.9273× relative to a softmax-only build.

Separate compile-time specializations preserved both softmax CTA instruction streams on local
SM89 and SM120a builds. The controlled rerun gave 1.000× softmax relative to the softmax-only
branch, minimum 0.9819×. Sigmoid against the stock fallback reached 1.250×, 1073/1080 ≥1.05×,
minimum 0.9887×. All these are development screens. Count one fused route change.

Direct comparison with 2206ee76a, 7 GPUs, 5.760 → 4.415 µs, 1.288× paired, 2131/2142 ≥1.05×,
minimum 0.9855× over 306 active shapes per device. Softmax 1.331×, 878/882 ≥1.05×, minimum
1.0108×. Sigmoid 1.255×, 1253/1260 ≥1.05×, minimum 0.9855×. 11 active cases missed 1.05×, 1
below parity. 5070 Ti K1 flags=0 input=0, 5070 Ti K10 flags=4 input=10, 5090 K1 flags=0
input=0, 5090 K10 flags=4 input=10, Quadro GV100 K10 flags=4 input=10. The slowest was 5090,
E512 T8 K10 flags=4 input=10, 4.800 → 4.872 µs.

Ten unchanged shapes per device took 8.064 → 8.065 µs, 1.000× paired, 0/70 ≥1.05×, minimum
0.9977×. Separate selection T17/32/128 on 7 boards took 3.466 → 3.465 µs, 1.000× paired,
0/1386 ≥1.05×, minimum 0.9572×. These controls measure possible regressions, and do not count
as wins.

Other entry points keep the same routing policy. The 14 pre-existing entry points in these
objects had matching disassembly on SM120a. On SM89 four standalone selection widths differed
in generated instructions despite identical register counts. The standalone E1024 K32 T17
sigmoid control with bias and scales lost over 1% on 3060 0.9572×, 4060 Ti 0.9765×, 4070 Ti
0.9877×, 4090 0.9625×. This input sits outside the new dispatch.

Private replays of 18 captured 48-layer routing batches. 4.458 → 3.221 µs, 1.388× paired,
18/18 ≥1.05×, minimum 1.3573× per launch. The softmax order check accepted 4699/4704 rows and
all rows in 859/864 layers. All others used the full keys. The alternative 9-bit id window
covered 241/4704 rows.

Qwen3.8 Flash-Next Q2_0, 4070 Ti Super, 48 calls per replay. At four streams the main
graph took 554.580 → 201.297 µs (2.755×). Across the five groups the median paired
ratio was 2.444×, 5/5 ≥1.05×, minimum 2.3451×. 578/578 candidate replays matched all four runs. 578/578
occurred in groups reaching 1.05×. Unprofiled requests (ABBA) matched 2/2 output hashes and
counters. Steady generation per step measured C1 1.0095×, C4 1.0122×, C8 1.0074×. Prompt
ratios were 0.9998×, 1.0004×.

The Qwen run and capture replay used the earlier softmax entry point. Its 8- and 16-warp
machine instructions match the final softmax entry point in separate local SM89 and SM120a
object builds. These graph sums include scheduling and cache effects. Isolated warm launches
showed a smaller benefit. No real sigmoid model was exercised.

SM89 uses 128 registers in the softmax kernels. The sigmoid kernel uses 168 at eight warps and
128 at sixteen, where ptxas reports a 32-byte stack frame, 128 bytes of spill stores and 32 of
spill loads. SM120a uses 74–87 registers without spills. The compile-time split preserves the
original score order and one warp per token.

An earlier sigmoid score store avoided the SM89 spill, but achieved only 1.001×, 26/720
≥1.05×, minimum 0.9669× relative to the faster of baseline and the selected implementation
across 4 devices. Retain the later store.

### Keep the original standalone selector's compiled schedule

The fused route shares select_token_lanes with standalone selection.
Even with identical register counts, four standalone entry points
differ on SM89 after adding the wide path. The E1024 K32 T17
sigmoid guard lost 2–4% in two rounds on Ampere and Ada. Try moving
the wide kernel definition below the original dispatch so the same
entry points instantiate in their original order. Check whether a
separate translation unit is necessary to isolate the wide code.
Do not change any policy or generated arithmetic for the guard.
Predict identical machine code without a performance tradeoff if
the relative instantiation order is the cause. Check disassembly
on SM89 and SM120a before spending any GPU time on this control.

#### Restoring the original separate selection code

The earlier combined version reached 5.754 → 4.384 µs, 1.292× paired, 2437/2448 ≥1.05×,
minimum 0.9855× over 8 boards. Adding two default pointer arguments to select_token_lanes
changed four standalone kernel instruction streams on SM89. The separate E1024 K32 T17 sigmoid
with bias and scales reached 3060 0.9572×, 4060 Ti 0.9765×, 4070 Ti 0.9877×, 4070 Ti Super
0.9795×, 4090 0.9625×, 5070 Ti 1.0000×, 5090 1.0003×, Quadro GV100 1.0009×. A second seed
confirmed losses on 3060 0.9584×, 4060 Ti 0.9748×, 4090 0.9669×.

Moving the wide kernel definition did not restore the standalone machine code. A variadic
parameter list keeps the original parameter count for every old instantiation. The
compile-time assertion requires exactly two pointers for the new path and none for existing
callers. With CUDA 13.2, cuobjdump -sass gave the same instruction lines for all 14 original
kernels as master and all four added kernels as the earlier combined version, each on SM75,
SM86, SM89, SM90a and SM120a. This check compares each entry point separately and does not
guarantee identity with another compiler.

After the correction, the same separate E1024 K32 T17 case measured 3060 1.0006×, 4060 Ti
0.9986×, 4070 Ti 1.0015×, 4090 1.0022×, 5070 Ti 0.9999×, 5090 0.9998×, Quadro GV100 1.0000×.

Direct comparison with 2206ee76a, 7 GPUs, 5.760 → 4.441 µs, 1.286× paired, 2132/2142 ≥1.05×,
minimum 0.9879× over 306 active shapes per device. Softmax 1.329×, 879/882 ≥1.05×, minimum
1.0278×. Sigmoid 1.255×, 1253/1260 ≥1.05×, minimum 0.9879×. 10 active cases missed 1.05×, 1
below parity. 5070 Ti K1 flags=0 input=0, 5070 Ti K10 flags=4 input=10, 5090 K1 flags=0
input=0, 5090 K10 flags=4 input=10, Quadro GV100 K10 flags=4 input=10. The slowest was 5090,
E512 T8 K10 flags=4 input=10, 4.809 → 4.867 µs.

Ten unchanged shapes per device took 8.045 → 8.048 µs, 1.000× paired, 0/70 ≥1.05×, minimum
0.9977×. Separate selection T17/32/128 on 7 boards took 3.466 → 3.466 µs, 1.000× paired,
0/1386 ≥1.05×, minimum 0.9889×. These controls measure possible regressions, and do not count
as wins.

Plain E512 K10 softmax across all tested distributions and batch sizes gave 4.752 → 3.722 µs,
1.367× paired, 294/294 ≥1.05×, minimum 1.1599×. Input 0 is bounded uniform, input 10 assigns
+40 to K−1 experts and −40 to all others. Flag 0 is normalized softmax and flag 4 normalized
sigmoid, both without auxiliary arrays.

Timing protocol remains the same. This seven-device rerun used seed 64775 and compared the
retained translation unit directly with 2206ee76a. The real Qwen and earlier capture checks
above exercised the same softmax machine instructions. The separate control covers 198 timed
shapes per board plus 100 correctness cases.

### Use per-warp hit masks for the next layer's expert prestage plan

- **Regime.** A prestage scans the next layer's relocation table in increasing
  expert ID. The plan reads hit status once to rank misses, then reads it
  again to fill the selected slots. A CUDA CTA of 256 lanes covers many
  complete production layers, including banks of 128 and 256 experts.
- **Prediction.** Rank cold experts by warp ballot and a prefix of eight
  popcounts. Keep the table choice and all six or nine plane addresses in
  the same order. Expect 10% or more for a single wave of expert IDs.
- **Acceptance.** Compare all slot IDs, pointers, order, count and untouched
  entries against stock and a scalar CPU planner for partially resident,
  held and absent caches. Keep cases beyond capacity and above 256 experts
  as controls. Require 5% geomean on two GPU families and a fresh seed.
  Time only scheduling, with no transfer or serving claim.

- **Confirmation plan.** The ballot plan won at 32 through 256 experts.
  Include incomplete warps and more than a CTA of experts in the timing
  sweep. Compare one CTA of 256 to the original for at most 256 experts.
  Keep the existing method for larger banks and check its controls.
- **Measured.** Final operator comparison across 4 boards in the selected regime,
  1.205x, 720/720 at 1.05x or better, 0 below 1.0x, minimum 1.068x. The weakest cell was RTX 4070 Ti plan9h0 K=256, rows=256.

### AG. MoE expert offload: prefill prestaging beside the next layer's attention (#1578, PR #1580)
- **Regime.** Generic MoE under `--expert-offload`, a prefill-width call (at least 8 assignments an
  expert: nearly every routed expert) whose layer misses a large share of its experts (cache well
  under the routed bytes); every card. Not in the gap map: the offload is not in its exam.
- **Law.** A prefill chunk pays, per MoE layer, `copy = missed bytes / link rate` (the misses are
  nearly the layer's uncached experts; 22-23 GB/s on RTX 4090/5090, the same by DMA) and then its
  compute, in series: `sum(copy_L + A_L + M_L)`, A the layer's attention, norms and router, M its
  expert stages. nsys, RTX 4090, Qwen4-35B-A3B UD-IQ3_XXS, 6 GiB cache, one 21K-token prompt:
  5838 ms of kernels, `stage_copy_kernel` 3858 ms (66 %), the rest 1980 ms (about 1.4 s A, 0.6 s
  M). Copying layer L + 1's misses while A_{L+1} runs makes it `sum(max(copy_{L+1}, A_{L+1}) +
  M_L)`: here 5838 - 1400 = about 4440 ms, prefill +31 %. The share A takes of the copy sets the
  gain: more where the copy is short against the attention (a larger cache, a faster link), less
  where it dominates.
- **Variant.** `prestage_plan_kernel` (one CTA: the next layer's uncached experts, in id order, into
  the staging's slots, and the map expert -> slot) and the existing `stage_copy_kernel` on a few
  CTAs (SMs / 8) of a high-priority copy stream, forked after the call's expert stages are launched
  (the staging is free past the fork) and joined before the next layer's staged call, whose plan
  marks those experts prestaged and copies none. The staging is the bank: no Device memory more.
  A first variant with a second bank (overlapping the layer's own expert stages too) cost the
  automatic cache that bank.
- **Prediction (written in `NIGHTLY_prediction.md` before each A/B, not frozen in an entry).** Two
  banks: prefill +35-50 % at a fixed cache; under auto, the cache one bank smaller, decode -2..-4 %,
  prefill +20-40 %. One bank: the cache and chats unchanged (within 1 %), prefill +15-25 %.
- **Acceptance.** Exact: the prestaged experts are the bank's bytes (`ninferno_moe_test`: a
  two-layer case on the relocated banks, the second layer's output bit-equal at every case's
  widths), served texts' md5 equal to the base's; no chat cell below the base past its spread.
- **Measured** (same base 4e8b60193, one worktree path, 22K-token prompt, tok/s):

  | card, model, cache | prefill base | two banks | one bank | C1 chats base / one bank |
  |---|---:|---:|---:|---:|
  | RTX 3060, Qwen4 Q4_K_M, auto | 1604 | 2119 (cache -562 MiB, chats -6/-7 %) | 1953 (+22 %) | 70.5 / 70.4 |
  | RTX 5070 Ti, Qwen4 Q4_K_M, 6 GiB | 3797 | 5018 (+32 %) | | |
  | RTX 5070 Ti, Qwen4 Q4_K_M, auto | 4404 | | 5306 (+20 %) | 169.7 / 170.1 |
  | RTX 5070 Ti, Gemma 4 26B IQ3_XXS, 2 GiB | 5037 | | 5976 (+19 %) | 108.5 / 108.4 |
  | RTX 3090, Qwen4 Q4_K_M, 4 GiB | 2519 | | 3522 (+40 %) | 82.8 / 83.2 |
  | RTX 5090, Qwen4 IQ3_XXS, 8 GiB | 8611 | 11221 (+30 %) | | |
  | RTX 5090, Qwen4 Q4_K_M, 8 GiB | 5603 | | 5937 (+6 %) | 186.3 / 186.1 |
  | RTX 5090, Qwen4 Q4_K_M, auto (19.7 GiB) | 16279 | | 17129 (+5 %) | 473.6 / 474.5 |
  | Quadro GV100, Qwen4 IQ3_XXS, 8 GiB | 1080 | | 1149 (+6 %) | 87.2 / 87.2 |

  Two banks missed their fixed-cache prediction low (+30/+32 against +35-50) and cost the auto
  cache as predicted, more in chats than predicted (-6/-7 against -2..-4); one bank met its
  prediction on three cells and beat it on the 3090 at 4 GiB (+40 %, above +15-25: the copy at
  4 GiB is the longest, and the attention there hides more of it than the 4090 profile's share)
  and fell under it on the 5090 (+6 %: its attention is short against a copy at the same ~22 GB/s,
  so it hides little; the second bank, hiding the expert stages too, gave +30 % there) and on the
  GV100 (+6 %: PCIe 3, a copy twice as long against the same attention).
- **Decision.** One bank, on under `--expert-offload` (no option). Open: the second bank where the
  cache has room for it (a fixed cache, or one already holding every expert), and layer-major
  prefill (one staging a layer a prompt).

### Publish a prestaged call's tables with fixed plane offsets

- **Regime.** Wide MoE calls can consume a bank that the previous layer
  already staged. The last step of this plan walks six or nine planes for
  every live expert and computes a full prefix for three optional counters.
- **Prediction.** Unroll the small plane loop, resolve source table entries
  and slot addresses independently, and take only the needed counts for
  statistics. Expect 10% lower latency. Compare the unrolled loop alone.
- **Acceptance.** Require identical live and inactive pointers, counters,
  headers, untouched storage and a host oracle. Check held, staged,
  uncopied and absent planes across two or three banks, with and without
  counters. Time only the consume launch. Require 5% geomean on two GPU
  families and hold out sizes and a fresh seed before publication.

- **Confirmation plan.** Use direct plane addresses and count reductions
  together for at most 256 experts. Include partial warps and non-round
  assignment counts, with a separate seed. Check the original fallback
  on larger banks. Time with counters enabled as in the runtime cache.
- **Measured.** Final operator comparison across 4 boards in the selected regime,
  1.110x, 894/1080 at 1.05x or better, 0 below 1.0x, minimum 1.003x. The weakest cell was RTX 3070 use9h100 K=175, rows=1400.

### Store a masked tile using BF16 order through the final vote

- **Regime.** Partial sampling for ordinary decode and speculative verification, mask-only
  columns with half the bits set or a full mask. Support 5 through 64 and 131072 through 262144
  logits.
- **Counted law.** A pure mask cannot change any score except to minus infinity. Keep the
  existing compact BF16 order at all support sizes. An earlier multi-rank-only variant slowed
  the singleton control by 5% on one GPU. For a singleton use a 32-bit block vote on the same
  pair of keys as the unmasked ordinary sampler instead of widening to FP32 keys.
- **Prediction.** Expect 15 to 35% lower time on dense masks. Independently test singletons,
  sparse masks, bias and no mask. The empty-tile path is independent of this change.
- **Check.** Check every active key against the original and a host partial sort, including both
  NaN signs, signed zero, incomplete tiles and padding bits, counters and workspace boundaries.
  Test both samplers separately and with the preceding empty-tile patch. Require exact results
  and a conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
- **Measured.** Confirmation on 3 GPUs gave 40.549 to 24.111 us, 1.682x paired and 1.676x
  against the faster stock repeat. 540/540 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.270x on RTX 5070 Ti at `248077_0_1_4_20`. Other confirmation
  groups include biased 0.995x paired and 0.991x strict (421/540 slower, minimum 0.915x),
  plain 1.003x paired and 0.997x strict (140/270 slower, minimum 0.897x), singleton 1.090x
  paired and 1.081x strict (134/576 slower, minimum 0.857x), sparse 1.781x paired and 1.775x
  strict (0/810 slower, minimum 1.325x).

### Publish a prestaged call's tables with fixed plane offsets

- **Regime.** Wide MoE calls can consume a bank that the previous layer
  already staged. The last step of this plan walks six or nine planes for
  every live expert and computes a full prefix for three optional counters.
- **Prediction.** Unroll the small plane loop, resolve source table entries
  and slot addresses independently, and take only the needed counts for
  statistics. Expect 10% lower latency. Compare the unrolled loop alone.
- **Acceptance.** Require identical live and inactive pointers, counters,
  headers, untouched storage and a host oracle. Check held, staged,
  uncopied and absent planes across two or three banks, with and without
  counters. Time only the consume launch. Require 5% geomean on two GPU
  families and hold out sizes and a fresh seed before publication.

- **Confirmation plan.** Use direct plane addresses and count reductions
  together for at most 256 experts. Include partial warps and non-round
  assignment counts, with a separate seed. Check the original fallback
  on larger banks. Time with counters enabled as in the runtime cache.
- **Measured.** Final operator comparison across 4 boards in the selected regime,
  1.110x, 894/1080 at 1.05x or better, 0 below 1.0x, minimum 1.003x. The weakest cell was RTX 3070 use9h100 K=175, rows=1400.

### Publish rounded DFlash2 prefix keys and FP16 values directly to a BF16 ring

In Qwen3.8 27B traces on five boards, the per-layer context path for
DFlash2 shows five D128 plain RMSNorm calls, five single-K full-head
rotations and five BF16 cyclic prefix copies in the same graphs.
Each group of three takes about 3–5 µs per layer. Try one CTA per live
column, one warp per head, normalizing the projected key with the exact
D128 reduction order. Keep the BF16 boundary after the norm and again
after RoPE. Convert the value with the existing saturating FP16 helper.
Store directly to the existing ring address. Avoid reading skipped
columns. Test preloading operands, phase sharing and register pressure.

Target a 25–45% latency reduction for the three operations combined at
8–32 columns. Expect less on long grids if the FP64 phase work dominates.
Include low and high positions, ring wrap, empty and partial counts,
shuffled selectors, padded ring storage, shared weights, odd widths,
and finite values around FP16 limits. Compare every cache byte, including
untouched storage. Keep ordinary G64 DFlash (#2001), Dense bias and
rotation (#1996), paged storage, two-head and D64 paths unchanged. Earlier
#1930 handles projected MMA context heads with other rounding boundaries.

An initial attempt failed on a 5090 at width 7, batch 3. In the high half, compiler
contraction rounded the other product first. One BF16 word changed from 3d16 to 3d15. Explicit
fmaf with the same product order as standalone RoPE fixed it. The corrected screen on 7 GPUs
ranged from 1.914× with early operand loads alone to 2.222× for all eight heads, coalesced
frequency reads, replicated inverse and early V store. Four and two heads per CTA reached
2.150× and 2.088×.

Against the three separate calls at 2206ee76a on 7 GPUs, 18 mirrored rounds of 20 operations.
Across 41 shapes per GPU, 3.812 → 1.741 µs, 2.221× paired, 287/287 ≥1.05×, minimum 1.6569×. At
8–32 allocated columns with capacity 2048, 3.570 → 1.637 µs, 2.243× paired, 112/112 ≥1.05×,
minimum 2.0562×. Each run also checked 22 edge cases. Every byte of the cache, untouched slots
and guards matched. Use one warp per head, one CTA per live column, two BF16 key roundings and
the existing FP16 value conversion. Scope is the single cyclic D128 eight-head DraftRope path.

Qwen3.8 27B model groups, 18.416 → 8.664 µs, 2.069× paired, 20/20 ≥1.05×, minimum 1.7971×.
722/740 candidate replays matched across four runs and 722/722 belonged to groups reaching
1.05×. 8 graph signatures failed the full match. All 8 unprofiled checks matched hashes and
counters. These measurements do not establish an end-to-end speedup.

### Give each FP16 expert superblock a warp of its own

- **Regime.** The grouped FP16 activation copy at K of 256 to 4,096 visits one token per warp,
  first to find its peak then to write FP16 quartets in operand order. A warp scans K / 256
  chunks twice and moves 4K bytes through shared memory. The four concurrent staging rows cost
  16 KiB at K=2,048 and 32 KiB at 4,096.
- **Prediction.** Give each 256 values a warp. Each lane keeps its eight values live across a
  reduction of 1 to 16 peaks. Only one 32-bit word per warp goes to shared memory. Two shuffles
  complete the permutation of nonadjacent quartets. The one barrier also protects in-place Down.
  Expect 20% at K >= 2,048 and 10% at 512, with smaller gains when the row exceeds L2 in total.
- **Acceptance.** Against the present launch and an identical repeat, require at least 1.05x
  geometric mean on at least two GPUs. Compare every byte, including aliases, padding, signed
  zeros and nonfinite rows. Check the finite results independently on CPU. Exercise each
  permutation and probe an alternative of two 8-byte requests. Report individual regressions.
  Only the preparation is timed.

- **Confirmation plan.** The exploratory screen of complete superblocks and paired loads gave
  similar overall results for both candidates. Use one load for adjacent quartets and two
  direct quartet loads otherwise (D), which needs no cross-lane exchange. Include every original
  cell, plus K=2,304 and new lengths. Test the proposed production body on fresh inputs and
  keep the acceptance above. In-place copies run once after reset and separate copies in batches
  of eight with a reset before each graph. Include copy-only timing, without reset, not prefill.

- **Revised dispatch after the first confirmation.** Unconditional D lost cells at short widths
  and streaming sizes. Keep the existing implementation below 16 KiB of staging per original
  CTA (eight superblocks), and if the sum of the padded input and output sizes exceeds the
  device's L2. These two limits use shared staging and cache capacity, with no board lookup.
  Expect at least 1.15x geometric mean on the selected widths. Repeat all widths and lengths
  including the fallback with a fresh seed and also time in-place 2,048-wide copies. Distinguish
  D (selected) from F (identical original path). Report the unguarded experiment as well.
- **Scope after the alias stress.** Down at K=2,048 had 9 cells with >5% regression on RTX 4090.
  Restrict the dispatch to the stages with a separate destination. Keep the two physical guards.
  Recheck on another seed. Group D and F results separately, and show dispatch coverage.
- **Cache headroom.** Counting only the two planes lost 17% at exactly 32 MiB on the 4060 Ti
  and 8% at exactly 64 MiB on the 5080. Count the scale as well and reserve one activation-sized
  buffer for concurrent live traffic. Test the final predicate below and above its calculated
  boundary without fitting per-board thresholds. Compare fresh data and preserve all results.
- **Measured.** Final operator comparison across 6 boards in the selected regime,
  1.386x, 1456/1480 at 1.05x or better, 0 below 1.0x, minimum 1.004x. The weakest cell was RTX 4070 Ti X K=2048, rows=4093.

### Rank CPU-assisted MoE misses in parallel

- **Regime.** A CPU-assisted, mapped-mailbox dispatch sorts misses by
  insertion on lane zero before deciding which assignments stay on
  PCIe and which fit the CPU mailbox. The GPU also emits scalar BF16
  activations to mapped host memory.
- **Prediction.** Compute each miss rank in parallel against the compact
  list, after the victim scratch is dead, and retain the serial capacity
  decisions in exactly the original order. Test paired 16-byte writes
  independently. Expect 10–40% lower planning cost for 32–256 misses,
  5–10% from packet writes on long activation transfers.
- **Acceptance.** Use real host-mapped pinned memory and a stable CPU
  reference for plan, entries, table pointers, assignments, weights,
  activation payload and sequence words. Require at least 5% on two
  GPU families with a separate seed. Count regressions and keep sparse
  and small calls where they perform best.
- **Confirmation.** Change the expert counts, assignment distribution,
  widths and seed. Give rank and transfer a separate baseline comparison
  as well as a joint measurement. Check odd widths, pressure over 64
  assignments, zero and full PCIe shares and admitting calls that claim
  free cache slots. Include empty CPU submissions as controls.
- **Selected.** Only the parallel rank from the joint screen.
- **Measured.** Final operator comparison across 4 boards in the selected regime,
  1.489x, 2333/2364 at 1.05x or better, 0 below 1.0x, minimum 1.014x. The weakest cell was RTX 5080 box6k16e96p64d8c0a64m16 K=5120, rows=16.

### Give each FP16 expert superblock a warp of its own

- **Regime.** The grouped FP16 activation copy at K of 256 to 4,096 visits one token per warp,
  first to find its peak then to write FP16 quartets in operand order. A warp scans K / 256
  chunks twice and moves 4K bytes through shared memory. The four concurrent staging rows cost
  16 KiB at K=2,048 and 32 KiB at 4,096.
- **Prediction.** Give each 256 values a warp. Each lane keeps its eight values live across a
  reduction of 1 to 16 peaks. Only one 32-bit word per warp goes to shared memory. Two shuffles
  complete the permutation of nonadjacent quartets. The one barrier also protects in-place Down.
  Expect 20% at K >= 2,048 and 10% at 512, with smaller gains when the row exceeds L2 in total.
- **Acceptance.** Against the present launch and an identical repeat, require at least 1.05x
  geometric mean on at least two GPUs. Compare every byte, including aliases, padding, signed
  zeros and nonfinite rows. Check the finite results independently on CPU. Exercise each
  permutation and probe an alternative of two 8-byte requests. Report individual regressions.
  Only the preparation is timed.

- **Confirmation plan.** The exploratory screen of complete superblocks and paired loads gave
  similar overall results for both candidates. Use one load for adjacent quartets and two
  direct quartet loads otherwise (D), which needs no cross-lane exchange. Include every original
  cell, plus K=2,304 and new lengths. Test the proposed production body on fresh inputs and
  keep the acceptance above. In-place copies run once after reset and separate copies in batches
  of eight with a reset before each graph. Include copy-only timing, without reset, not prefill.

- **Revised dispatch after the first confirmation.** Unconditional D lost cells at short widths
  and streaming sizes. Keep the existing implementation below 16 KiB of staging per original
  CTA (eight superblocks), and if the sum of the padded input and output sizes exceeds the
  device's L2. These two limits use shared staging and cache capacity, with no board lookup.
  Expect at least 1.15x geometric mean on the selected widths. Repeat all widths and lengths
  including the fallback with a fresh seed and also time in-place 2,048-wide copies. Distinguish
  D (selected) from F (identical original path). Report the unguarded experiment as well.
- **Scope after the alias stress.** Down at K=2,048 had 9 cells with >5% regression on RTX 4090.
  Restrict the dispatch to the stages with a separate destination. Keep the two physical guards.
  Recheck on another seed. Group D and F results separately, and show dispatch coverage.
- **Cache headroom.** Counting only the two planes lost 17% at exactly 32 MiB on the 4060 Ti
  and 8% at exactly 64 MiB on the 5080. Count the scale as well and reserve one activation-sized
  buffer for concurrent live traffic. Test the final predicate below and above its calculated
  boundary without fitting per-board thresholds. Compare fresh data and preserve all results.
- **Measured.** Final operator comparison across 6 boards in the selected regime,
  1.386x, 1456/1480 at 1.05x or better, 0 below 1.0x, minimum 1.004x. The weakest cell was RTX 4070 Ti X K=2048, rows=4093.

### AH. MoE expert offload: file-resident layers' misses fetched by host readers (#1574, PR #1586): built before its entry
- **Regime.** Generic MoE under `--expert-offload` where the host cannot pin every routed layer's
  banks (RAM below the routed bytes plus the rest of the start's pinned memory): the last routed
  layers' banks stay in the artifact (`Residency::Remote`). Every card; Qwen4 only. Not in the gap
  map: the offload is not in its exam.
- **Law.** Such a layer's call cannot read a miss in place (no host copy of the bank). Its misses
  cost a host round trip, `wake + misses x bytes / page-cache read rate + done`, then the usual copy
  at the link rate from a mapped bounce. A call with no miss costs nothing more. Measured on an
  RTX 3060 with 20 of 41 layers in the file (Qwen4 UD-Q4_K_M, 5 GiB cache): 1738 us per fetched call
  at 10.4 experts per call (prefill-heavy), about 12 GB/s of page-cache reads with 4 readers.
- **Variant.** `stage_plan_kernel` writes the call's missed experts (by copy index) and the layer
  into a mapped mailbox (`host_moe::FetchBox`), then the sequence word. The readers
  (`models::ExpertFetch`: a spinning leader, 4 workers) `pread` each miss's planes into the bounce
  slot of its copy index and write the done word. `stage_copy_kernel` waits on it (traps after
  about 10 s) and copies from the bounce as from a mapped bank. No in-place read, no prestaging, no
  CPU experts for such a layer.
- **Prediction (written in `NIGHTLY_prediction.md` before the A/B, not frozen in an entry).**
  Bytes equal to the pinned path. C1 -10..-25 % at 20 file-resident layers, -20..-45 % at 41.
- **Acceptance.** Exact: the served texts' md5 equal at 0, 20 and 41 file-resident layers
  (`--expert-file-layers`); `ninferno_moe_test` (a file-resident layer answered by a host thread,
  two passes bytewise) and `ninferno_expert_fetch_test` (two layers of different slots, a read
  across a continuation part).
- **Measured** (tok/s at C1 / C4, md5 equal in every row):

  | card, model, cache | pinned | 20 layers in the file | 41 layers |
  |---|---:|---:|---:|
  | RTX 5090, Qwen4 UD-Q4_K_M, 8 GiB | 193.5 / 165.8 | 105.3 / 87.8 | 80.2 / 63.8 |
  | RTX 5070 Ti, Qwen4 UD-Q4_K_M, 6 GiB | 121.9 / 112.1 | 70.8 / 62.5 | 53.9 / 44.9 |
  | RTX 3060, Qwen4 UD-Q4_K_M, 5 GiB | 70.6 / 74.5 | 47.3 / 45.2 | |

  The speed missed its prediction low (-33..-46 % at 20 layers against -10..-25 %): the round
  trip, not the read, sets a decode call's cost. The real case starts where it used to refuse:
  RTX 2080 Ti with 30 GB of RAM, Qwen4 UD-IQ3_XXS, `auto`: 17 of 41 layers in the file, 30.2 / 24.8
  tok/s.
- **Decision.** Kept: it lets a model start that did not. Open: the readers' wake latency and
  prefetch of the next layer's likely misses, and the copy engine for the bounce (#1585).

### Coalesce per-lane frequencies in fused text D256 QK normalization and rotation

In the merged #1796 path every warp uses all 32 text frequencies.
Unlike a broadcast, these 32 constant-space addresses can serialize.
One aligned 128-byte read-only global table could service the same
addresses in four sectors. Test that change with and without moving
the position and frequency loads ahead of the inverse RMS reduction.
Keep the existing BF16 rounding, sincosf, ownership of angles by paired
lanes and three warps per CTA. Separately test doing the independent
sincosf work between input loads and reduction, an all-lane RMS tree,
and retaining converted pairs until normalization. Inspect SASS for
table placement, register use, spills and the load schedule.

Expect 5–15% on small grids with 16Q/2K and 24Q/4K, potentially less
on larger grids if cached loads lose to the constant path or if longer
register lifetimes cost occupancy. Exercise all five geometries, full
and partial CTAs, short and long positions including large-angle
reduction, and verify all Q and K output words plus guards against
master before timing. Leave standalone RoPE, MRoPE, vision and DFlash
unchanged. This is separate from sharing angle work in #1796, packing
standalone heads in #1800, and DFlash phase sharing in #1930.

Initial ten-way screen on 9 GPUs. The table change alone measured 1.161×, 418/468 ≥1.05×.
Moving only the position and frequency loads earlier gave 0.995×. Earlier sincosf with the new
table gave 1.188×, 404/468 ≥1.05×. Also using an all-lane sum and retaining converted pairs
reached 1.205×, 413/468 ≥1.05×. Keep the table change alone for the widest coverage and
unchanged arithmetic.

Direct comparison against 2206ee76a, 8 GPUs, 18 mirrored rounds of 24 calls. For T≤32 with
16Q/2K and 24Q/4K, 1.706 → 1.471 µs, 1.151× paired, 210/224 ≥1.05×, minimum 0.9237×. Across
all five geometries at T1–1024, 2.052 → 1.795 µs, 1.135× paired, 579/696 ≥1.05×, minimum
0.9237×. Every BF16 word and guard matched. Some Volta and streaming cases missed the 5%
threshold. RTX 3060, 24Q/4K at T24, reached only 0.9237×. Repeating with two and twelve
rotating buffers gave 1.2694× and 0.9255×. The working set matters. The kernel cannot infer
reuse from T alone.

Qwen3.8 27B matched model groups, 32.812 → 26.456 µs, 1.235× paired, 20/20 ≥1.05×, minimum
1.1230×. 721/736 candidate replays matched across four runs and 721/721 belonged to groups
reaching 1.05×. 6 graph signatures failed the full match. All 8 unprofiled Qwen3.8 27B checks
matched hashes and counters. These measurements do not establish an end-to-end speedup.

Bypass control on a 4070 Ti Super. Qwen3.8 Flash-Next GSQ-RCO Q2_0 exceeded available VRAM in
the first attempt. With expert offload, four file layers, a host table and speculation off,
C1/4/8 and 128 requested tokens at context 4096, all 12 traces used generic RoPE and QSA
prepare with zero D256 calls. Together the untouched operators took 60.559 → 61.232 µs, 0.997×
paired over 5 matched signatures (578/581 candidate replays). The minimum was 0.9304×. This
control is excluded from all D256 speedup counts.

### Select the bar seeds with a warp merge tree

- **Regime.** BF16 output head with a bound, sampled columns, 2 to 64 candidates.
- **Counted law.** Each of 256 threads holds four ordered keys. Comparing each against all 1024
  costs 1048576 integer comparisons per column. Sort two runs of 64 in a warp, keep the winning
  half, then merge eight lists. A 10-bit inverse slot already in the key retrieves the seed row.
- **Prediction.** Fewer than 36 compare/exchange layers per candidate. Expect 10 to 30% off the
  full bar kernel, with little impact at cap one.
- **Check.** Measure the full bar kernel. Check seed order against a CPU sort, and every bar and
  norm against the prior kernel. Include greedy, ties, suppression, penalties and partial
  domains. Require exact results and at least 5% paired speedup on multiple GPUs in the stated
  regime. Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 38.890 to 23.918 us, 1.626x paired and 1.623x
  against the faster stock repeat. 360/360 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.180x on RTX 5070 Ti at `262144_3840_32_3_0`. Other confirmation
  groups include flush 1.252x (24/160 slower, minimum 0.750x), greedy 0.981x (115/120 slower,
  minimum 0.944x).

### Gather all ranks of a wide MoE combine in a single pass

- **Regime.** The standalone generic MoE combine when the current
  dispatcher picks the dynamic eight-rank loop. Above eight ranks its
  second batch starts after the first batch of weighted sums. Smaller
  common fan-ins also carry loop bounds. The specialized short strips
  and short eight-way pair kernel remain separate controls.
- **Prediction.** Expose all slot addresses and load independent expert
  packets together. Visit adjacent output columns of each token together.
  Four or two features per lane trade smaller packets for more CTAs,
  and up to sixteen ranks still fit in registers. Predict a 15–35%
  latency reduction for 9–16 ranks before the bandwidth limit, 5–15%
  for the smaller dynamic cases.
- **Acceptance.** Compare against the actual dispatcher including its
  short exchanges, in several epilogues and grid sizes. Require 5% or
  better against the faster of stock and its self-repeat across two
  families and fresh inputs. Check the complete output bytewise, with
  an ordered CPU FMA calculation, nonfinite data and guards.
- **Follow-up.** The wide gather stays important once there are
  enough CTAs to hide the extra batch. Keep it above the dispatcher's
  existing 96-CTA boundary. Test four-value packets on both sides,
  with the current eight-way specialization and 1–4 token high-fan-in
  exchange left untouched. Include every fan-in from 1 through 16.
- **Confirmation.** A separate seed and a denser set of packet tails,
  all six epilogues and device-side dependencies for correctness.
  Time four epilogues on fresh dimensions and preserve the original
  control cases outside the 96-CTA boundary.
- **Measured.** Final operator comparison across 4 boards in the selected regime,
  1.359x, 4057/4144 at 1.05x or better, 1 below 1.0x, minimum 0.987x. The weakest cell was RTX 4060 Ti top2f0 K=3584, rows=13.

### Select the bar seeds with a warp merge tree

- **Regime.** BF16 output head with a bound, sampled columns, 2 to 64 candidates.
- **Counted law.** Each of 256 threads holds four ordered keys. Comparing each against all 1024
  costs 1048576 integer comparisons per column. Sort two runs of 64 in a warp, keep the winning
  half, then merge eight lists. A 10-bit inverse slot already in the key retrieves the seed row.
- **Prediction.** Fewer than 36 compare/exchange layers per candidate. Expect 10 to 30% off the
  full bar kernel, with little impact at cap one.
- **Check.** Measure the full bar kernel. Check seed order against a CPU sort, and every bar and
  norm against the prior kernel. Include greedy, ties, suppression, penalties and partial
  domains. Require exact results and at least 5% paired speedup on multiple GPUs in the stated
  regime. Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 38.890 to 23.918 us, 1.626x paired and 1.623x
  against the faster stock repeat. 360/360 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.180x on RTX 5070 Ti at `262144_3840_32_3_0`. Other confirmation
  groups include flush 1.252x (24/160 slower, minimum 0.750x), greedy 0.981x (115/120 slower,
  minimum 0.944x).

### Split generic R64 rotation into eight-head tiles on short grids

- **Regime.** Qwen3.8-Flash-Next uses 24 Q and 2 K heads at D256.
  The fixed 24/4 and fused choices do not take this geometry. Preserve
  runtime frequencies, including MRoPE, YaRN and R64 vision.
- **Prediction before timing on a441c49ca.** A generic CTA loops over
  26 heads after the coefficient barrier. Issue both BF16 loads first,
  distribute one head per warp, and share the 32 dynamic coefficients
  across eight warps. Expect >1.3x on small 24/2 grids. Keep the existing
  kernel for up to four heads and beyond four tiles per SM in total.
- **Result.** Eight GPUs and 530 admitted cases, 2.599 to 1.637 us.
  All gained at least 5% over the default. The median gain over the
  fastest of eight equivalent launches was 15.67%, 489 cases at least
  5%. The worst forced comparison (-13.51%) reached +6.67% on repeat.
  24/2 gained 21.98% over the forced controls. The faster static
  frequency table changed BF16 bits. Keep both cosine contractions
  explicit to preserve overflow behavior on scaled inputs. Large 24/2
  grids lost 16.88% to forced controls and keep the original launch.
  These are operator timings on generated inputs.

### AI. The Qwen4 kernels at Qwen3.8-Flash-Next's geometry (#1590, PR #1592): built before its entry
- **Regime.** Qwen3.8-Flash-Next (`qwen4exp`) on every card. It has hidden 2560, 24 query heads
  over 2 KV heads (group 12), HC low rank 320 with the inject rows apart (F32 [streams, hc]),
  160-value PLE rows and 512 experts. Qwen4-35B-A3B's shapes (2048, 16/2, 256 merged, 128, 256)
  keep their kernels. Not in the gap map: the model is new.
- **Law.** No new law: each variant reuses its entry's kernel with the shape as a parameter.
  - HC mix (AB): the unfused form, two linears and the norm kernel, with the inject projection
    as one more small kernel: S x K FP32 dot products a token. They are bytes-bound, 4 x 10240 x
    4 B = 160 KiB of weight a mix.
  - QSA (AC): the union-sparse kernel's MMA rows are a tile's (token, head) pairs, so group 12
    fills 16-row groups across tokens. The rows a tile reads grow 1.5x with the heads; the keys it
    reads do not.
  - PLE (AD): the gather walks 160-value rows in two 128-lane passes, and the post kernel runs 10
    chunks a stream.
- **Variant.**
  - `inject_rows_kernel` (grid S x T). `qwen4_hc_mix` takes the unfused form for weights the
    fused kernels refuse: rank other than 256, or a separate inject.
  - `qsa_sparse_kernel<Group, RowGroups, WarpsD, Codec>`, with row groups 2 / 3 / 6 / 12 for 1-2
    / 4 / 8 / 16 rows at group 12; merge and rotation take the heads at run time.
  - Below the dense context (2051 keys), a head geometry without dense causal kernels selects
    every block and runs the union-sparse kernel. The dense kernels' token tile, 8 tokens x 12
    heads = 96 rows, exceeds their 64.
  - The PLE row width is read from the table (a multiple of 32, at most 512), the hidden width
    from the value (a multiple of 256).
  - A file-resident layer stages one slot per expert: its misses cannot be read in place, and the
    stage kernel trapped at 256 slots against 512 experts.
- **Prediction (written in `NIGHTLY_prediction.md`, not frozen in an entry).** Qwen4-35B-A3B
  served text md5-equal, speed within +-1 %: group 8 maps rows exactly as before, and D 128 / H
  2048 run the same loops. Flash-Next has no baseline: it starts and its text reads right.
- **Acceptance.** Exact for Qwen4-35B-A3B (md5 at C1 / C4, ABBA on the RTX 5090). The op tests
  run at both shapes against their oracles:
  - `ninferno_qwen4_hc_test`: rank 320 and inject apart, Auto through the public op, and fused
    refused for these weights;
  - `ninferno_qwen4_qsa_test`: 24 heads at BF16 / FP8 / INT8, W 1-16, prefill through the masked
    op, and below the dense context;
  - `ninferno_qwen4_ple_test`: H 2560 / D 160 gather in three formats, mapped, post chains,
    chunks and rounds;
  - `ninferno_qwen3_5_loading_test`: the geometry sets.
- **Measured.** Flash-Next UD-IQ3_XXS on the RTX 5070 Ti, `--expert-offload auto`, 61 GB host
  (42 of 49 layers file-resident, 2667 of 25088 experts in a 5.2 GiB cache): the first answer
  reads right, mtp:3 accepts 47.6 %, C1 decodes 6-8 tok/s.

  Qwen4-35B-A3B UD-IQ3_XXS on the RTX 5090, without offload, ABBA (base c84f5f944 against
  5a036ba12, one worktree path), tok/s at C1 / C4; md5 equal in every row:

  | arm | base | head | base | head |
  |---|---:|---:|---:|---:|
  | default (mtp) | 547.3 / 1086.2 | 547.6 / 1098.5 | 546.3 / 1091.2 | 546.6 / 1085.3 |
  | plain | 336.8 / 911.4 | 336.7 / 913.4 | 336.8 / 910.3 | 336.3 / 913.0 |

  Inside +-1 %, as predicted.
- **Decision.** Kept: Flash-Next starts where it was refused. Open: the dense causal kernels at
  group 12, a 24/2 instance whose token tile fits 64 rows, and a card with enough host RAM to pin
  the banks.

### Single-use warp sums for the Gemma 4 vector residual norm

Forecast from 2206ee76a before code. The Gemma 4 26B-A4B graph executes 30 one-branch and
30 two-branch residual vector calls on each pass. Width 2816 leaves 11 of the 16 warps with
vectors. #1902 trimmed live vector and output counts while preserving all 16 warps and every
barrier. Two sources of avoidable work remain.

* The block sums end in a barrier so their storage can be reused. Give the branch and final
  sums independent storage. End each reduction after reading the warp sums. The two-branch
  reduction already has its own storage. Compare scalar reads and contiguous float4 loads
  preserving the exact FP32 addition chain. Expect 5–15% for full single-vector blocks.
* Round short calls to whole warps instead of executing inactive warps. Either initialize
  virtual zero warp slots from the first warp, or compute only active sums in 128-thread
  quanta. Keep the 512-lane stride for all multiple-vector calls. Expect 5–20% at 1536–2816,
  subject to PDL overlap. Reject changes harming the full blocks.
* Compare against the registered compact forms on actual 1×2 and 2×1 branch/output calls,
  decode and verify, plus all other gain counts and width edges. Preserve early trigger,
  preloads, dependency wait, BF16 rounding and element ownership. Compare residual and output
  bytes and guards. Exercise PDL independently where available. Keep feature taps, wide calls
  and alignment fallbacks unchanged if coverage is incomplete.

### Live sums in the two-branch residual

The single-output dual branch grows from 58 to 82 registers in one SM89 trial when every
trailing barrier is removed. The two-output single branch benefits. Limit the change to
short single-vector rows spanning at most three quarters of the old block. Retain the
previous static vector count, output selection, PDL order and 512-lane stride for other
calls. Compare fixed CTA widths of 256 and 384 with all barriers, a barrier after just
the first (two-branch) reduction, or after the second. Also compare limiting registers
to keep two such blocks resident. Test both branches over the width range including 2048,
2056, 2816 and 3072. Expect 5–15% when the dual-branch live set stays near the original.
The reference is the published #1902 code. No device identities or measured cutoffs.

**Result against 2206ee76a.** On 10 GPUs with 22 mirrored rounds, the changed synthetic cells
reached 1.635 → 1.504 µs, median 1.081× paired, 969/1120 ≥1.05×, minimum 1.0000×. Unchanged
S0/S3 controls above width 2048 had median 1.000× and minimum 0.9564×. Every case passed an
exact byte comparison. A faulty initial host reset raced a nonblocking benchmark stream. We
discarded those timings. The rerun uses device copies ordered on the launch stream.

Keep the one-branch 256-thread form through width 2048. At widths up to 3072 only one and two
outputs use 384 lanes. Dual branches suffered from higher register use, and 384-thread
update-only and triple-output probes lost up to 4.1%. Keep those forms at 512, along with
feature taps. Preserve the existing compact eligibility rule.

On real 26B-A4B assistants and E4B, one-output groups reached 15/15 ≥1.05× (1.0799–1.3165×).
On RTX 4090 E4B at T1, 84 calls took 148.626 → 125.827 µs. The 26B two-output groups on RTX
5090 reached 0/10 ≥1.05× (0.9953–1.0085×) in two runs, one of them with the same S2 path under
an earlier dispatch. Unchanged controls span 0.9287–1.0078×, including a 4070 Ti Super T32
slowdown. Generated output hashes agreed for 10 prompt checks across four runs per
configuration. Decode step ratios span 0.9989–1.0053×. No request speedup claim.

### SparseMoE single-wave router, paired activation fragments

**Scope and evidence.** The Qwen4 35B-A3B NVFP4 8-stream graph on a 5090 runs 40
BF16 router calls in 227.6 µs on 2206ee76a. The one-wave rule and both original
kernel geometries come from #2082. This proposal keeps that rule and the long-grid
fallback. The new design groups adjacent K16 products into pairs, overlaps the last
four pairs with the next stage's copy, and uses the 48 KiB static shared budget.

**Counts.** Per warp and 2048 input columns, the current 32-token tile consumes 128
weight and 128 activation matrix-load instructions. A paired activation fragment
needs 64 x4 loads in place of 128 x2 loads. The same 128 products still update a
single FP32 accumulator in the same order. Across a block, two stages of 16 weight
and 32 activation rows at K256 take exactly 2 × 48 × 256 × 2 bytes. Each lane
issues 12 sixteen-byte packets per stage and 96 per traversal, the same traffic as
the K128 path. There are 16 block barriers instead of 32. Holding the last four
pairs in registers costs up to 48 extra registers per thread. It lets the copies
for K step n+2 start before the last eight dependent MMAs of step n. At larger
grids those registers, shared memory and the repeated weight traffic can cost a
second wave. Do not select the new path there or for synchronous staging.

**Forecast for independent validation.** Exploratory tile and load-order screens
preceded this entry. The 16-stage and 8-stage probes on short Ada rows took about
6.5 and 5.3 µs. A first-order estimate treating eight handoffs as exposed gives
0.15 µs per handoff, with the remaining 4.1 µs including issue and memory costs.
This is a screening estimate, not a fitted coefficient for the runtime. Before
building the final version or running the held-out ABBA, expect 1.10–1.40× over
the faster shipping MMA kernel for one-wave T18, 27 and 32. Expect 1.00–1.40×
near the wave edge. The copy overlap alone may add 0–5% over a bare K256 tile.
Check 3060, 3090, 4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti and 5090.
Use independent input sets, both rotated and cache-swept, T18–321. Require
bit-identical scores, including the 257th row and unchanged padding. Reject
a geometric mean below 1.05× on any GPU, a repeated loss over 2% in unchanged
controls or an unsupported launch. Confirm the kernel against the live NVFP4
model. No prediction for request time or unrelated model graphs.

**Measured results.** On 2206ee76a the K128 kernel beat the K64 option in all
316 eligible GPU, width and cache combinations in a fresh 31-width check on
eight GPUs. The two SM120a measurements use the production non-RDC build.
The new stage ran 1.248× as fast by geometric mean. Both the
median and the lower paired order statistic passed 1.05× in 312 combinations.
The four misses were warm widths 227, 264, 298 and 315 on the 5090
(1.009–1.038×). The smaller additional benefit over a K256 prototype
(1.022× geometric mean) is part of this one result. In 180 fallback
controls the smallest median ratio was 0.996×. Comparing the complete
instruction words for the K64 control caught an earlier code-generation
change from a common refill lambda. The explicit refills restore the
same words on all eight devices in the paired build.

Two eight-stream Qwen4 35B NVFP4 graph groups on a 5090 took 227.248 →
167.088 and 227.440 → 166.840 µs per 40 router calls in BAAB captures
with startup timing disabled. The groups have the same kernel signatures,
launch geometry and call counts apart from the K template argument.
Their replay frequencies differ. Graph spans changed by less than 1%.
The four-stream graph uses the existing SIMT kernel. The longer route
and the rest of the model are outside the speed claim.

### Stage generic FP8 row packets once across the scale barrier

- **Regime.** Generic FP8 row-scaled prefill, a CTA per activation row, on
  Blackwell. The peak and codes currently read the same row in two loops.
- **Prediction.** Retain 64-bit packets in registers at bounded depths.
  Hardware magnitude folds shorten both reductions. Expect 20–50% smaller
  pack times on rows up to 16 Ki values. A fold-only control separates
  peak reduction savings from source traffic.
- **Acceptance.** Byte check every code and scale, guards, zeros and nonfinite
  inputs versus stock, plus a CPU oracle on finite data. Require a 5%
  win on two devices, with a second seed and a stock self-race. Include
  weak cells and avoid changing dispatch on a repeatable regression.
- **Follow-up.** Replace divergent exits with zero-filled packets and
  predicate each store. Double the CTA width for rows over 4096 values
  so each thread retains at most eight packets. Leave rows over 16384
  values on the original code. Predict lower critical-path latency on
  long rows. Challenge the width transitions on independent batches.
- **Final comparison.** 1.335x, 639/660 at 1.05x or better, 2 below 1.0x, minimum 0.993x. Weakest RTX 5060 Ti fp8row K=12288, rows=1024.
- **Initial design.** 1.033x, 68/144 at 1.05x or better, 57 below 1.0x, minimum 0.575x. Predication replaced the early exits before confirmation.

### SparseMoE prefill, a two-row SIMT tile with separate encoder blocks

Qwen4 35B NVFP4 uses a 257 by 2048 BF16 projection for the router
and encodes the same hidden rows for expert MMA. #2080 has one CTA per
row and a serial strip of token pairs. X conversion repeats for every
router output. Splitting columns costs more weight traffic. Use two
rows per CTA and put column tiles in grid x to reuse weight sectors in
nearby blocks. The trailing 257th row is the shared gate. Keep all 256
threads on their original K slices, the same FMAs, the same lane-zero
shuffle tree and the same warp sum order. In the same grid, use one
separate CTA per two encoded tokens.

An exploratory scan over one through four rows, three through eight
columns, launch bounds and grid order found four columns at six CTAs
per SM strongest overall. At three four-column tiles the hot 5070 Ti
case lost 1–2%. Two six-column tiles removed that extra pass. Expect
1.05–1.45× on hot T13–16 across both native cards, stronger for a new
weight plane. Check random values, zeros, nonfinite values, the two
output planes and padding, exact router scores and graph replays.
Keep invariant execution and the MMA crossover unchanged.

### Bound wide FP16 preparation in exponent space and retain product packets

- **Regime.** The wide dense prefill activation CTA owns two token rows
  and emits the corresponding operand packets. Dynamic K currently
  feeds a powers-of-two loop, shared row exchange and unrolled scalar
  peak folds. The entire padded token unit must be written, even when
  one of a CTA's two tokens is absent.
- **Prediction.** Replace repeated exact halvings with a CLZ-derived
  exponent and drop intermediate peak conversions. Independently try
  direct packet gathers in register bands up to 8192 values, reducing
  two magnitudes per warp. Expect 5–12% on direct peak changes and
  10–30% before saturation on full short rows if gathers stay cacheable.
- **Acceptance.** Compare against stock, its repeat and alternate
  controls across all seven orders and column counts. Require 5% or
  better on multiple GPUs in a fresh run. Check actual FP16 bytes,
  scales, guards, flags, padding, exceptional inputs and independent
  CPU layout and conversion. Retain the shared-memory split contract.
- **Revision.** Shortest rows do too little work to pay for two peak
  reductions. With many token waves, traffic dominates the result and
  some shapes regress. Limit the register path to at least one full
  1024-element pass, no more than eight passes and at most two CTA
  waves at one CTA per SM. Check intermediate widths and edge counts
  that were not in the screening sweep. Include the preferred shared
  memory carveout used with programmatic dependents on newer GPUs.
- **Confirmation.** A second wave of eight register passes can
  regress at the upper edge. Keep only the two- and four-pass
  versions through K=4096. Check a fresh width and token sweep,
  time the real Q4_K wide tile after both preparations and check
  full projection output on random blocks and an exact constant
  matrix. The acceptance threshold applies to preparation alone.
- **Measured.** Final operator comparison across 3 boards in the selected regime,
  1.237x, 2649/2667 at 1.05x or better, 2 below 1.0x, minimum 0.973x. The weakest cell was RTX 5070 Ti activePO4C96 K=4096, rows=117.

### SparseMoE prefill, two-row SIMT tile results

In the final A/B against 2206ee76a, 61/64 case medians passed 1.05×
across T1–16 and both native cards, 4.100 → 3.105 µs, 1.320×.
Each graph used 36 different router weights. Cold is one 160 MiB
write before that sequence. Hot replays the same graph immediately
before measuring. The misses were all hot on 5070 Ti at T5/13/14
(1.020/1.014/1.027×). On the two six-column tiles T9–12 the paired
geometric mean was 1.376×, 16/16 above 1.05×. The complete scores and
both encoded planes matched bytewise across all widths, including
guard regions, nonfinite data and repeated scores. Native NVFP4 is
currently limited to the supported Blackwell builds.

On Qwen4 35B NVFP4 on 5090 the two four-stream graph groups went from
181.12 → 143.46 µs and 180.70 → 145.06 µs per forty router calls.
The full steps were 1.001/1.006/1.000× for 1/4/8 streams. The
eight-stream graph uses the other kernel. This is measured against
the one-row SIMT kernel from #2080. It does not change the MMA stage
or the later selection and indexing kernels.

### SparseMoE prefill, warp reductions over the complete score plane

The read-only score plane has 256 experts per token and one shared gate.
On 2206ee76a the Qwen4 35B NVFP4 graph spends about 67 µs in 40
selection and histogram launches at four or eight streams. A lane owns
IDs separated by 32. The original sorting network exchanges eight 64-bit
keys in each of five merges, about 80 shuffle instructions per warp plus
the compare-exchanges. The proposed selector uses eight pairs of 32-bit
warp reductions. For each rank, reduce the full score key, take the
minimum matching ID across lanes, and remove that ID only. At most
eight original FP32 values per token are reloaded. Their sector count can
be high, but the preceding loads have just brought in the same scores.

The eight serial rounds are the main risk. A related single-reduction
idea in Gemma 4 depends on contiguous IDs within a lane. It cannot
break ties in this layout. A six-way exploratory sweep on 3090, 4060 Ti
and 5070 Ti found the second ID reduction plus a winner reload competitive.
Before the final validation, expect 1.05–1.35× for T12/24, and 1.1–1.8×
for T512+ over the bitonic baseline. Check fresh inputs in opposite
orders, both cache states and the selection kernel in the real model.
Verify the winner IDs, softmax, shared scale, counts and rank permutations
with collisions, signed zeros and nonfinite scores. Keep the existing
selector on SM70 and SM75 and for decode and small-T partition kernels.

### SparseMoE prefill, composing selection with a two-tile route

For indexed gate/up, at most 16 tokens give at most 128 assignments.
An expert gets at most one per token, hence at most one job for both
the 32- and 64-column schedules. Track token membership in a shared
mask. A single packed scan gives both the assignment and job offsets.
Rank a token by the population of lower bits. Emit both maps from the
original registers, keeping the count-plane alias behind a CTA barrier.
Maintain tile-local ranks and bases for comparison and for slice tails.

On one route tile the control is the existing NVFP4 fused path. On
two it is the existing histogram plus indexed scan. A prototype with
full writes won by 1.09–1.37× against the faster of those paths and a
selector-only variant on widths 1 through 16. The gain stopped being
consistent at three tiles. Beyond two, retain the multi-CTA route.
Before building the integrated change, expect a 10–30% shorter
selection and indexing interval at two tiles. Check both job widths,
ragged final slices, distinct and colliding assignments, the actual
workspace alias, graph capture and both boundaries. The 512-thread
CTA and the extra mask dependencies are the main risks.

### SparseMoE prefill, validation of exact selection and route masks

Compared against 2206ee76a on 3060, 3090, 4060 Ti, 4070 Ti, 4070 Ti
Super, 4090, 5070 Ti and 5090. At T1–16 the indexed route took 3.502
→ 2.569 µs (geometric means), 1.363× across 256 pairs. Each
case uses the faster median of the two shipping schedules. Including
the Q8 gather gave 5.013 → 3.785 µs, 1.325× across another 256.
All 512 paired medians and their lower deciles cleared 1.05×.
Each graph used 48 score planes, either warmed or after a 160 MiB
write before the graph. The cache treatment is per graph. At T17–2047
the selector alone took 3.548 → 2.824 µs, 272/304 at 1.05× or better.
The selector by itself lost up to 3.2% on short inputs. The launch
therefore uses the combined path for all one- and two-tile prefills
on SM80 and above. Older builds retain the original selector.

On Qwen4 35B A3B NVFP4 on a 5090, each matching four-stream graph
spent about 112 → 87 µs selecting and indexing forty layers. At eight
streams the scan remains separate. Selection took 67 → 61 µs and the
scan stayed near 45 µs. Two unprofiled runs at one, four and eight
streams gave step ratios from 0.994× to 1.004×. No end-to-end gain
is established. The forced-prefill test also exposes a pre-existing
reference error for NVFP4 below the normal crossover. At those widths
the forced route already rounds to FP4 on the baseline.

### SparseMoE prefill, a bounded scan for indexed routes

The indexed route in #2073 has one CTA for all experts and builds both
maps in place over the count plane. On Qwen4 35B NVFP4, the eight-stream
graph spends roughly 45 µs per forty calls in that scan. The route has
one to eight tiles at graph creation. A token cannot select an expert
twice. This bounds the column count by 64 and gives one nonempty job per
expert, with just one exception. A 32-column job can have a second job
when more than four tiles are present. Emit those jobs directly, fold the
touched count into the packed scan where possible and replicate the last
warp-prefix sum to save a CTA barrier. Load IDs and ranks before the scan.

A six-way register and barrier experiment found exact tile counts ahead
of two count buckets and a single generic loop. The cost is twelve kernel
instances at the same dispatch site. Expect at least 1.15× for T17–64
in isolation and a 5–30% shorter indexed scan on the device timeline.
Check both job sizes and concentrated routes at 32/33 and 64/65, including
the map alias. Retain the original selection, scan-only and adaptive paths.

### SparseMoE prefill, bounded scan results

Against 2206ee76a, tested on GV100, 3060, 3090, 4060 Ti, 4070 Ti,
4070 Ti Super, 4090, 5070 Ti and 5090. The selector and every other
kernel stay the same. Across 846 isolated comparisons the geometric
means were 1.838 → 1.308 µs, 1.405×. The weakest case was 1.138×.
The candidate cleared 1.05× in all 846 paired medians and all 846
lower deciles. Each captured graph scans 48 planes, with either warm
input or a 160 MiB write before the graph. The maps are separate from
the input during timing so each replay sees the same counts. For exact
output comparisons they alias the input as in the actual operator.

Qwen4 35B A3B NVFP4 on 5090 had five comparable groups across 1/4/8
streams. The forty scans in each group went from 44.65–44.86 to
28.53–29.65 µs (1.51–1.57×). Independent step ratios were
1.0003/1.0004/1.0046×. Combining with #2171 removes this scan on
one or two tiles. Above two tiles there are still two independent
kernels. At eight streams the combined build measured 112.02 → 90.58 µs
for selection plus indexing, compared to 105.76 µs with #2171 alone.
This is a kernel result. The combined eight-stream step was 0.9994×.

### Cut a partial shortlist before sorting its lower half

Prediction before integration. The two 32-key sequences within a warp
are already oppositely ordered. For any requested support no wider
than 32, drop the lower half of that bitonic sequence in the first
comparison. All three exchanges between warps can then move one
word or pair of words per lane. This applies before the partial
lists reach the existing group merge. For adjusted speculative
scores, keep the warp-ballot selection through eight candidates.
Compare the same code at nine, twenty and thirty-two candidates.

Expect a larger gain on adjusted lists where this also replaces
the serial ballot walk. Check the original wider and smaller cases
in the same build. No changes to final sampling or random draws.

Results against 2206ee76a. The eight-device comparison on ordinary
and speculative kernels reached 1.05x in 965 of 1032 changed cases,
geometric mean 1.185x, worst 0.987x. At support sizes 9, 12, 20, 24
and 32 this was 676/720, geometric mean 1.201x. The unchanged
adjusted speculative path at 1, 2 and 8 averaged 1.001x. Wider
controls averaged 0.996x, worst 0.935x. All partial entries,
including ranks outside the support and guards, agreed bytewise.

With temperature 0.7 and top-k 20, every one of 21 matched graph
groups on Qwen3.8 27B and Qwen4 35B reached 1.05x in both pairs.
The geometric mean was 1.214x, with the slowest pair at 1.114x.
Four-stream partial times in microseconds on the main graphs were
337.24 to 301.20, 244.88 to 218.16, 119.09 to 104.29 and 43.39
to 30.67 on 4060 Ti, 4070 Ti, 4090 and 5090. The independent
round ratios ranged from 0.9971x to 1.0016x. A separate singleton
experiment is deliberately excluded. Combining it without further
work harmed small adjusted supports on the oldest device.

### Commit a one-candidate speculative draw at rank zero

- **Regime.** BF16 speculative group finalization, WS23d geometry in the December register, 1 or
  4 rows of 2 to 16 columns. The launch uses 512 or 1024 threads. Test the complete non-sparse
  group and conditional emission kernel on SM80 through SM120. Positive temperature and support
  one, including adjusted rows.
- **Counted law.** One available token always occupies rank zero. The non-sparse branch still
  runs the singleton exponential normalization, the indexed random draw, division and warp
  election. The RNG is position-keyed without state. Hand the rank directly to the existing
  commit path.
- **Prediction.** Expect 6 to 20% off the full finalizer for a single retained candidate. Keep
  larger supports and sparse acceptance unchanged.
- **Check.** Independently rank all groups on CPU, including ties above 65536, and compare all
  stored ranks, counter resets and emitted state against the shipping binary. Check the
  singleton, adjusted and wide controls. Require exact results and a conservative gain of 5%
  across the primary grid on at least two GPUs. Reject repeatable control regressions above 2%
  in the aggregate. Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 5.301 to 4.723 us, 1.122x paired and 1.105x
  against the faster stock repeat. 390/400 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.005x on RTX 5090 at `248320_4_7_1_1`. Other confirmation groups
  include wide 0.999x paired and 0.992x strict (1945/2480 slower, minimum 0.952x).

### Singleton stochastic supports within a partial tile

Prediction. A nonzero temperature still routes a one-key support
through the sampling pipeline. One maximum per 512-token tile can
replace both the 64-key sorting network and the adjusted path's
warp merge followed by a ballot. The ordered key already includes
the token tie break. Preserve the existing conversion of BF16 scores
and the entire downstream probability, correction and emission code.

Compare the short-tile partial kernel at top-k one with and without
penalties or a token mask. Expect at least 1.3x at one candidate
and no systematic gain on wider lists. Check masking at a partial
tail, counters, stochastic decisions under fixed seeds and graph
replay. Count ordinary sampling and speculative acceptance together.

A speculative column with a one-key support can also finish in a
single CTA. Its inputs are already complete at the preceding launch
boundary. Read one key per partial and avoid the group buffer and
completion ticket. Reuse the column acceptance path for both adjusted
greedy and stochastic rows. Expect shorter group times and check
the last tile, incomplete chains, and bypasses with larger supports.

### Resolve independent speculative token draws at their column owners

Regime: the stochastic full-vocabulary speculative group finalizer, non-sparse
proposals. At k=40 and eight columns the last thread may search 7×40
indices and read a further 2×40 distant entries for correction. The RNG
is keyed by position and purpose. The order of the draws is therefore
independent of the scheduling order. Let the final block for each
column resolve its own accept or next-token result from shared memory
before the ticket. This replaces up to 360 serial global reads with at
most eight one-word decisions. It can cost up to seven unused draws
in a row that rejects early. Retain the exact order of each FP32 sum.

Expect 1.10–1.5× for stochastic supports of 20–64 with a long chain,
less on very short supports. Require a paired median of at least
1.05× on each of two architectures, identical tokens, lengths and
selected columns, no material loss on the singleton, adjusted greedy
and sparse controls. Compare with and without publishing the old scratch
distributions. Check mixed lengths, early and late rejection and side
drafts before integration.

### Resolve ordered draw intervals cooperatively

Same regime and accuracy gates as column ownership. A thread scanning
a 64-token support can do 64 index tests, 64 dependent adds for mass
and 64 more for the draw. Each support index instead forms its own
prefix from shared probabilities in the original order, excluding the
proposed index. The longest dependency chain then needs at most 64
adds. The first 64 threads know both the ordered mass and the first
winning index. Compare that with a single scan that first writes
cumulative mass and then searches those cached prefixes. Count the
extra block barriers. Expect 1.15× against the shipped group on wide
supports and require 1.05× on two architectures against the earlier
independent draw before considering this a separate improvement.

Nine-device check at 20, 32, 33, 40 and 64 candidates, including
the one-row and busy layouts. The warp prefix with independent column
ownership measured 13.973 to 11.605 us, 1.194x paired median against
the singleton-support parent, minimum 1.045x, 313/315 above 1.05x.
Against scalar column owners the median was 1.107x. Block-wide
cooperation instead of the warp gave 1.157x against the parent. Count
ownership and cooperative intervals together, since the simpler
column-only variant lost up to 9.7%. Below 20 candidates the warp
measured 1.061x on the four sampled sizes, minimum 0.980x.

In Qwen3.8 27B and Qwen4 35B speculative graphs across four devices,
19/20 fully matched groups at top-k 40 exceeded 1.05x in aggregate.
18/20 did so in both pairs, with the two exceptions at eight streams
on RTX 4060 Ti. The median was 1.153x. End-to-end step ratios were
0.9984x to 1.0048x. The checks compared the tokens, separate sampled
responses, counter values, side columns and moves. The internal
non-sparse distribution scratch has no subsequent reader.

### Preload and pair the gate only on gated causal attention stripes

- **Regime.** Natural-exponent D256 causal merges with a gate, up to 8 split slots, decode or a grid below two heads per SM. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  common/causal_merge.cuh at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The gate preload wins consistently in the short stripe. Applying
  its paired epilogue to ungated work slowed a full ungated grid on
  Blackwell. Keep that kernel unchanged with a compile-time selector and
  issue the gate read before the partials for the gated variant only.
- **Prediction.** 0.84 to 0.94 of the current time on gated short stripes. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 3024 target cases, median stage time moved from
  1.8057 to 1.6251 us. The geometric mean paired speedup was 1.118x.
  The confirmation ranged from 1.115x to 1.122x per GPU.
  3020 cases cleared 1.05x, 0 lost and the weakest reached 1.045x.
  Both arms passed the independent reference and byte checks.

### Causal attention, gated two-head panels

Prediction before integration. Keep the released stripe merge for decode
and for a sub-wave grid. At least one CTA per SM is available when a
two-head panel covers four adjacent warps and H times batch times width
is at least twice the SM count. Limit this to gated stores. Empty splits
have no contribution, so avoid loading their partials, halve the number
of replicated statistics and reduce only four or eight lanes. Preserve
the order of active terms. A scalar fallback protects offset BF16 views.

Expect the largest gain for short visible lengths inside a wider
capture. With all splits active the bandwidth term is unchanged. Check
the original short merge bytewise and compare the gated result to
ungated attention followed by sigmoid multiplication at changing live
lengths. A paired trace must hold all non-merge nodes fixed.

Results against 2206ee76a. In the first direct comparison, 533 of
634 in-scope cases on nine devices reached 1.05x, geometric mean
1.385x, worst 0.950x. The second sweep mixed query/KV head counts,
active lengths, output offsets and masks. It reached 1.05x in 369
of 416 enabled cases on eight devices, geometric mean 1.310x, worst
0.923x. Both sweeps use the released short merge as control and
compare all output bytes, including guards. The second uses a common
output address across implementations. A prototype that compared
different offsets within the same check was discarded.

Matched recurring graphs at 1, 4 and 8 streams on five GPUs. Across
the 18 matched groups that reach the panel, the geometric mean ratio
of summed merge node times is 2.024x, minimum 1.134x. On Qwen3.8 27B
at four streams, the dominant groups' 16 calls take 142.97 to 67.76,
97.76 to 54.83, 178.12 to 54.30 and 113.57 to 49.43 us on 3060,
4060 Ti, 4070 Ti and 4090 respectively. On Qwen4 35B at eight streams
on 5090 the two groups' 11 calls take 23.27 to 20.53 and 37.39 to
23.86 us. Groups must match every node, grid, block and count after
accounting for the panel's own geometry. Nonmatching graphs are
excluded. Ten deterministic answer checks matched. The independent
round ratios range from 0.9995x to 1.0032x. The gain is local to
the merge and there are losses on some small isolated calls.

### Bound the paired DSA Welford lane count by one query CTA per SM

- **Regime.** DSA paired normalizations of 2048–8192 inputs with up to 64 query columns and at least one SM per query column. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/dsa/dsa.cu at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The unbounded experiment increased register pressure when a second
  query CTA had to reside on the same SM. Keep the original kernel
  there. For one resident query CTA per SM reuse the bounded tree,
  prefetching up to sixteen or thirty-two stripes.
- **Prediction.** 0.55 to 0.88 of current paired time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 2660 target cases, median stage time moved from
  5.7475 to 4.3008 us. The geometric mean paired speedup was 1.298x.
  The confirmation ranged from 1.243x to 1.321x per GPU.
  2660 cases cleared 1.05x, 0 lost and the weakest reached 1.093x.
  Both arms passed the independent reference and byte checks.

### Let the DSA index scorer reuse its query tile as a second key buffer

Before measuring at 19b8d7187. In the 64-row query panels H4/H8,
four warps share a key page of 64 rows. In a long call, each CTA
reloads eight such pages while reading the same 16 x 128 query
fragment eight times. The stock code waits for the page and loads
its scalar words in pairs. Keep the 32 query words per lane across
pages. That frees the 64 x 136 BF16 query tile for staging alternate
key pages while the other one is being scored. Compare matrix loads,
two-buffer copies and the composition against the shipped scorer.

A page causes 16 KiB of traffic per CTA and 64 x 64 x 128 dot
products. Expect 10 to 30% faster scoring at T256 and T4096 and
5 to 15% for score and exact top-k together. Require identical FP32
scores and chosen indices. Do not change the order of the dot or
head reductions, predicates, dispatch or the selector itself.

Results on RTX 3090, 4060 Ti, 4080 Super, 5070 Ti and 5080. With
the same score words and output sets, the scorer alone gained 6.22 to
49.68% over 40 cases. The medians were +12.91% for four index heads
and +34.94% for eight. Including stock selection the median gain was
11.07% over 75 calls. The two measured losses were on the first 3090
at T4096 with 65536 and 121000 keys, -3.66% and -0.82%. Repeating on
a different 3090 gave +16.73% and +15.92%. Both series are retained.
This uses more registers per lane, with no change to shared storage
or global scratch. Small single- and two-panel tiles keep their code.

### AJ. NemoChonk's wide-residual step: write and reads in one launch (#1608, PR #1609): built before its entry
- **Regime.** NemoChonk-Nano-95B-A7B (Mistral 5 Nano) decode and verify: T 1-8 tokens on every
  card, hidden 3072, 3 FP32 residual streams. The model is new, so the gap map has no row for it.
  The op is the wide residual's per-sublayer write `X_k = (1 - f sigmoid(-g_k)) X_k + 2
  sigmoid(w_k) U`, then one or two reads `RMSNorm(sum_k sigmoid(l_k) X_k)`, each with its own norm
  weight. 72 sublayers.
- **Law.** At one token each step moves 36 KiB of streams, 6 KiB of U and 6-12 KiB of norm
  weights, about 30 ns of DRAM time on the RTX 5090. So the time is not bytes. It is the dependent
  round trips (load, then reduce, then a second load of the weights after the reduction) and the
  launch floor of each kernel.
  - **Before:** the write, each read and each RMSNorm were separate 256-thread kernels in two
    passes. nsys on v5a (RTX 5090, q6, plain decode) counted ~229 such kernels a token, 13 % of
    the kernel time.
- **Variant.** `wide_step_kernel<PER>`: one 1024-thread block a token.
  - It applies the pending write and the next one or two reads with their norms in one pass.
  - Every global load (streams, U, both norm weights) is issued before the first use. The stream
    count is unrolled to 4 with predicates, and PER is a template (h <= 1024 x PER).
  - The arithmetic is the same, in the same order: each element's stream sum, then one block
    reduction per read.
- **Prediction (not frozen: written after the code).** The step count falls from ~229 to 100
  launches a token (72 writes plus the reads that follow them). Its share of decode kernel time
  falls from 13 % to under 10 %.
- **Acceptance.**
  - Determinism gate: md5-twice of the served text at C1 with expert offload. This was the gate
    that found the PDL race in the GDN steps, not in this kernel.
  - The NemoChonk text check.
  - The pass's own smoke test.
- **Measured.**
  - RTX 5090 (v5a, PCIe 5): 100 launches a token, 6.4 us a launch at one token.
  - The served text is deterministic with the kernel: the md5 is identical across two servers
    and both stands (v5a, v5b), at 791013eab.
  - No ABBA against the unfused kernels was run: they were replaced in the same series.
- **Decision.** Kept, as NemoChonk's only form of the step. Open:
  - an ABBA against the two-pass form, to price the step in the decode law;
  - a T 9-64 cell, for verify widths at C>1.

### Share three-stream residual gate coefficients and final norm sum

Before measurement at 1bf0bcb3b. NemoChonk has a 3072-element
wide residual with three FP32 streams. The current specialization
knows the active read and write ports. Each of 1024 threads still
evaluates the same three to twelve scalar sigmoid coefficients.
Issue one per lane and broadcast within a warp. Try separately and
together with duplicating the final warp reduction in each warp.
This replaces a second barrier and shared register exchange while
leaving the order of every FP32 term unchanged.

Compare the stock specialized route and the generic fallback for
all four port combinations. Expect 5 to 18 percent in the common
write plus read and write plus two reads cases. Expect the
advantage to narrow at long lengths. Reject any differences in any
persisted stream or BF16 port after single and repeated launches.

- **Measured.** On RTX 3090, 4060 Ti, 4080 SUPER, 5070 Ti and 5080,
  ten public Mistral 5 Nano UD-IQ3_XXS tensors from blocks 3 and 4,
  generated states and updates, eleven mirrored cycles. The faster
  of the specialized and generic controls in each cycle. T1 through
  T8 won 13.85 to 33.10% in 40/40 cells, median 25.31%. T17 and
  T64 gained 22.08% at the median and T256 gained 25.95%. T1024
  gained only 1.25% and T4096 lost 0.25%, worst loss 0.90%.
  All writes together, 74/90 cleared 5%. Counting each shape once,
  summed time gained just 0.90%, with a 0.10% loss on the 4060 Ti.
- **Decision.** Share just the three-stream write gates. The extra
  reduction lost time. The read-only broadcast regressed by up to
  5.56% in the screen and stays out. FP32 streams and BF16 ports
  matched byte for byte, including partial widths and absent ports.
  No extra workspace or length guard. This is kernel time only.

### Gemma 4 text D256 QKV row scheduling

Forecast from 2206ee76a before code. The RTX 5090 Gemma 4 26B-A4B graph executes 25 D256
QKV calls per pass, up to 2% of a decode group. The launch forms 128 angles using a block of
256 threads. Every warp operates on one row at a time. V-only CTAs still generate angles.
At short widths where every warp owns one row, compare the ordinary multi-row loop with:

* A 128-thread CTA, one thread per angle. Compare doubling CTAs and doubling rows per warp.
  Issue two independent rows together. Consume all source activations after the PDL wait.
* Treat one K/V pair as a warp's work item. Compute the cache destination, binding and store
  predicate once, retaining the original normalization and codec for each row. Overlap the two
  vectors. Contrast the unchanged layout with a single pass and no redundant V-only angles.
* Keep the role and gain load approaches of #1975 and the D512 angle layout of #2115 out of
  the claim. Check isolated and PDL launches against current master. Preserve exact BF16 and
  coded outputs, scales and untouched rows. Test tied K/V, unrotated V, paged addresses,
  query-only, inactive cache rows and asymmetric positions. Expect 5–20% on small D256 FP8
  calls, with risks of more live registers and a longer dependent path through the K/V warp.

### Single-pass coded rows for Gemma 4 QKV preparation

The first screen rejected grouping K and V into one warp. A 128-thread CTA, one thread per
angle, won some short coded D256 cases when every row had its own warp, but not larger
grids. That screen forced turned rows in coded mode. Repeat under the actual engine policy
for each build and use turned rows only where the engine would. Include the first screen's
unmodified 128-thread schedule and the published code as references.

Try one pass with no row loop. Preserve the separate D256 cosine and sine arrays. For each
angle offset i, XOR the warp index i/32 into i. Each producer warp still writes one
permutation of a full 32-word row. A consumer reads one angle per lane pair, and all 16
addresses then land on distinct banks instead of four. No change to D512. Compare packed
and scalar gains, plus immutable gain preloads before the projection wait. Keep mutable
bindings, positions and row data after the wait. Reject reliably slower widths. Expect
5–15% in grids fitting one wave of CTA slots. Keep every gain, cache and codec byte.

**Result against 2206ee76a.** Keep four warps and one row per warp when each role fills
original blocks, both gains allow 16-byte loads and the complete grid fits one CTA per SM. No
angle permutation. Keep mixed-role blocks on the original schedule after a 0.982× low. The
first screen forced turned rows and rejected packing K/V into one warp. The repeat used the
build's actual policy.

In isolated tests on 10 GPUs with 16 mirrored rounds, changed cells reached 2.679 → 2.476 µs,
paired 1.076×, 240/296 ≥1.05×, minimum 1.0013×. Unchanged controls reached median 1.000× and
minimum 0.9863×. All byte checks passed, including untouched cache rows and guard regions. The
two immutable gain offsets were added to the PDL audit for this specialization only. A source
overlap disables early reads. The combined object passed the SM90, SM100a and SM120a audit.

Full Gemma 4 graph groups using the new route reached 7/8 ≥1.05× (1.0490–1.1216×). 42
unchanged D256 and D512 groups span 0.9914–1.1662×. All 6 prompt hashes and non-time counters
agreed across four starts each. Decode step ratios span 0.9961–1.0014×.

### Overlap adjacent sparse K and V tiles on the default NemoChonk prompt path

Before measuring at 67c01e161. For 16 queries of dimension 256 per
column with top 2048, the current BF16 kernel makes all four warps
wait for 32 selected positions, their cache slots and both 16 KiB
planes before scoring. The position vector is reused by each warp.
Give each warp exactly the eight key rows it scores and the value
columns it owns. Then it can issue the next K while using the current
P and V, fetch V while scoring K, and synchronize only its own copies.
Keep both exchanges of scores and softmax outputs between warps.

Expect 10 to 30 percent faster complete sparse attention calls with
32 to 64 tiles of selected keys. Gains should shrink with single
tiles and high split counts. Compare stock, slot read ahead alone,
a split gather and warp-owned planes over ring and paged storage.
Require the same output bytes, partials and unchanged partitioning.
No additional workspace. The default BF16 path is the priority.

Measured the full sparse attention call, including the split merge. All
75 cases on RTX 3090, 4070 Ti, 4080 Super, 5070 Ti and 5080 matched the
stock output and used partials byte for byte. Of these, 73 cleared +5%
and the median was +20.55%. The two smaller gains were +1.49% at T8
after 65536 on 3090 and +1.22% at T4096 after 116904 on 4070 Ti.

A separate run used the actual index scorer and selector with generated
tensors at the default shape. For T4096 after 28672, sparse attention
took 38 to 45% of that chain. The whole chain gained 6.84 to 10.77%
on four cards. At 121000 keys selection dominates and the chain gained
only 0.32 to 3.19%. No model throughput estimate follows from these runs.
Keep the coded path and the synchronous fallback unchanged.

### Amortize the Ada QSA page queue over at least four steps

- **Regime.** SM89 Qwen4 score tiles of more than twelve queries and four to eight key steps per CTA. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/qwen4_qsa/index.cu at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The two- and three-step queue lost up to 10% at the wave edges.
  Filling all 32 lanes is useful when at least half the page
  indices serve the current CTA. Keep shorter walks and all
  other builds on the original issue loop.
- **Prediction.** 0.64 to 0.94 of current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 803 target cases, median stage time moved from
  32.8533 to 25.4293 us. The geometric mean paired speedup was 1.209x.
  The confirmation ranged from 1.207x to 1.229x per GPU.
  789 cases cleared 1.05x, 3 lost and the weakest reached 0.959x.
  Both arms passed the independent reference and byte checks.

### Let one warp finish the prefetch predictions after all experts score

Prediction at 1bf0bcb3b. NemoChonk with offloaded experts uses the
prediction when missing bytes remain, a side stream exists and the
row count is at most 64. For each of 28 shortcuts, E512 and K6, a
single 1024-thread CTA per token makes six passes, each with three
CTA barriers and two five-stage XOR reductions over float/id pairs.
Each score needs one sigmoid and an FP32 bias. Let all active lanes
produce one score and reuse the exact score order in one warp. Each
lane can hold sixteen experts and a winner needs two 32-bit warp
reductions. Keep the current -inf replacement, repeated zero id for
an exhausted row and the smaller id for exact ties. Compare the
existing grid and the same grid with fewer threads, and try a warp
doing both phases. Require identical estimates including invalid,
tied and absent lanes. Expect 1.25 to 2.5 times the speed of the
best shipped implementation for the active regime, at least 5% on
multiple generations. Estimate savings separately since other work
on the main stream can hide this operation completely.

- **Measured.** Real public Mistral 5 Nano UD-IQ3_XXS biases in
  blocks 12 and 37 with generated logits. Eleven mirrored cycles,
  RTX 2080 Ti, 3090, 4060 Ti, 4080 SUPER, 5070 Ti and 5080.
  At E512 K6, median +116.98% over the existing launch, +67.31%
  over the faster of stock and an additional 512-thread CTA
  reduction control. All 96 cells at the shipped geometry won
  32.51% or more. Across 216 cells including other E and K, the
  worst gain was 6.12%. The one-warp-only variant on block 4
  lost 48.15% at the median.
- **Decision.** Score on 512 threads and select in one warp for
  up to 512 experts and 16 ids. The cost is a 2 KiB shared row,
  up from 256 bytes. All ids matched through special values.
  Summing 28 T1 launch savings suggests 51 to 111 us. Prefetch
  can hide this time entirely, and fully resident models skip it.

### Overlap adjacent sparse K and V tiles on the default NemoChonk prompt path

Before measuring at 67c01e161. For 16 queries of dimension 256 per
column with top 2048, the current BF16 kernel makes all four warps
wait for 32 selected positions, their cache slots and both 16 KiB
planes before scoring. The position vector is reused by each warp.
Give each warp exactly the eight key rows it scores and the value
columns it owns. Then it can issue the next K while using the current
P and V, fetch V while scoring K, and synchronize only its own copies.
Keep both exchanges of scores and softmax outputs between warps.

Expect 10 to 30 percent faster complete sparse attention calls with
32 to 64 tiles of selected keys. Gains should shrink with single
tiles and high split counts. Compare stock, slot read ahead alone,
a split gather and warp-owned planes over ring and paged storage.
Require the same output bytes, partials and unchanged partitioning.
No additional workspace. The default BF16 path is the priority.

Measured the full sparse attention call, including the split merge. All
75 cases on RTX 3090, 4070 Ti, 4080 Super, 5070 Ti and 5080 matched the
stock output and used partials byte for byte. Of these, 73 cleared +5%
and the median was +20.55%. The two smaller gains were +1.49% at T8
after 65536 on 3090 and +1.22% at T4096 after 116904 on 4070 Ti.

A separate run used the actual index scorer and selector with generated
tensors at the default shape. For T4096 after 28672, sparse attention
took 38 to 45% of that chain. The whole chain gained 6.84 to 10.77%
on four cards. At 121000 keys selection dominates and the chain gained
only 0.32 to 3.19%. No model throughput estimate follows from these runs.
Keep the coded path and the synchronous fallback unchanged.

### AK. NemoChonk's DSA: indexer keys, scores, exact top-k, sparse MQA (#1608, PR #1611): built before its entry
- **Regime.** NemoChonk-Nano-95B-A7B prefill and decode past 2048 visible keys (before this, the
  start capped the context at 2048). Per attention layer and query column, as Mistral 5 runs it:
  - the indexer scores every earlier key, `score(t, s) = sum_h w_h ReLU(q_h . k_s)` (4 heads of
    128, keys LayerNorm'd);
  - the column keeps the exact top 2048;
  - MQA attention runs over those keys only: 16 query heads, 1 KV head, D 256, NoPE.

  The gap map has no row for any of it: the model is new and so is the op.
- **Law.** Counted per layer at a prefill chunk of T columns over N keys:
  - scores: 2 T N 512 FLOP;
  - selection: T N reads of a 4-byte key;
  - attention: T x 2048 gathered K/V rows of 512 B each, and 2 T 2048 x 16 x 256 x 2 FLOP.

  At T = 8192 and N = 121k the attention is ≈ 275 GFLOP. The gathered rows are 16 GB, and they hit
  in L2 when columns share keys.
- **Variants.**
  1. FP32 CUDA-core kernels for all three (86f86a6f6, dae507386; FP8/INT8 KV rows decoded per row).
  2. The scorer on tensor cores (162d0c9ba): 64 query rows = 64 / H columns x H heads, against key
     tiles of 64, m16n8k16 BF16, with the head sum in the fragments.
  3. The attention on tensor cores (ec0822f38): a column's 16 heads are one m16 tile, with
     QK^T and PV on mma.sync, V through ldmatrix.trans, the softmax in FP32, and P in BF16.
- **Prediction.**
  - Variants 1-2 were not frozen: written after the code.
  - Variant 3 was frozen in the lab log before its build and measurement, from ncu of variant 1:
    the 400-column call goes from 3.60 ms to 0.4-0.8 ms (5-9x).
- **Acceptance.**
  - `ninferno_dsa_test` against an FP64 host oracle, with BF16 and one-byte KV rows, a column over
    several tiles and splits, and wide sets.
  - Full ctest on sm_70, 75, 86, 89 and 120a.
  - Needle at 7.6k, 30k and 121k.
  - Perplexity against dense attention at the 32k, 64k and 128k windows.
  - Short-prompt md5 equal to dense.
- **Measured.**
  - **ncu, RTX 4090, the ops test's 400-column call:**
    - variant 1 attention: 3.60 ms, with SM 71 %, L1/TEX 87 % and DRAM 0.3 % (CUDA-core math and
      shared-memory traffic, not gathers);
    - variant 3: **0.54 ms (6.6x, inside the frozen band)**. It is now latency-bound: 234
      registers, occupancy 16.5 %.
  - **nsys at 121k:**
    - RTX 5090, variant 1 against variant 2: score 5.5 s → 1.05 s, TTFT 35.9 s → 31.8 s.
    - RTX 4090, variant 3: all DSA kernels together are 4.66 s of a 51.5 s TTFT. The prefill there
      is bound by expert staging.
  - **Perplexity (FP8 KV):**

    | window | dense | variant 1 | variant 3 |
    |---|---|---|---|
    | 32k, RTX 5070 Ti | 6.6266 | 6.5826 | — |
    | 64k, RTX 3090 | 6.2726 | 6.2187 | 6.2198 (+0.001 for P in BF16) |
    | 128k, RTX 3090 | 3.7237 | — | 3.6948 |

    At 128k, variant 3 also scores at 1.02k tok/s against dense's 0.82k.
  - **Needle:** found everywhere it was run: RTX 5090, 5070 Ti, 3060 (at 64k) and 4090.
  - **Decode A B B A against dense on short prompts (RTX 5090):** −3.5 %, from the indexer key
    written every step and a 0.5 GiB smaller expert cache.
- **Decision.** Kept: DSA is the model's own attention, and dense over every key is less accurate
  past 2048. Open:
  - the attention's registers and occupancy (queries' fragments out of registers, double-buffered
    K/V);
  - the scorer's occupancy (8 %);
  - the decode cost of the indexer key (fold it into the QKV projection, which needs a converter
    change);
  - a union kernel only if the gathers come to dominate. On 30k-121k prompts the union of 16
    neighbouring columns' sets is 4.1-4.8 x 2048 keys.

- **Update: the selection in chunks (2026-12-29).** One block a column walked the whole history:
  168 µs of a 281 µs step at 240,000 keys on an RTX 5070 Ti, 372 of 622 µs on an RTX 3060.
  - `dsa_select_split` (`src/ops/dsa/select_split.h`) cuts a column into chunks where that shortens
    the longest walk an SM is given, by keys, columns and SMs alone. Five launches: four digits of
    the radix select, whose counts every chunk leaves for the next launch, and the set.
  - The indexer scores five to eight columns in panels of 32 query rows. They took the panel of 64
    with half of it empty.
  - The sets are the same bytes in every cell below, and `ninferno_dsa_test` holds them to a host
    oracle with ties over the chunks' borders. `ninferno_dsa_test --bench` times a cell: a CUDA
    Graph after a cold L2, the median of 60, in A B B A order. No model was run.
  - Index key, selection with its scores and sparse attention of one layer, µs before → after:

    | keys | T | RTX 5070 Ti | RTX 3060 |
    |---|---|---|---|
    | 16,384 | 1 | 64 → 64 | 92 → 82 |
    | 66,000 | 1 | 107 → 72 | 220 → 132 |
    | 66,000 | 8 | 141 → 100 | 380 → 219 |
    | 130,000 | 1 | 162 → 88 | 365 → 184 |
    | 130,000 | 8 | 242 → 156 | 707 → 372 |
    | 240,000 | 1 | 281 → 139 | 622 → 282 |
    | 240,000 | 8 | 426 → 221 | 1212 → 569 |
    | 240,000 | 16 | 454 → 348 | 1333 → 1128 |
### Short K partitions in BF16 register MMA

RTX 4090, Gemma 4 E4B Q4_K_M T1. The 42 PLE gate projections [256,2560] take 163 µs
with w1x16, followed by 44 µs of separate BF16 GeGLU multiplies. The [2560,256] return
projections take another 126 µs on w1x8. The 16-way split has just five K steps per warp
and the 8-way split just one. The long-matrix ring streams two steps at a time. Compare
against that exact BF16 Store implementation, including its selected warp split, reduction
order, K permutation, rounding and output. Also compare with the faster existing warp split
where a different choice wins. Consider T1–8 and held-out widths with a short K partition.

* Issue a bounded partition's weights in one burst. Load before each compute only the
  activation needed for that step. Keep the existing decoder and MMA primitive. Compare
  against earlier activation issue and a smaller bound. Expect 5–20% on small grids, with
  the risk of occupancy loss or spilling on longer partitions.
* Preserve ascending warp order but store each lane's four partials as one float4. Reduce
  memory instructions with the same shared bytes. Expect a smaller effect unless the final
  warp stalls dominate.
* Fold the independent PLE multiplier into the gate store, overlapping its load with the
  last reduction. Preserve the BF16 intermediate rounding and the precise GELU tanh formula.
  Compare against each unfused winner plus the real standalone activation, across padded
  strides and tail tokens. Expect 10–20% for the pair. Keep only a mechanism compatible
  with the existing route and PDL contract. Exclude prior #1980 embedding normalization.

### Fused PLE projection validation

The exploratory 16-warp schedule with independent register loads and packed partials wins
both gate projections on Ada. The short unrolled form of a dynamic partition can lose.
Keep the existing decision and require a complete K partition on every warp instead. Try
the full 2–6 step range at one tile (T1–8) on register MMA w1x16. Compare the fused kernel
with the real BF16 Store and multiplier across these step counts and widths up to 256.
Include held-out row counts, all token tails, padded multiplier strides and every warp
split used as a control. Refuse alternate projection routes. Keep all previous rounding
boundaries. Check the pre-wait loads and use only already-complete weights there. Expect
15–45% for the pair, at risk on small cards and where PDL overlap dominates. Keep other
projections and the long-row path unchanged.

### Prune adjusted speculative tiles to eight keys inside each warp

- **Regime.** Adjusted speculative partial lists of 2 through 8 entries. The standalone one-warp
  merge left the complete CUB sort as the critical path.
- **Counted law.** A warp starts with two keys per lane, 64 keys altogether, of which 56 can be
  discarded. Sort two oppositely directed runs of eight per subwarp, prune each bitonic run in
  half, exchange the top eight across the warp and store only eight entries. The same truncated
  merge finishes the eight warp outputs in one warp. This avoids the full warp sort and the
  serial rank election together.
- **Prediction.** Expect 12 to 30% on full adjusted speculative partial calls at cap two, five
  and eight. Measure singleton and wider paths separately. Use the same groups for count
  penalties and bias.
- **Check.** Check exact partial keys including poison, ties and tail padding, host rankings and
  verifier states on distinct and repeated prefixes. Reproduce independently of the ordinary
  sample tile change. Require exact results and at least 5% paired speedup on multiple GPUs in
  the stated regime. Report slower cells and controls separately.
- **Measured.** Confirmation on 3 GPUs gave 90.942 to 58.396 us, 1.558x paired and 1.555x
  against the faster stock repeat. 294/294 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.381x on RTX 5090 at `248077_1_1_1_2`. Other confirmation groups
  include raw 0.992x (52/90 slower, minimum 0.928x), singleton 1.004x (63/216 slower, minimum
  0.895x), wide 1.031x (35/246 slower, minimum 0.978x).

### PLE gate over the token tiles chosen during speculative verification

The first real-model check on RTX 3060 and 4070 Ti did not enter the one-tile variant.
One stream can still submit 16 tokens and the verification batches reached 48. Map the
second grid dimension to the same eight-column tile as the selected register-MMA call.
Preserve the 16-warp split and avoid a second reduction or any cross-block communication.
Include both sides of the prefetch threshold (16), ragged tiles, and up to eight tiles.
Keep all other selector responses unchanged. Expect 10–35% for the pair at two tiles,
5–20% at three to four, with potential losses on small GPUs beyond one wave as the
extra epilogue ties up a 512-thread block. Compare 8- and 4-warp standalone schedules
separately. Verify exact results with padding before judging the threshold.

### Reuse the preloaded PLE weights across token tiles

The first wider run leaves losses relative to a different mathematical reduction on
T48–64. In particular w1x8 n4 can reuse a loaded partition four times. Compare the
one-tile fusion with two and four tiles in the SAME 16-warp reduction. Publish one
float4 per tile per lane, with one warp per tile reducing in ascending warp order.
This avoids serializing the epilogue for all tiles on one warp. Require exact agreement
on the standalone 16-warp route. Include w1x8 n4 as a timing control. Expect 5–20%
on multi-wave grids with >16 tokens. Test ragged tiles, CTA exhaustion on wide GPUs and
register pressure before proposing any wider production change.

### Fixed wave rule for the PLE gate

The first four devices in the wider comparison all win with paired tiles once the
one-tile grid has more blocks than SMs. Four tiles trade too much parallelism for
reuse on smaller grids. Starting with an eight-token tile, double the token tile
while (rows/16) × ceil(tokens/tile) exceeds the SM count, up to 32 tokens. Do not
inspect architecture names, model IDs or measured timings. Keep the 16-way split
and output rounding on every path. Hold this rule fixed for the next GPU families.
Expect ≥10% over the original pair at most shapes and ≥5% over the fastest standalone
BF16 register-MMA schedule on the real projection widths. Check cold weights and
speculative widths where the before/after profile showed weaker gains. Keep losses.

### Diagnose the whole-model PLE loss with independent layer slices

The isolated 160-set test on RTX 4070 Ti T32 K2560 gave 5.82 → 4.54 µs.
A whole-model graph with the same geometry gave 7.01 → 8.10 µs per projection.
The actual layer plane spans 42 output widths. The synthetic spacing and cache
state may bias the result. Cross the physical plane stride with an intervening
read of unrelated data. Include a weight-row-major launch order. Neighbouring
token CTAs then request the same weights together and may share cold misses.
Retain the original reduction and measure single, paired and four-tile choices
without changing the existing wave rule. Expect little from ordering in L2,
0–10% for cold misses. Do not select by GPU name. If neither mechanism explains
the gap, test a real model instead of accepting the synthetic outcome.

Prefetch the multiplier immediately after the dependency wait and before the
MMA loop as another independent arm. Every live reducing lane needs four BF16
elements. The engine's 42-layer multiplier plane can produce scattered misses
on this dependent edge. Hiding them behind activation fetch and MMA may recover
5–15% when this edge is late. Confirm no load moves above the PDL wait.

### Schedule the layer multiplier first after the wait

The first production wave rule regressed at C4 T32 on RTX 4070 Ti in two orders.
The four multiplier reads appeared just before the barrier on SM89. The independent
early-load control advanced them by about 170 instructions. The real T32 diagnostic
then gave 294.31 → 291.17 µs. Swapping the CTA order also regressed. Retain the
original grid order. Expect 5–15% over the previous fusion under memory contention
and smaller effects in isolation. Keep all original projection schedules, thresholds
and quality controls. Compare all 18 or 20 standalone BF16 Store schedules at each
real N/K point and report every miss before accepting a new rule.

### Size the per-layer gate for the capture's unoccupied SMs

The same default graph regressed at 32 actual tokens on 4070 Ti despite the
isolated 160-weight-set test. Disabling the weight-walk companion in both arms
gave 259.32 → 222.12 µs, while two default repeats lost about 15%. Independent
8 MiB reads and the exact 42-layer multiplier stride did not reproduce the loss.
A 32-block launch on a device with 60 SMs and 33 potential companion blocks
uses five SMs with another reader (see take_place). There are 27 free SMs.

Use the capture's existing WeightWalk::sms_held estimate without changing the
reservation. If the grid fits on the unoccupied SMs at any available tile width,
seek one CTA per free SM. When none of the tile widths can avoid the companion,
retain the plain full-device rule. There is no change to other models, the trial
decision or its sampling. Compare the same default graphs and the no-walk control.
Expect a 5–15% recovery at the wave boundary. Risk when the trial declines the
companion after capture, and for wider tiles under high register pressure.

### Leave the selected per-layer projection intact on shared SMs

Forcing four tiles in the assisted graph gave 0.7700× at T32 and 0.7616× at T24.
Doubling the token tile to fit a smaller free-SM budget risks a further regression.
Keep the full-device tile choice. If a capture may use a weight-walk companion,
require at most one CTA per remaining SM at this tile width. Fall back before
tuning or launching otherwise. This is intentionally conservative. The capture
cannot know which replays will keep the companion, or how its reads will line up
with the layer projection. No changes to the companion, its schedule or its trial.

Expect parity on the declined groups. Check real default captures for C1, C4 and C8,
including T32. With the companion absent or a short eligible grid, expect the same
5–30% gain over the selected two operations. Verify the isolated kernel, all real
BF16 alternatives, output bytes and unchanged fallback separately.

**Result against 2206ee76a.** The one-tile variant missed T16–48 entirely. The next
fixed-width variant lost to w1x8 n4 at large T. Keep the wave rule above. Compared with the
selected w1x16 gate and separate multiplier, this saves a launch and 4 × N × T bytes of gate
traffic per layer. It also loads each 16-row partition once per 8, 16 or 32 tokens. The
original workspace remains reserved. The BF16 gate rounding, per-operand MMA sequence and
ascending 16-way partial sum are unchanged.

On 8 GPUs with PDL disabled, 16 mirrored rounds and 1 or 24 weight sets, 3.926 → 2.780 µs,
1.443× paired, 1593/1600 ≥1.05×, minimum 1.0214×. At actual N256 K1536/2560, versus the
fastest of 18 or 20 standalone BF16 Store schedules including other reduction orders, 340/352
≥1.05×, median 1.368×, minimum 0.9570×. With 160 weight sets against the selected schedule,
5.291 → 3.821 µs, 1.435× paired, 111/112 ≥1.05×, minimum 1.0286×. Against the fastest schedule
in that run, 107/112 ≥1.05×, median 1.391×, minimum 0.9717×. Earlier multiplier reads failed
to repair the T32 loss on RTX 4070 Ti. Decline the fusion when the grid can require SMs shared
with a weight-walk companion. The prediction was at least 10% for most selected pairs and 5%
against the menu. Some shapes missed those thresholds. Separate PDL stress tests exaggerate
overlap and are excluded here.

Matched graph groups with a changed gate on Gemma 4 reached 238.037 → 172.627 µs, 1.306×
median group ratio, 22/23 ≥1.05×, minimum 1.0306×. 17 matched groups took an unchanged gate.
11 entries failed the four-way match. Across the two candidate runs, 2092/3704 identifiable
replays (56.5%) took the new kernel. The four-way match retained 3680/3704 replays, including
2077 changed ones. Of these, 1887/2077 (90.9%) belonged to groups reaching 1.05×. 16 request
checks had identical output hashes and non-timing counters across all four runs. C1/4/8
wall-time ratios span 0.9995–1.0798×. No whole-request speedup claim.

Exact A/B and padding checks passed, including 360 edge cases per GPU. All compiled PLE bodies
and standalone controls in the benchmark matched production SASS on SM75/89/120a. PDL reads
only immutable weights before the wait. Only the matching unclustered BF16 RegisterMma route
uses this fusion.

### Let one warp publish longer runs of selected DSA positions

Before measuring at 19b8d7187. In a 4096-token Mistral 5 chunk
ending at 121K keys, scoring and exact top-k together took about
80 percent of the measured selection and sparse attention sequence.
The single-block selector currently assigns one thread per score
and performs three CTA barriers per 1024 positions. Give each warp
a contiguous segment. Each lane keeps its greater and equal flags
in two words. One exchange of the warp totals gives the offset of
every segment. Emit keys in position order with ballots within each
segment. Also test pooling equal high digits before shared atomics.

Expect 15 to 35% faster selection of long rows, 5 to 15% for the
combined call with scoring. Compare stock, two segment widths,
pooled high digits and both together. Keep the 128 MiB scratch,
all scores and output order. Retain the short resident and split
paths. Require exact index and count bytes for real launch shapes,
ties crossing segment boundaries, ragged tails and near-empty rows.

Averaging identical high digits before each shared atomic was slower.
Eight stripes per warp already helped. Thirty-two let the block scan
the boundary counts just once per 32768 positions and did best. Across
RTX 3090, 4070 Ti, 4080 Super, 5070 Ti and 5080 the selector alone
gained 13.33 to 54.84%, +23.61% at the median over 30 calls. Counts
and indices were identical. The full dsa_select sequence, including
the scorer and every partial scratch tile, gained 7.55% at the median
over 65 calls. At T4096 with 121000 visible keys it gained 7.55 to
11.77%. The smallest gain was 1.68% at T4096 with 240000 keys on
4070 Ti. The split path and short resident path stay as they were.

### AL. Top 16 of a logit column for DFlash2's candidate selector (#1617, PR #1625): built before its entry
- **Regime.** The DFlash2 round of a dense-family target (Muse Glimmer 1.5).
  - The drafter's head writes one BF16 logit column per draft position: V = 202048 rows, k = 7-15
    columns at batch 1.
  - The candidate selector needs each column's 16 best rows, descending, with ties going to the
    lower row.
  - Qwen's DFlash2 takes them from its fused sampler; the dense family had no op for it.
  - The gap map has no row for it: the op is new.
- **Law.** One 256-thread block per column. Each thread keeps a sorted top 16 of its strided rows,
  then the block takes its best 16 times.
  - The scan issues V / 256 = 790 scalar 2-byte loads per thread.
  - The rejection branch depends on each load, so about one load per warp is in flight.
  - The column was just written by the head GEMM and is in L2: 6 MB at k = 15.
  - So the binding term is L2 latency × 790, not bytes. The 16 block-wide reductions cost
    16 × 8 `__syncthreads` steps, under 10 µs.
  - Columns run on separate SMs, so the time does not grow with k up to the SM count.
- **Variant.** The kernel as built (PR #1625, 133199802). No variant yet.
- **Prediction (frozen 2026-12-20, before any timing of the kernel).**
  - RTX 5090, V = 202048, k = 15: **50-250 µs per call**. That is 790 × 0.25-0.5 µs of L2
    latency at 1-2 loads in flight, plus the reductions.
  - That is 0.3-1.3 % of a 19 ms DFlash2 K=7 round (219 tok/s at 4.2 tokens a round).
  - If it measures over 0.5 % of the round, the next variant is a 16-byte vector load with four
    rows per load in flight. Predicted from per-SM L2 bandwidth: about 404 KB per column at
    50-100 GB/s, so 4-8 µs.
- **Acceptance / refutation (frozen).**
  - The kernel's time must fall inside the band; a time under 25 µs or over 500 µs refutes the law.
  - Byte rule: exact. `ninferno_logits_top16_test` compares every column to a host sort with the
    same tie rule: V 202048 at k 15, Qwen's padded head, and tables full of ties.
- **Measured (ncu, RTX 5090, the test's calls, default cache control).**

  | call (V × columns) | time | stalled on long scoreboard |
  |---|---|---|
  | 202048 × 15 | **654.7 µs** | 71 % |
  | 248320 × 3 | 722.0 µs | 74 % |
  | 4096 × 8 | 50.5 µs | 39 % |
  | 16 × 2 | 26.1 µs | 2 % |

  - **The frozen band is refuted from above** (654.7 µs against 50-250 µs, and over the 500 µs
    bound).
  - The binding term is the one the law named: dependent loads. 71 % of warp time stalls on long
    scoreboard, SM throughput is 0.8 %, and the time does not grow with the column count (3 columns
    take as long as 15).
  - The latency was wrong. ncu flushes L2 before each pass, so the column comes from DRAM, not L2.
    790 loads × 0.83 µs = 655 µs, about one DRAM round trip per load.
  - Open: L2 traffic is 75.9 MB for 6.1 MB of logits. One load of 64 B per warp should fetch each
    sector once; the extra traffic is not explained yet.
  - In serving, the column comes warm from the head GEMM, at L2 latency. Even so, 790 dependent
    loads stay at about 1-2 % of a DFlash2 round.
- **Variant 2 (frozen 2026-12-20, before its build).**
  - Each thread reads 8 consecutive rows with one 16-byte load, two loads in flight per iteration.
    That is 99 iterations instead of 790, about 50 latency rounds.
  - Scalar tail where V is not a multiple of 8; the scalar kernel stays for unaligned columns.
  - Same results byte for byte: the tie rule is in `before`, not in the scan order.
  - Prediction:
    - ncu with L2 flushed: 202048 × 15 in **30-90 µs** (50 × 0.83 µs plus the reductions);
    - ncu with `--cache-control none` (warm L2, as in serving): **10-40 µs**;
    - small calls (4096 × 8): no worse than variant 1.
  - Acceptance: the 202048 × 15 time inside its band, and the test exact.
  - Refutation: over 150 µs flushed, or over 60 µs warm. That would mean the loads are still
    serialized by the insertion branch, which ncu's `long_scoreboard` share then shows.
- **Measured, variant 2 (ncu, RTX 5090, 202048 × 15).** 564.6 µs with L2 flushed and 552.1 µs
  warm. Against variant 1: 660.8 µs flushed and 506.2 µs warm.
  - **Refuted:** over 150 µs flushed and over 60 µs warm. Fewer loads barely moved the time.
  - The term the law missed shows in the L2 traffic. It grew from 75.9 MB to 101.4 MB, 16× the
    6.1 MB of logits, and is 33 B per row.
  - The per-thread top 16 is indexed at run time (`v[at] = x`), so `v[]` and `r[]` live in local
    memory. Every row's rejection test reads `v[15]` and `r[15]` from there.
  - The long-scoreboard stalls are these local loads. The 16-byte scan put more of them in flight
    without removing them.
- **Variant 3 (frozen 2026-12-20, before its build).**
  - The insertion uses constant indices only: an unrolled shift with a `placed` flag. `v[]` and
    `r[]` stay in registers.
  - Variant 2's 16-byte scan is kept.
  - Prediction, as variant 2's band: the scan becomes the global-load law it was meant to be.
    - 202048 × 15: **30-90 µs** with L2 flushed, **10-40 µs** warm;
    - local-memory bytes: about 0;
    - L2 bytes: about 6.1 MB.
  - Refutation: over 150 µs flushed. The ncu run adds `l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum`.
- **Measured, variant 3 (ncu, RTX 5090, 202048 × 15).** 321.9 µs with L2 flushed and 291.4 µs
  warm.
  - The local-memory loads are gone (0 B). L2 traffic fell to 24.5 MB, and long-scoreboard stalls
    to 6 %.
  - The local-memory finding holds: 565 → 322 µs.
  - **Refuted** all the same: over 150 µs flushed. The kernel is no longer waiting on memory.
  - At about 10 instructions per rejected row, the scan is about 8k instructions per thread, about
    7 µs. The remaining 290 µs have a cause not yet measured.
  - The suspect is code size. The unrolled 16-step insertion is inlined at each of the eight rows of
    a word, twice per iteration, which is more code than the instruction cache holds.
- **Variant 4 (frozen 2026-12-20, before its build).**
  - The eight rows of a word go through a rolled loop with one inlined insertion. The row's half
    of the word is picked by selects, not by an index, so there is no local array.
  - Prediction, 202048 × 15: **20-90 µs** with L2 flushed, **15-60 µs** warm.
  - Refutation: over 150 µs.
  - The ncu run records variant 3's and variant 4's stall reasons beside the time: no instruction,
    branch resolving, wait, and barrier. That shows whether the code-size cause holds.
- **Measured, variant 4 (ncu, RTX 5090, warm L2, 202048 × 15).** 220.5 µs against variant 3's
  292.3 µs.
  - The code-size cause holds: no-instruction stalls fell from 36.8 % to 5.5 %.
  - **Refuted** all the same: over 150 µs.
  - The count shows why. 15.7 M instructions for 15 blocks is about 166 instructions per row and
    thread, not 10.
  - A lane inserts at its n-th row with probability about 16/n. A warp runs the insertion whenever
    any of its 32 lanes does, which is almost every row for the first 512 rows of the 790. About 500
    warp-steps of a 16-step insertion fit the count.
  - So the missing term is warp divergence on the lane-local threshold.
- **Variant 5 (frozen 2026-12-20, before its build).**
  - Every 16 rows, the warp shares a floor: the largest of its lanes' sixteenth values. That lane
    holds 16 rows at or above the floor, so a smaller row cannot be among the column's 16.
  - The comparison is strict and empty slots set no floor, so the result is byte-identical.
  - Prediction, 202048 × 15 warm: **30-100 µs**. Warp insertion steps fall about 5-10×, and the
    scan nears its 10 instructions per row.
  - Refutation: over 150 µs, or instructions per row over 60.
- **Measured, variant 5 (ncu, RTX 5090, warm L2, 202048 × 15).** 201.8 µs with 14.1 M
  instructions, against variant 4's 15.7 M. **Refuted**: the floor barely changed the count, so
  divergence was not the term.
  - The SASS shows the term. In the rolled loop over a word's eight rows, every row first copies
    the 32 registers of `v[]` and `r[]`: 30 MOVs, placed ahead of the rejection branch.
  - With the select chain, the bounds test and the loop step, a rejected row costs about 45
    instructions. Variant 3's eight inlined copies cost about as much, through instruction-cache
    misses instead.
- **Variant 6 (frozen 2026-12-20, before its build).**
  - Each 16-byte word first builds a bit per row that can enter: not under the warp's floor, and
    above the lane's sixteenth.
  - The insertion runs only for set bits; a word that sets none costs about eight compares.
  - Prediction, 202048 × 15 warm: **15-60 µs**, under 20 instructions per row.
  - Refutation: over 100 µs.
- **Measured, variant 6 (ncu, RTX 5090, warm L2, 202048 × 15).** 147.4 µs with 11.0 M
  instructions, about 116 per row. **Refuted**: over 100 µs, and over 20 instructions per row.
- **Every variant on one table** (202048 × 15; times with warm L2 unless marked flushed):

  | variant | time | instructions per row | the term it removed |
  |---|---|---|---|
  | 1 | 506 µs (flushed: 661) | – | – |
  | 2: 16-byte loads | 552 µs (flushed: 565) | – | none: the loads were not the term |
  | 3: constant indices | 291 µs | 192 | `v[]` and `r[]` in local memory |
  | 4: one inlined insertion | 220 µs | 166 | instruction-cache misses |
  | 5: warp floor | 202 µs | 148 | – |
  | 6: bitmask per word | 147 µs | 116 | the per-row register copies |

- **Decision.** Variant 6 is kept: byte-identical to the host oracle, and 3.4× faster than variant 1
  with warm L2.
  - At 147 µs the call is about 0.8 % of a 19 ms DFlash2 K=7 round on the RTX 5090.
  - Each of the five frozen predictions was refuted, and each refutation named a term the law had
    missed. Measuring after every variant, not reasoning ahead of it, is what found them.
  - The remaining 116 instructions per row are not explained yet. A word that sets no bit should
    cost about 4. The next step is a count of insertions per lane on the test's columns and on
    served logits, not another variant. The test's 3072 BF16 levels give far more ties near the
    top than real logits do.
  - The served-round share is to be measured with nsys on a DFlash2 run. Both are follow-ups in
    #1626.

### Fuse Gemma 4 prefill tile bases with the assignment scatter

The prefill slice launches the packed scan from #2017, writes
one 32-bit base per expert and tile to a scratch tensor, then
launches index_kernel to fetch the bases and scatter assignments.
For at most 32 tiles the entire matrix occupies 16 KiB. Produce
the bases in shared memory and consume them in the scanning CTA
after its existing syncthreads_count. Retain the same expert
offsets, tile order and local ranks. Compare scalar and paired
input reads, early reads of ids and local ranks, and different
numbers of warps per CTA. Compare the original packed scan plus
index with a register-resident scan plus index on identical
metadata. Do not change the selector, the workspace contract or
the long striped scan in this experiment.

Expect 15–35% below 16 tiles from one fewer launch and round trip.
A single CTA can lose on 32 or more tiles. Determine where the
combined pass still wins on both native SM120 devices. Require
all job fields, inverse maps, expert and token maps to match a
serial reference. Check tails, clustered, repeated, random and
disjoint experts with varied permutations inside an expert run.
Verify forced boundaries from one through 4096 tokens.

### Coalesce prefill map writes inside the fused scan

The first scan and scatter fusion saved 1.5–1.9× on SM120 at
17–64 tokens. At 128 it fell to about parity with a separate
register scan and at 256 even lost to master. The inverse map
already writes contiguous rows, but both expert-major outputs
scatter words across the whole slice.

Test producing a packed token and expert in shared memory at the
final assignment index. After one CTA barrier, write both arrays
in packed order. This adds one shared round trip per assignment,
but makes all three final output streams contiguous. Compare
early single and paired rank loads and one or two groups of 256
threads. A second control specializes the maximum jobs per expert
using the fact that the top eight always contain distinct ids.
T<=64 can never have two jobs per expert. T<=128 can have two.
Use 8 and 16 route tile capacities and leave wider calls on the
existing control unless the larger tests justify further work.
Require all inverse maps and job fields to agree with the host.
Predict another 8–20% over the best existing scatter at 96–128
and possible losses at 32 or fewer tokens.

### Reuse the nonlinear IQ4 register lookup in embedding gathers

- **Regime.** Generic prefill embeddings on 2048 through 6144 features, 262144 or more outputs
  and an aligned destination. GGML IQ4_NL and IQ4_XS.
- **Counted law.** Each codebook lookup currently performs one data-dependent load per output.
  Apply the projection kernel’s register lookup to four packed codes in a single word, repeat on
  the high nibbles and preserve the original FP32 scaling. The same packed code word supplies
  eight outputs separated into two groups sixteen features apart.
- **Prediction.** Expect 10 to 30% less time per full gather for nonlinear IQ4 codebooks.
  Compare 64 and 128 thread schedules and inspect each format separately.
- **Check.** Exercise the original packed dispatcher and compare every BF16 output to an
  independent scalar host unpack. Use the canonical lookup tables, independently parse each sign
  bit and group scale and check id and guard integrity. Include random, repeated, short and
  offset controls. Require exact results and a conservative gain of 5% across the primary grid
  on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate. Report
  slower cells and controls separately.
- **Measured.** Confirmation on 4 GPUs gave 4.158 to 3.098 us, 1.342x paired and 1.321x
  against the faster stock repeat. 352/400 primary cells reached 1.05x, 11 were slower. The
  lowest primary ratio was 0.969x on RTX 5080 at `4096_2_64_1_16`. Other confirmation groups
  include offset 0.997x paired and 0.984x strict (25/40 slower, minimum 0.918x), short 1.001x
  paired and 0.989x strict (234/320 slower, minimum 0.912x).

### Reuse the prefill tile prefix for up to 512 tokens

Direct tests of the fused map cleared 5% against both split
versions throughout T1–256 on Ampere, Ada and Blackwell. Running
the shared prefix helper on idle groups lost 1–4% relative to
the screening kernel. Compare the same scan with four live
warps only. Keep the existing split helper and its reductions
available as a control.

For wider matrices try dividing the contiguous route tiles per
expert into two or four stripes. Each stripe scans a row of 128
experts. Add stripe prefixes of the same expert before writing
tile bases. Pair consecutive bases as two unsigned 16-bit
fields per word. At T512 all 4,096 assignments fit, and the
pairing leaves enough shared memory for a second coalescing
pass. Compare scalar and paired input reads and a second pass
that packs a 9-bit token plus a 7-bit expert. A short-map
alternative uses ballots and popcounts for bit planes of the
warp prefix instead of a chain of five dependent shuffles.

Expect 1–5% over the existing fusion from keeping extra warps
out of the prefix. At 257–512 expect 5–15% over the original
two launches. Additional barriers, bank conflicts and scatter
stores could cost more than the saved launch. Check all fields
including untouched scratch against the same CPU reference.
Leave the existing T>256 path in place if any large-slice
gain is weak or architecture-sensitive.

### Leave prefetched ids and ranks in separate registers

In the compiled short-row fusion for SM86 and SM89 the shift
of the rank into the high byte is scheduled before loading
the per-expert tile counts. This instruction consumes the
rank, adding a dependency between two otherwise independent
sets of loads. The same operation moves below the count loads
in an isolated screening kernel. Compare keeping the two
integers separately through the scan. Use the existing int2
reads on the widest row. Keep the two coalesced outputs and
all other phases unchanged.

Inspect SM86, SM89 and SM120a instructions and register counts.
Expect 3–8% on short rows with unchanged maps and no strong
gain above 64 tokens. Reject if wider rows spill, if a wave
edge regresses or if profile coverage changes.

**Decision.** Fuse up to 32 routing tiles. Keep the split kernels for larger slices.

Across 8 GPUs at T1–256, 2.409 → 1.372 µs, 1.815× paired, 864/864 ≥1.05×, minimum 1.1471×.
The unchanged split fallback at T257–4096 gave 4.500 → 4.494 µs, 1.000× paired, 0/192
≥1.05×, minimum 0.9847×. T1–16 includes small prefill slices, e.g. T7 on the measured model.
Default small-token decode dispatch is unchanged.

A/C chooses the faster split implementation by median time for each case. C keeps the tile
counts in registers and still writes global tile bases before launching index. Against that
pair B gave 2.206 → 1.372 µs, 1.649× paired, 864/864 ≥1.05×, minimum 1.0664×. D/E are
experiments from this branch that fuse the two launches with straight scatter at 256 and 512
threads. Against the fastest A/C/D/E, B gave 1.504 → 1.372 µs, 1.103× paired, 804/864
≥1.05×, minimum 0.9865×. 5 cases fell below parity with that menu.

F is the isolated screening version of this same method. Against F, B measured 1.401 → 1.372
µs, 1.019× paired, 44/864 ≥1.05×, minimum 0.9629×. Below or at T64 the ratio to F was
1.031×. B keeps the two input integers in separate registers through the scan. F packs each
id and rank into one register. The first production version using that packing issued a
dependent shift before the count loads on SM86. Wider tests did not support extending the
fusion past T256. At T512 a striped packed map fell below 0.9× on some expert sets in the
wider sweep.

The first shared scan used extra warps for dummy prefixes. In the initial board set all
active cases cleared 5% against the two split controls. On adding the 3060, three cases
missed 5% against C. The next version left only four warps doing the scan. Its real-model
median was 2.069×. On Ampere and Ada its T1–64 schedule lagged the isolated packed screening
kernel. Removing the dependency leaves the four-warp prefix intact. A single shared
primitive still computes the warp prefix for both short and long slices.

Gemma 4 26B-A4B NVFP4 on RTX 5090. BAAB, A4 prefill. Across 8 matched groups the sum of the
two published kernel times against one fused kernel gave 2.2504 → 1.0875 µs (2.0624×). The
minimum of fastest A divided by slowest B was 1.9445×. The groups covered 780/780 candidate
calls.

Separate ABBA requests agreed on both checks across all arms. The two prompt ratios were
1.0083× and 1.0128×. Steady generation C1/C4/C8 gave 1.0002×/0.9999×/1.0003×. The change is
confined to the prefill map.

The selector never repeats an expert within a token. Each expert therefore owns at most one,
two or four jobs for the three capacities. The assignment and job prefixes cannot carry into
each other. Four whole warps perform the scan. Every thread reaches each block barrier. The
existing count barrier publishes the shared tile bases. Adding the existing local rank gives
the same bijection as the old scatter. Pairs start at even indices in aligned arrays and the
final token also supplies eight entries.

The Gemma 4 MoE test passed on 5070 Ti and 5090, including the new T65, T128, T129 and T257
comparisons to the original T1024 striped path. A4, A16 and invariant prefill all matched
the corresponding leading output bytes at both sides of each change. The direct tests on
SM86 and SM89 exercise map kernels in isolation. Real-model evidence here covers one A4
model and short prompts only.

### AM. The ring tile: a verify's weight read once, by every SM, to the end (PR B): built before its entry
- **Regime.** A dense projection of a speculative round: 5 to 64 tokens (streams × (drafts + 1)), GGUF
  block formats, boards with `mma.sync` on int8 (sm_80 on).
  - Below it the kernels of a row a warp take the call (R8, `ggml_vec`), above it the prefill tiles.
  - Between them the register MMA and ggml's matrix kernel read the weight once per 8 or 16 columns, or
    leave SMs idle in the last wave.
- **Law.** Such a call lasts as long as its weight takes to read.
  - Without its arithmetic the kernel runs no shorter: RTX 3060, 8 tokens, 166.6 against 166.0 µs.
  - So the tile reads the weight once, in whole DRAM sectors, and every SM reads until the end: an even
    share of the units a CTA (`ring_grid`), as many CTAs an SM as the DRAM's banks feed
    (`ring_running_ctas`, [route rules](route-rules.md)).
  - Past the read stand the launch, a DRAM latency, the units' instructions where they outlast the
    read, and the sums of a tile cut over several CTAs.
- **Variant.** `generic_ring.cuh`: cp.async into a ring of two slots in shared memory, the codes
  decoded in registers after `ldmatrix`, int8 MMAs on. Three schedules:
  - `ring`: int8 activations, a unit of a pair of superblocks;
  - `ring.rows`: the same with split rows (GA10x, from 24 columns, where the tiles fill the SMs);
  - `ring.exact`: 16-bit activations as two int8 planes, sums in integers. Its bytes do not depend on
    the call's width, the cut or the board (DECISIONS 124).
- **Prediction.** Not frozen: written after the code.
- **Acceptance.** `ninferno_linear_generic_test` (every width against FP64, every cut with the SMs held
  by other kernels), `ninferno_linear_ring_exact_test` (bytes against a host model),
  `ninferno_linear_gemma4_token_invariance_test`.
- **Measured, 5 to 8 tokens.** route-tune, graphs of 16 copies; the summed time of seven matrices
  (1024×3840 to 17408×5120), the ring against the engine's pick without it, percent at 5 / 6 / 8 tokens:

  | | Q4_K | Q5_K | Q6_K | IQ4_XS | Q3_K | IQ3_S |
  |---|---|---|---|---|---|---|
  | RTX 3060 | -2 / -2 / -3 | 0 / 0 / 0 | +1 / +1 / +1 | -18 / -18 / -18 | -2 / -5 / -10 | -27 / -29 / -31 |
  | RTX 3090 | -2 / -2 / -3 | -5 / -5 / -5 | -2 / -3 / -3 | -8 / -8 / -9 | +2 / +1 / -3 | -20 / -24 / -25 |
  | RTX 4060 Ti | -1 / -2 / -1 | -1 / -2 / -4 | -3 / -3 / -3 | -2 / -3 / -1 | 0 / +1 / +2 | -3 / -3 / -7 |
  | RTX 4070 Ti | -2 / -3 / -3 | -1 / -2 / -5 | -3 / -6 / -4 | -4 / -4 / -4 | +3 / -1 / +2 | -3 / -4 / -9 |
  | RTX 4070 Ti SUPER | -4 / -5 / -5 | -2 / -4 / -4 | -2 / -3 / -3 | -5 / -7 / -7 | -6 / -6 / -6 | -10 / -9 / -13 |
  | RTX 4090 | -6 / -5 / -8 | -3 / -3 / -6 | -8 / -8 / -6 | -3 / -4 / -3 | -2 / -4 / -6 | -8 / -10 / -12 |
  | RTX 5070 Ti | -7 / -6 / -7 | -1 / -3 / -3 | +1 / 0 / -1 | -2 / -4 / -5 | -14 / -16 / -15 | -12 / -14 / -18 |
  | RTX 5090 | -7 / -9 / -9 | 0 / 0 / 0 | 0 / -1 / -4 | -4 / -10 / -12 | -13 / -15 / -16 | -16 / -16 / -19 |

  - Single matrices of 1024 rows lose up to 20 % on the RTX 5070 Ti and the 3090.
  - Served, one stream at depth 5 (six tokens), ms a round, the ring from nine tokens and from five:
    Gemma 4 12B Q4_K_M RTX 3060 29.76 and 29.48, RTX 4090 11.28 and 11.07, RTX 5070 Ti 12.53 and 12.12,
    RTX 5090 7.03 and 6.86; Qwen3.8 27B UD-Q4_K_S RTX 4090 23.23 and 22.58, RTX 5090 14.67 and 14.18.
- **Measured, the small formats** (DECISIONS 153). The tile's time against the best other int8 route's,
  one call after an L2 flush, 3840×3840, 3840×15360 and 15360×3840 summed, percent at 9 / 16 / 32 tokens:

  | | Q2_K | IQ2_XXS | IQ2_XS | IQ2_S | IQ1_S | IQ1_M | Q4_0 | Q8_0 |
  |---|---|---|---|---|---|---|---|---|
  | RTX 3060 | -39 / -35 / -28 | -40 / -39 / -32 | -25 / -25 / -18 | -22 / -24 / -22 | -33 / -39 / -39 | -24 / -28 / -45 | -30 / -30 / -38 | -14 / -16 / -20 |
  | RTX 3090 | -39 / -35 / -32 | -38 / -38 / -35 | -22 / -24 / -22 | -17 / -19 / -23 | -28 / -33 / -38 | -21 / -24 / -40 | -17 / -26 / -36 | -6 / -10 / -9 |
  | RTX 4060 Ti | -24 / -23 / -34 | -35 / -35 / -31 | -30 / -27 / -28 | -31 / -30 / -30 | -29 / -35 / -38 | -36 / -38 / -43 | -7 / -8 / -13 | |
  | RTX 4070 Ti | -29 / -28 / -35 | -35 / -38 / -39 | -29 / -26 / -28 | -34 / -31 / -33 | -21 / -28 / -39 | -37 / -37 / -48 | -10 / -10 / -15 | -2 / -2 / -4 |
  | RTX 4070 Ti SUPER | -33 / -30 / -36 | -35 / -35 / -32 | -28 / -25 / -26 | -34 / -31 / -29 | -29 / -35 / -39 | -38 / -39 / -49 | -13 / -14 / -24 | -3 / -3 / -8 |
  | RTX 4090 | -24 / -23 / -35 | -35 / -35 / -38 | -39 / -41 / -37 | -29 / -32 / -37 | -37 / -39 / -38 | -36 / -38 / -51 | -8 / -13 / -21 | -13 / -15 / -23 |
  | RTX 5070 Ti | -41 / -36 / -40 | -38 / -38 / -37 | -29 / -27 / -23 | -33 / -30 / -30 | -40 / -41 / -39 | -38 / -39 / -49 | -18 / -21 / -29 | -16 / -17 / -22 |
  | RTX 5090 | -39 / -33 / -38 | -40 / -37 / -36 | -26 / -25 / -24 | -27 / -26 / -28 | -37 / -34 / -36 | -30 / -37 / -56 | -21 / -24 / -31 | -19 / -23 / -36 |

  - The worst cells: Q4_0 +8.6 % and Q8_0 +4.4 %, both a 3840×3840 matrix on the RTX 4090; of the 1- and
    2-bit formats -4.5 %.
  - At 5 to 8 tokens a small matrix loses: 1024×3840 on an RTX 5090 up to 57 % (IQ1_M). These formats ask
    the tile's work there too (`ring_verify_by_work`).
  - IQ2_XXS's and IQ2_XS's codes come of one byte permute since: another 1 to 12 % off the tile's call of
    eight tokens, 2 to 18 at 32 (3090, 4070 Ti SUPER, 5070 Ti; DECISIONS 153). The table above is from
    before it.
- **Measured, the quantizer.** The tile quantizes its own activation at 8 columns where the read hides it
  (`ring_hides_quantizer`), else a launch before it does. At 16 columns its own costs what the launch
  does. The projections of Gemma 4 12B at 12 and 16 tokens, own against launch: RTX 4090 -2.8 and
  -2.2 %, RTX 4070 Ti -0.3 and +0.6, RTX 4070 Ti SUPER +0.1 and +0.9, RTX 4060 Ti -0.3 and 0. **Not
  taken**: one board of four gains.
- **Measured, the copies.** At 48 columns a unit of Q4_K reads 144 bytes of a row at a time, and Ada's
  memory is slower for it: every other unit of an int8 tile asks the L2 for the next one's weight with
  its own (`ring_reads_ahead`). Alone on its SM such a tile copies its activation past L1, from Ada on
  (`ring_past_l1`). Rounds of 42 and 48 tokens: RTX 4090 -6 %, RTX 4070 Ti -3, RTX 4070 Ti SUPER -1
  and with IQ3_XXS -4 to -5, RTX 5090 and 5070 Ti -1 to -2. What was tried beside it: DECISIONS 131.
- **Decision.** Kept.
  - The dispatch gives it every format of a GGUF file it reads from five tokens (`ring_verify`,
    `format_rules.h`), the 1- and 2-bit ones, Q4_0 and Q8_0 where an SM gets work enough
    (`ring_verify_by_work`), and every format at every width under the exact profile. To eight tokens
    a duel of the board can take the call from the rule.
  - A prompt's call of up to 64 tokens, in every format it reads, under `fast` and `int8` (DECISIONS 135).
  - The round's price follows the dispatch: past eight rows the same rule, then the tile's own law
    (`price_ring_pass`) at the activations each matrix keeps. What a round takes beside its matrices
    is the law of a step's since DECISIONS 193 (`spec/round_cost.h`).
  - Against 420 rounds a start times itself (Gemma 4 12B on eight cards and Qwen3.8 27B on three, two
    to eight streams at depths 2 to 5, int8 and BF16 activations) its error falls from 28 to 8 % on
    the mean. The depth it ranks first is 0.2 % slower than the fastest on the mean and 4.4 at worst,
    the former price's 1.8 and 14.5 (DECISIONS 126).

### Keep HC gamma and residual in registers for plain prompt rows

Only specialize Plain, which has no second write or block sigmoid, through two rounds. The other modes saw 0.60x in the broader screen. For MTP hnorm and plain HC entries expect 7 to 14% on H 2048–4096 after the small-grid path. Require exact answers and 5% on two generations. Repeat with and without inverse RMS storage.

Measured against 4f786813b on generated inputs. All / 8.276 / 7.553 / 1.096× / 941/1360 / 62 / 0.899× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). An unguarded experiment extending retention to Init and Widen fell as low as 0.60×. Repeating the final sum in every thread also failed to improve the main path. These alternatives were dropped. The harness uses the original dependent launch intrinsics without an overlapping producer.

### Share GGML affine and symmetric metadata across both nibble planes

- **Regime.** Generic prefill embeddings on 2048 through 6144 features, 262144 or more outputs
  and an aligned destination. GGML Q4_0, Q4_1, Q5_0 and Q5_1.
- **Counted law.** In GGML 32-value blocks, two groups of four consecutive values sixteen
  positions apart share one low word and the same FP16 metadata. A Q5 high word contributes two
  four-bit slices. Load both halves once. Preserve the explicitly rounded multiplication and
  addition for affine formats.
- **Prediction.** Expect 6 to 22% less time per gather on long prompts with full blocks. Compare
  64 and 128 thread schedules and report all four formats.
- **Check.** Exercise the original packed dispatcher and compare every BF16 output to an
  independent scalar host unpack. Use the canonical lookup tables, independently parse each sign
  bit and group scale and check id and guard integrity. Include random, repeated, short and
  offset controls. Require exact results and a conservative gain of 5% across the primary grid
  on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate. Report
  slower cells and controls separately.
- **Measured.** Confirmation on 4 GPUs gave 3.660 to 2.988 us, 1.225x paired and 1.204x
  against the faster stock repeat. 687/800 primary cells reached 1.05x, 46 were slower. The
  lowest primary ratio was 0.840x on RTX 3080 at `2048_6_128_1_16`. Other confirmation groups
  include offset 0.997x paired and 0.985x strict (63/80 slower, minimum 0.899x), short 1.000x
  paired and 0.986x strict (491/640 slower, minimum 0.876x).

### Retain converted pairs across the wide RMSNorm reduction

On Qwen3.8 27B the D5120, 256-thread RMSNorm with a unit offset can
appear 81 or 129 times in a group. The SASS of the prior one-barrier
screen converts each BF16 pair again after the reduction and leaves the
offset additions until after rsqrt. Retain the converted FP32 pairs,
hoist the independent gain additions while the shared partials settle,
and measure both changes separately at the same reduction order. Include
a control that retains only the gains and one with no retained expansion.
Compare two- and four-pair vector loads over fewer physical threads,
mapping each packed group back to its original logical warp tree.

The existing ten-pair scalar loop fetches every weight before rsqrt.
Expect 5–12% on short grids, with less gain on long prompts if retaining
conversions raises the register count. Preserve input and output types,
unit offset, descending sum tree, rsqrt and PDL. Check both epilogues and
all BF16 output words against master and against the one-barrier screen.
Do not update the pitched or additive specialization without a separate
experiment. Earlier #1800, #1964 and #2014 target different cases.

Initial ten-way screen at T≤64 on 8 GPUs. The single-barrier version alone measured 1.060×, or
76/96 ≥1.05×. Retaining FP32 values too reached 1.083×, 92/96 ≥1.05× with a unit offset. The
plain epilogue reached only 1.064×, 77/96 ≥1.05×. Computing the unit gains early gave 1.001×.
Packing two or four pairs per thread gave 1.031× and 0.951×. Those changes were dropped.

Result on 8 GPUs against 2206ee76a, fresh inputs and 18 mirrored rounds of 24 calls. For
aligned, contiguous D5120 unit-offset rows at or below one CTA per SM, 1.607 → 1.446 µs,
1.111× paired, 106/111 ≥1.05×, minimum 1.0426×. Misses below 1.05× were 3090 T40 1.0444×, 3090
T81 1.0427×, 3090 T82 1.0486×, 5090 T128 1.0493×, 5090 T170 1.0426×. Forced above the bound
the change measured 3.589 → 3.285 µs, 1.068× paired, 28/47 ≥1.05×, minimum 0.9578×. Keep the
existing path there, and for plain, gated, ragged and pitched calls. The new path uses the
original eight-warp addition tree, one CTA barrier and the existing PDL order. All timed and
direct edge cases matched every BF16 word and guard.

Qwen3.8 27B changed groups over six boards, 122.481 → 116.433 µs, 1.070× paired, 21/27 ≥1.05×,
minimum 1.0038×. 1252/1267 candidate replays matched across four runs and 840/1252 belonged to
groups reaching 1.05×. 6 graph entries failed the full match. Controls retained the original
launch (238.380 → 238.896 µs, 0.998× paired, 0/1 ≥1.05×, minimum 0.9978×). The IQ4_XS run on
5070 Ti required lower concurrency and context and none of its three groups gained 5%. All 12
request checks matched hashes and counters in four runs. Timings are kernel measurements. No
claim for overall throughput.

### AN. The wide tile: a prompt's call in FP16 from registers alone (DECISIONS 135): built before its entry
- **Regime.** A trunk projection of a prompt, 65 to 1 024 tokens a call, GGUF block formats, boards with
  `mma.sync` (RTX 30, 40 and 50). To 64 tokens the call waits for its weights, and the ring tile (AM)
  takes it.
  - ggml's matrix kernel and the W4A8 tiles stood here.
- **Law.** Such a call lasts as long as its tensor cores multiply, if nothing holds them up.
  - The int8 kernels reached 20 to 38 % of the int8 rate: they unpack codes, sums and scales through
    shared memory between barriers, 8 to 16 KB a stage.
  - An MMA of 16-bit values that adds to an FP16 takes half the clocks of one that adds to an FP32. A
    superblock of 256 rows takes 128 clocks a token at that rate and nothing less.
- **Variant.** `generic_wide.cuh`: a unit of 256 rows by 32, 64 or 96 tokens by the whole K, a CTA an SM.
  - No shared memory in the loop: codes and activations are loaded a step ahead, between products, and
    the warps meet in L1.
  - K cut into at most sixteen parts by K alone. The SMs that would idle in the last wave sum parts for
    others, so a token's bytes are the same in a call of any width.
  - On sm_89 a CTA of a call to 128 tokens asks the L2 for its next weights while it multiplies, in the
    formats that gain by it.
- **Prediction.** Not frozen: written after the code. The products alone were 45 % of the time of the
  first version. They are 63 % at 32 tokens, 85 at 64 and 90 at 96 now.
- **Acceptance.** `ninferno_linear_generic_test` (against FP64; a token's bytes over widths, passes,
  boards of 1 to 170 SMs, segments, and beside other kernels), `ninferno_generic_routes_host_test`
  (every part of every grid once), KL divergence from `exact` no worse than the int8 kernels'.
- **Measured.** DECISIONS 135; the plan's law and its losses: [route rules](route-rules.md).
- **Decision.** Kept, under `fast` and `int8`: every prompt call past the ring tile's 64 tokens of the
  formats it reads, and at any length a weight that keeps 16-bit activations. Its price is in the plan
  (`kWideTileCost`).
- **Open.** Between 65 and about 110 tokens a call still waits for its weights on boards of a narrow bus:
  Q8_0 on an RTX 4060 Ti loses up to 14 % to ggml's kernel. A ring tile of 96 columns is the kernel for
  them.

### The wide tile's last wave collected in slices of a unit

- Prediction before timing, d95532225 with the activation preparation update.
  Of 144 measured nine-bank wide calls on four boards, 35 assigned part
  collection to a separate kernel. A warp keeps 32 to 96 tokens for 32
  rows and three parts plus their sum. That can mean 208 data registers
  or a single warp on an SM. Instead give the same rows to several
  warps, each keeping 16, 32 or 48 tokens while reading the same row
  scales. Compare reusing the present warp grouping and regrouping for
  the new count. Expect 10 to 30% on small last waves and long parts,
  any gain at risk on 32 columns where bandwidth is the limit.
- Keep admission, every work cut and unit, the original register
  arithmetic in part order and the full producer layout. Check real
  plans, partial units, segmented outputs, gated and residual stores
  and all final output bytes. Look for corresponding improvements on
  complete projections before proposing the extra kernel work.

- Result. Keep the 16/32/32-token slices for units of 32/64/96 tokens
  and regroup the warps to finish within one wave. Keep the original
  full-width collector when the slices would need another wave. This
  leaves the producer's memory and price unchanged. An alternative
  with sixteen tokens everywhere gained 18.70% at the median but lost
  up to 42.39% on the collector and 7.14% on the whole projection.
- Nine Q4_K and Q5_K weights, fifteen widths from 65 to 1024 and
  four boards gave 109 separate collection calls in 540 plans. All
  output bytes matched the original. The median paired collector
  gains including three original-width calls were 16.87% on RTX 3090,
  19.31% on RTX 4060 Ti, 11.40% on RTX 4090 and 31.73% on RTX 5080.
  Of the 109 calls 86 gained at least 5%, the worst lost 0.87%. The
  whole projections gained 0.92% at the median and lost up to 0.22%.
  Only seven weight and board pairs used the collector at 1024.
  Four and eight passes on those pairs gained 0.37% and 0.35%.
  These are projection times with generated activations, in the
  automatic profile, with paired activation preparation on both sides.

### Narrow GDN split control, CTA publication and readout

Forecast on 2206ee76a before code. The segmented Q8 control profile on 4070 Ti shows 48 calls
with 80 splits and up to 144 CTAs. A split or norm CTA publishes writes through a group of
thread fences and a counter. A readout CTA polls, then pays another fence and two barriers
before it begins reading. No write of that CTA precedes its ticket.

* Test one release increment after a producer barrier and one acquire observation per consumer
  CTA. The last consumer alone wraps the ticket. Also test keeping producer publication intact
  while folding the consumer ticket into the waiting thread before its CTA barrier. Expect 5–20%
  if publication, not operand traffic, is the bottleneck. Use no weaker memory scope. Only narrow
  calls qualify. Keep the wide producer and all separate-fold launches unchanged.
* Separately issue the per-head log and bias loads before waiting for the split dots. Check
  whether a token-tile index bounded to four can remove runtime divisions without extra kernel
  forms. Test skipping invalid gain and weight rows in the narrow operand loader.
* Preserve grid order, weight representation, exact MMA operations, norm, summation order,
  partial storage and dependent launch. Compare every defined byte on BF16 and Q8, widths 1–32,
  whole and ragged control lines, shortest and longest supported K, poisoned scratch, zero
  counters before and after repeated graph launches. Keep all data local. Test under the real
  board policy before publication. No claim for watchdog or model speed.

Follow-up. In the first six-board matrix the early loads with an acquire poll, consumer-only
increment and a release producer reached 1.05× in 98/102 large Q8 cases above seven columns.
Token-tile arithmetic gave a higher median but more misses. Compare each step against the
unchanged producer publication. In particular evaluate early loads only, early loads plus the
single consumer barrier, and a single CTA fence. Include the same untouched mixed-precision
and wide control domains. The simplest passing form is preferred.

**Decision.** A narrow split or norm CTA publishes once through its leader after the
CTA barrier. Fold leaders issue an acquire poll followed by a single increment before their
barrier. Issue independent log and bias reads ahead of the poll. Leave arithmetic and wide
calls unchanged. The existing CTA start-order assumption remains.

**Confirmation.** Against 2206ee76a, 22 mirrored graph rounds per cell, BF16 and Q8.
4.150 → 3.776 µs, 1.094× paired, 405/441 ≥1.05×, minimum 1.0152×.
Outputs, partial bytes and ticket reset agree on all 9 boards.
5 matched 4070 Ti Qwen3.8 27B IQ2_XXS groups reached 1.0513–1.1024×.
Replay on 9 boards reached 1.05× in 44/54 cases, median 1.100×, minimum 0.9951×.
A T24 replay on RTX 5070 Ti reached 0.9951×. The original FP32 gates
can vary between GPU families. Compare every candidate with the baseline on the same board.
The gdn_gating_proj correctness test passed on 4070 Ti, 4070 Ti Super, 4090, Quadro GV100.

### Issue DFlash context partials ahead of their weights on small grids

- **Regime.** Plain and windowed drafter attention, D64 and D128, a 32-slot panel on grids up to three CTAs per SM. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  common/context_query.cuh at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The unbounded prefetch increased register pressure in the fallback
  and lost 18% on loaded D128 grids. Keep its extra registers out
  of the original kernel and use the panel instance only below three
  CTAs per SM. Check a short active context inside the panel as well.
- **Prediction.** 0.72 to 0.90 of the existing merge time on full panels. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 192 target cases, median stage time moved from
  2.1892 to 1.7409 us. The geometric mean paired speedup was 1.293x.
  The confirmation ranged from 1.228x to 1.336x per GPU.
  189 cases cleared 1.05x, 0 lost and the weakest reached 1.043x.
  Both arms passed the independent reference and byte checks.

### Read two new Inkling 2 pages with one wave of wider tiles

- **Regime.** D128/G3 prompt calls spanning exactly two 64-key pages of new inputs, with the 64-row grid above one CTA per SM and the 128-row grid below it. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/inkling2/prompt_attention.cu at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** One-page prompts lost as much as 7% to the extra warps on the last
  few keys. With a second page the wide tile amortizes its prologue,
  shortens the grid and shares the first page with more queries.
  Keep longer prompts and histories on the previous schedule except
  when the new inputs alone occupy two pages.
- **Prediction.** 0.78 to 0.94 of the current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 1314 target cases, median stage time moved from
  19.6653 to 17.4933 us. The geometric mean paired speedup was 1.117x.
  The confirmation ranged from 1.086x to 1.181x per GPU.
  1129 cases cleared 1.05x, 7 lost and the weakest reached 0.969x.
  Both arms passed the independent reference and byte checks.

### Issue DFlash context partials ahead of their weights on small grids

- **Regime.** Plain and windowed drafter attention, D64 and D128, a 32-slot panel on grids up to three CTAs per SM. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  common/context_query.cuh at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The unbounded prefetch increased register pressure in the fallback
  and lost 18% on loaded D128 grids. Keep its extra registers out
  of the original kernel and use the panel instance only below three
  CTAs per SM. Check a short active context inside the panel as well.
- **Prediction.** 0.72 to 0.90 of the existing merge time on full panels. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 192 target cases, median stage time moved from
  2.1892 to 1.7409 us. The geometric mean paired speedup was 1.293x.
  The confirmation ranged from 1.228x to 1.336x per GPU.
  189 cases cleared 1.05x, 0 lost and the weakest reached 1.043x.
  Both arms passed the independent reference and byte checks.

### AO. A Gated DeltaNet's control over a prompt's call: K split among CTAs (DECISIONS 152): built before its entry
- **Regime.** The norm, two matrices of a row a head (32 x 4096, 48 x 5120, BF16 or Q8_0) and the two
  gates over a prompt's call of up to 4 096 tokens, every board.
  - Four launches stood here, the matrices on the band's own tiles: the staged one for BF16 rows, the
    ring and the wide tile for Q8_0.
- **Law.** A matrix of fewer rows than a tile is one CTA to a tile of tokens, and the call lasts as long as
  that CTA goes through K: 4 096 columns, 64 at a time, are 120 us on an RTX 4090 at one token and at
  1 024. Only K can fill the board with so few rows.
- **Variant.** `gdn_split_chain`, beside decode's form in `bf16_gdn_norm_gating_split_k.cuh`: a CTA takes 64
  tokens and every sixteenth split of 64 columns, adds them in the order in which decode's folds do, and
  leaves sixteen partial sums an output whatever the K.
- **Prediction.** Not frozen: written after the code.
- **Acceptance.** `ninferno_gdn_gating_proj_test`: against FP64 as decode's form is, and a token's h, g and
  beta byte for byte in calls of 1 to 4 096 tokens. No prompt 1 % slower on three boards.
- **Measured.** DECISIONS 152: 250 us a layer become 4 to 6 at 27 tokens and 14 to 27 at 1 024 on RTX 40 and
  50, 360 and 409 become 7 and 157 on an RTX 3060.
- **Decision.** Kept, under the prefill profile, for BF16 and Q8_0 rows.
- **Open.** NVFP4 and FP8 rows keep the four launches, 19 us at 27 tokens on an RTX 4090 for this kernel's 5.

### Resolve paged KV moves in parallel and copy in batch order

- **Regime.** Qwen side-draft verification moves accepted KV rows once
  across every attention layer. Static plane strides already remove the
  divisions. The next cost is a serialized chain of source, destination,
  table row and page lookups per batch row.
- **Prediction before timing on 0d77e5400.** Distribute up to 32 lookups
  across lanes. Broadcast each pair in order to the same word owners,
  even where a later source overlaps an earlier destination. Expect
  1.15x or better from four batch rows. Test negative rows and fallback.
- **Evidence.** A constant grid argument did little. Empty B1 and B2 lost
  in the first experiment. Limit the change to four rows and up and use
  only the whole warps needed by the widest plane. On five GPUs, the
  serving range B4 to B8 across all seven static layouts takes 2.649 to
  2.462 us, +12.65% versus dispatch and +12.32% versus the better of
  dispatch and the constant-argument control. B4 gave +8.56% and B8
  +17.60% versus the stronger control. All 410 cells were positive, 357
  reached +5%. The forecast was optimistic for B4. This is one conditional
  kernel per verification, measured on generated byte planes.

### Overlap INT8 prefix code stores with coalesced DFlash phase loads

- **Regime.** DFlash D128 INT8 projected prefixes using the original transpose on FOLD or rotary keys. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/kv_cache/append/projected_prefix.cuh at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** Using the existing read-only frequency table alone saved 3 to 5%
  in the screen. Combine this with independent early value stores.
  The RMS XOR and downward trees agree at lane zero. Use the XOR
  version throughout to make the broadcast unnecessary, while
  preserving all BF16 rounding points and FP16 scales.
- **Prediction.** 0.72 to 0.93 of current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 560 target cases, median stage time moved from
  2.2280 to 1.9730 us. The geometric mean paired speedup was 1.113x.
  The confirmation ranged from 1.102x to 1.123x per GPU.
  505 cases cleared 1.05x, 2 lost and the weakest reached 0.988x.
  Both arms passed the independent reference and byte checks.

### Let phase producers overlap D128 draft head normalization in place

At 32Q/8K, five in-place D128 RMSNorm-RoPE calls per Qwen3.8 27B
graph currently compute angles and stage all weights, wait, then
start reading the heads. Try independent warp-local gain and head
loads, move the barrier after the RMS work, and let two extra warps
own the 64 phases while the eight head warps normalize. Also measure
two or four heads per CTA. Evaluate the original frequency table and
coalesced reads separately. The main question is whether eliminating
the serial load and reduction latency repays the extra CTA pressure.

Expect 8–20% at 8–32 tokens, less at T≥128 if more registers reduce
occupancy. Keep single-rounding D128 semantics, original FP64 angle
reduction and full in-place behavior. Check null queries, partial
16Q/2K key CTAs, 32Q/8K, 0Q/8K, guards and long positions. Restore
each input before timing a graph so every arm sees the same data.
This path has neither the D256 lane sharing of #1796 nor any prefix
cache publication. Keep the 40-head grid independent of model names.

Initial twelve-way screen on 9 GPUs. On public shapes, moving loads earlier and skipping
shared gains gave 1.080×. Moving the barrier after warp-local normalization and using an
all-lane sum gave 1.085×. Two separate producer warps reached 1.212×. Coalescing frequency
loads too gave 1.306×. Having both producers stage the gains too reached 1.335×, 396/405
≥1.05×. The screen also forced out-of-contract pair widths (4.984 → 4.311 µs, 1.129× paired,
82/108 ≥1.05×, minimum 0.9386×). Exclude those stress cases from the production comparison.

Direct comparison against 2206ee76a on 9 GPUs, 18 mirrored rounds. At T≤32, 1.792 → 1.279 µs,
1.435× paired, 468/468 ≥1.05×, minimum 1.1600×. Across 86 legal shapes per GPU at T1–2048,
2.005 → 1.451 µs, 1.370× paired, 759/774 ≥1.05×, minimum 0.9646×. Every BF16 word of Q and K
and every guard matched, including 27 additional direct controls per GPU. Ratios below one
were 5070 Ti 32Q/8K T64 P87 0.9808×, 5070 Ti 32Q/8K T64 P240000 0.9646×. The prediction
underestimated the short-grid benefit. The two extra warps can still cost occupancy on longer
grids.

Qwen3.8 27B model groups, 10.704 → 7.968 µs, 1.381× paired, 20/20 ≥1.05×, minimum 1.1073×.
722/734 candidate replays matched across four runs and 722/722 belonged to groups reaching
1.05×. 8 graph signatures failed the full match. All 8 unprofiled Qwen3.8 27B checks matched
hashes and counters. These measurements do not establish an end-to-end speedup.

On the 5090, Qwen4 35B A3B NVFP4 used the separate D256 path. All 12 traces bypassed D128. The
untouched D256 calls took 18.304 → 18.128 µs, 1.007× paired over 7 matched signatures (232/232
candidate replays). The minimum was 0.9426×. The 5090 timing run is also a bypass
control. Both of its output checks matched. All D128 model results exclude this board.

### Retire the ticket of the short BF16 HC down projection in pairs

- Regime. The fused rank-256 Qwen4 HC down projection, 9 to 16 tokens, with a ticket across
  sixteen K slices. The normal BF16 tiles of decision 281 use different arithmetic.
- Law. A 32-row tile with sixteen tokens has exactly two outputs per thread. The last CTA
  reads each of sixteen slices for both outputs in turn after the inverse norms are known.
  Issue one aligned read for both tokens per slice while the first two warps compute the
  inverse norms. Write pairs directly to the partial buffer, keeping the same fences and
  reducing slices in the original order.
- Prediction before timing. A five percent gain on the ticket path against native MMA.
  Compare SIMT, cluster reduction where available and paired writes or delayed loads alone.
  Require identical FP32 outputs, including token tails, and check all four entry kinds.
- Screen. Ten shuffled and reversed trials of 16-node graphs at each width with rotating
  and repeated data. Against the fastest existing control, all 80 serial cells on RTX 3060,
  3090, 4060 Ti, 4070 Ti and 4090 cleared five percent. On RTX 5070 Ti and 5090 the same
  isolated experiment cleared it in 31 of 32 cells. This did not test overlap with the next
  kernel. Retain the old launches when dependent scheduling or a cluster is available.
- Limits. Keep the existing code for other K decompositions and for all other formats.
  Alignment of the scratch tile is specific to the paired path. Applying it unconditionally
  also changed the original kernel's instruction listing, so that comparison is excluded.
- Independent serial recheck with CUDA 12.8. All 32 cells and 640 paired trials were at least 5% faster than the fastest eligible control. The medians for H=2048 were 19.760 to 14.048 us on RTX 3090 and 15.424 to 12.064 us on RTX 4090. This measures the fused Down only.
- Served (DECISIONS 363). The kernel never launched with a GGUF, whose mixers are Q8, so the pairing has a Q8 instance too. Qwen4 35B IQ3_XXS, `--activations exact`: +2.8% at four chats on RTX 3090 and 4090, 0 at one.

### AP. Qwen4's hyper-connection mix on int8 tiles in two passes (DECISIONS 162)
- **Regime.** The mix of a prompt's call, 1 to 4 096 tokens, and since DECISIONS 194 of a round's under
  `fast`, `qwen4_hc_mix` of rank 256, down in Q8_0 and up in an integer format, boards whose tensor cores
  take int8 (RTX 20 to 50).
- **Weight.** 83 mixes a call: 90 of the 292 ms of a chunk of 4 096 tokens on an RTX 4090.
- **Law.** Past the L2 the chain of five kernels lasts as long as its bytes take the memory: 790 MB at
  4 096 tokens. The residual is read twice and written once, its normalized copy and the gate are written
  and read.
- **Variant.** `int8_mix.cu`: the norm and the down projection in one tile, a small reduction, the up
  projection with the gate, the residual's update and the mean in the other. No normalized copy, no gate
  in memory: 490 MB. The same tiles, narrower, at every width, so that a token's bytes do not follow its
  call.
- **Prediction** (24.12, before the first run, 4 096 tokens, bytes over the measured read rate): 304 us on
  an RTX 5090, 524 on a 4090, 609 on a 5070 Ti, 761 on a 4070 Ti SUPER, 1 824 on a 4060 Ti.
- **Acceptance.** `ninferno_qwen4_hc_test` (an oracle that rounds as the tiles do, a call against its
  cuts); KL divergence from `exact` no worse than the chain's; no width slower on any board.
- **Measured.** At 4 096 tokens 389, 580, 770, 897 and 1 946 us: 78 to 93 % of the forecast gain. What is
  left over the bytes' time has no name yet. Narrow calls gain too, 1.1 to 6 times from 4 tokens on.
  DECISIONS 162 has nine boards.
- **Rounds** (25.12, DECISIONS 194). At one to four columns the first shape lost to the FP32 kernels on an
  RTX 5090 (7.8 us against 6.5 at one) and on an RTX 4090 (11.1 against 10.5): three launches, and weights
  asked for four chunks at a time. With programmatic dependent launch a down CTA now asks for its whole
  slice before it waits for its input; without it the up CTAs add the slices of up to four columns up
  themselves, two launches a mix; the rows go in four bands where the board has 64 SMs. One column: 6.6 us on
  an RTX 5090, 10.0 on a 4090, 14.7 on a 4070 Ti (15.5 in FP32), 15.8 on a 2080 Ti (21.1). Four columns: 6.5
  (7.7), 10.8 (11.4), 15.5 (16.7), 17.1 (30.7).
- **Decision.** Kept for every call under `fast`. Volta keeps the choice by width: without tensor
  cores the tiles take twice the chain's time.

### Read a wide separate MoE combine's metadata once per warp

Qwen3.8 Flash-Next Q2_0 has 48 separate combine calls per graph,
95.6 µs on a 4070 Ti Super at T1, H2560, K10. Each thread gets
its rank weights and slot indices from two rows, then reads Y for
up to eight ranks. Above eight ranks that dependent sequence runs
again. Test a warp-coalesced metadata pass: lanes 0–15 load one slot
and weight each, then broadcast them with shuffles while all Y
loads are in flight. Compare against issuing one 16-rank gather
without shuffles and an ordinary two-batch pair gather. Try 2, 4
and 8 features per thread. Keep arithmetic in rank order, including
the optional shared expert, gate and residual. No PDL change.

Predict 12–32% over 2206ee76a for fan-in 9–16 on T1–8, and a
further 5–10% for broadcasting the metadata if a single rank
window would hit register pressure. The risks are shuffle latency,
predicate-heavy tails, long grids, and register spills. A simple
extension of the eight-expert pair kernel does not count as a new
finding. Compare against that extension and a dedicated fixed-K
gather as experimental controls. Test byte parity, guards on all
sides of the output, odd fan-ins, partial packets, shared experts,
gates and residuals. Bypass fan-ins up to eight and over sixteen.

### Pipeline coalesced slot offsets before the weighted combine

A fixed-K narrow control beat the first metadata broadcast across
both initial Ada boards, exposing dynamic rank tails as another
bottleneck. Compare the same fixed-K control with reading the slot
offsets before the residual, shared and gate inputs and gathering Y
while reading weights. Test pairs of aligned slots, scalar slots
and a warp path in which rank lanes compute the row offset once and
broadcast it. Keep every index valid at odd K and never let a tail
lane leave a live shuffle mask. The 32-bit offset case requires a
checked element bound. Use 64-bit addressing otherwise.

Test K9–16, especially H2560 K10 T1/4/8 with residual. Compare the
independent rank streams against 2206ee76a, the two-rank-batch
extension and the strongest fixed-K control. Predict 5–12% on top
of fixed-K if earlier index loads can overlap the optional gate.
Large grids and plain stores may prefer the simpler control. Reject
when the new idea loses to the fixed-K option in the actual regime.

### Eliminate the slot-to-Y load chain at one or two tokens

The strongest repeated control so far preloads scalar metadata,
reads a BF16 pair for each known rank, then accumulates with ordered
FP32 FMAs. Paired slot and weight loads alone hardly improved it.
For one token, the expert-major Y buffer is a permutation of exactly
K rows. Issue those K rows in physical order before the slot values
arrive and permute the registers after both reads complete. Try a
warp-private scratch table with exactly one feature owner throughout,
without changing owners or waiting at a CTA barrier. Compare to a
fully register-resident permutation. At T2, test two passes over the
same table with each lane retaining the two tokens' features.

The first pair gather draft tested a CTA-wide transfer of a tile
between different feature owners. Here the owner never changes,
which may save both reformat and synchronization. Predict a further
5–14% at T1, but a loss at T2 if gathering the table costs more
than a second Y load. Include the strongest two independent controls,
odd and even K, nonzero gates, residuals, partial warps and exact
ordered sums. Reject a result that only beats the generic loop.

### Shrink the one-token physical gather and test an earlier epilogue load

At T1 the 64-thread shared gather won against preloaded slot-pair
controls on 145 of 200 shapes. At T2 it lost. K16 with gating showed
losses on the newer architecture. The one-token path can preload the
optional gate, shared and residual at the same time as the slot and
Y arrays, ahead of any consumption. Test both independent Y staging
and early epilogue reads with physically addressed BF16 pairs. Also
try alternating a metadata load and a Y write. Keep ownership local,
retain rank order, and avoid changing the input or output layouts.

Compare one exact-width kernel per K with a single 16-entry upper
bound or two four-entry buckets ending at 12 and 16. Never dereference
a missing input or use a padding value in the sum. A smaller compiled
menu would reduce build and code cost. Predict a further 3–8% on
gated K16 if issuing early hides the gate latency, and less than 4%
loss from the four-entry buckets. Compare all K9 through K16 against
the best of the reference pair controls at T1, including odd K,
inactive final lanes and a nonzero gate. Reject a change that wins
only against the stock generic loop.

#### Measurement and limits

The K8 pair gather evaluated separately still depended on slot_of to compute each Y address.
Its shared-tile experiment transferred ownership between lanes. Here ownership stays local
from the first physical read to the final write. No lane waits for another to finish a
shared-memory copy. The extra cost is 2,304–4,096 bytes of dynamic shared memory and eight
kernel instantiations.

At T1, fully unrolling the direct pair control reached 1.525× over master. Broadcasting two
metadata words from each lane reached 1.094×. Loading slot and weight scalars before the
epilogue inputs gave 1.077× on top of the better of master and the unrolled control.

Against all four previous controls, staging one physical column per lane reached 1.056× at T1,
but only 0.900× at T2. A register permutation without shared memory gave 0.837× at T1. Keep
only the one-token path.

Moving the optional gate, residual and shared loads to the front improved the physical gather
from 1.051× to 1.075× against the four controls. Bucket bounds at 12 and 16 gave 1.001× and
1.009×. A single bound of 16 gave 0.998×. The exact-K implementations won this comparison.

Direct comparison with 2206ee76a on 9 boards. 2.268 → 1.249 µs, 1.807× paired, 2448/2448
≥1.05×, minimum 1.2759× over 272 active cases per board. The slowest was 3060 H16384 K12 T1
mode 0, 3.584 → 2.752 µs. H2560 K10 alone measured 2.226 → 1.152 µs, 1.840× paired, 54/54
≥1.05×, minimum 1.6290×. The 22 bypass cases per board measured 2.284 → 2.276 µs, 1.000×
paired, 0/198 ≥1.05×, minimum 0.9763×.

Against the fastest of master and two fixed-K pair controls on the same inputs, 1.280 → 1.249
µs, 1.069× paired, 1754/2448 ≥1.05×, minimum 0.9000×. H2560 K10 alone reached 1.280 → 1.152
µs, 1.080× paired, 44/54 ≥1.05×, minimum 1.0000×. 89 cases fell below parity against this
stronger control. Worst case 5070 Ti H2560 K11 T1 mode 0, 1.152 → 1.280 µs. The advantage over
a preloaded pair gather is small on the two Blackwell cards.

Qwen3.8 Flash-Next Q2_0 on 4070 Ti Super. Sum the 48 combine calls per replay. The one-stream
graph averaged 95.4895 → 46.8005 µs (2.0404×) across 190 candidate replays with the same graph
signature. Even the faster A run divided by the slower B run reached 2.0396×. All four
multi-stream signatures bypassed this path. Their median ratio was 1.000×, minimum 0.9966×.
All 388 other candidate replays matched controls. Unprofiled requests (BAAB) matched 2/2
output hashes and counters. Steady generation per step measured C1 17.1955 → 17.1750 ms
(1.0012×), C4 47.4630 → 47.4995 ms (0.9993×), C8 106.6825 → 106.1555 ms (1.0050×). Prompt
ratios were 0.9999×, 1.0008×.

### AQ. Volta's HMMA tile for every block format, up to 128 columns (DECISIONS 217)
- **Regime.** Dense calls of 1 to 128 columns on Volta, whose tensor cores multiply f16 by f16 alone
  (`mma.m8n8k4`): the rounds of one to eight requests with drafts.
- **Weight.** Qwen3.8 27B UD-IQ2_XXS on a Quadro GV100, three drafts: 37 ms a round at one request, 450 at
  eight. In the second, 135 ms are the tiled route's (weights written out as f16, then CUTLASS) on a sixth
  of the file, IQ1_S.
- **Law.** A sub-core issues one instruction a clock and holds 512 registers a lane. A warp's superblock is
  350 to 650 instructions at eight columns, and one that is alone waits about 1300 clocks for it. So a grid
  of few CTAs an SM lasts as long as a lone warp's waits, and one of many as its instructions.
- **Variant.** One tile, `volta_hmma_kernel<codec, epilogue, column groups, halves, sides, own>`: codes go
  into their MMA fragments without passing through a value; the activation is converted once a call into
  that order; up to eight columns one team of four warps or two that halve K, and x converted by a launch
  or by the CTAs, by a law of the CTAs an SM and the kernels' own registers and instructions
  (`volta_hmma_form.cpp`); at 32 columns a team a side of a SwiGLU where the registers do not hold both; a
  wider call in launches of 32.
- **Prediction** (25.12, before the last three formats): 70 to 80 ms for the round of eight requests.
- **Acceptance.** A token's bytes the same at every width, cut and form (`linear_generic_test`, windows of
  1 to 71 of 128 columns, every format); no cell of 1 to 8 requests slower than before.
- **Measured.** Rounds with three drafts, ms, before and after, from a board of 60 °C: Qwen3.8 27B
  UD-IQ2_XXS 36.8 → 32.1 for one request, 66.9 → 34.1 for two, 121 → 45.2 for four, 451 → 73.0 for eight;
  Qwen3.5 9B Q4_K_M 15.7 → 15.5, 20.4 → 17.4, 30.7 → 21.6, 49.3 → 32.6. Plain decode of the 27B 25.0 → 21.8
  and 68.3 → 35.9 for one and eight.
- **Decision.** Kept for every verify call; up to four columns the int8 kernels stay where the policy
  allows them.
- **Open.** The head of 248320 rows in Q3_K takes 1.5 ms at 5120 columns of K, where the DRAM needs 0.6.

## Stage the IQ3_XXS sign masks in the unused Down planes

A 37K Qwen3.6 35B UD-IQ3_XXS prompt under fast on a 4070 Ti SUPER
spends 15% in the second expert stage (review of #2416). The GGUF
has 37 of 40 Down banks in IQ3_XXS. Test the 64-slot prompt tile.
For each 64 by 128 step its 128 threads read 256 sets of 32 weights.
Each set does eight grid lookups, four parity operations and eight
sign expansions. The expansion issues a multiply, an AND, a multiply,
an XOR and an add for four bytes. Cache the 256 grid words and the
128 pairs of lane masks once per CTA. Use the dormant sum and minimum
planes of the symmetric codec, so there is no extra shared allocation.
The fast activation and accumulation order do not change.

The two mask words per seven-bit sign index replace one parity and
the two expansions by one shared pair read and two XOR plus byte
corrections. If signing and grid reads take a third of issue time and
lose a third of that cost, expect 1/(1-1/9) or 1.125x. Shared bank
conflicts and the extra CTA barrier at the start can eat this. Try
the mask alone, both tables, adjacent sub-blocks loaded together,
and the existing one- and two-tile pipeline against stock. At 1.10x,
a 15% share would save 1.36% of that prompt before overlap. Require
a 5% win over the best equivalent incumbent on multiple GPUs with
identical output bytes. Check ordinary and transposed fragment layouts.

## Match the active width of a 64-slot IQ3_XXS Down job

The initial W4A8 idea above misses the default layout. Automatic
conversion chooses ggml_frag and w4a8_bank_refusal rejects fragment
IQ3_XXS. The A16 stage instead uses schedule 5 above 32 slots per
expert, split K of one, including under fast. The 37K prompt profile
in #2416 assigns 15% to this stage. At 1,536 tokens x 8 picks over
256 experts, there are 48 slots per expert on average. A near-uniform
job uses 48/64 of the dot products. The final job of a hot expert
can be much smaller.

Keep the job list and the K order. Compare separate column subtiles
of 8, 16, 32 and 64 and a CTA-uniform branch to a narrower inner loop.
Amortize the IQ3 signs over four or eight column tiles and collapse
the K bounds on complete blocks. Test both a single live step and
the usual ring. Repeated reads in narrow tiles can cost more than
the wasted multiplies, so compare to all equivalent 8/32/64 paths,
including an application of the existing short IQ3 kernel. If half
the time is per-column work and a quarter is empty, the upper limit
without reuse gains is 1/0.875 = 1.143x. Expect 1.05x to 1.2x on
partial jobs. Keep full jobs in the test. Require matching BF16 bits
and at least 5% over the best existing equivalent on multiple GPUs.

## Price the registers in a 32-slot IQ3_XXS Down half-job

In the first screen, one K step with a 32-slot tile beat the best
stock 8/32/64 schedule for all twelve job mixes on the 3060 and
5070 Ti. The static 64-slot two-step inner loop could spill. At
128 threads an SM with 65536 registers can fit two CTAs with
256 registers each, three at a rounded-down 168, four at 128.
Try minimum residencies three and four against two, with the same
one-step loop. Compare both 32-slot and 64-slot input jobs. The
one-step loop already removes a second live operand set. Expect
0 to 8% more where limiting registers increases occupancy without
spilling, a loss where the extra local accesses cost more. Prefer
the simple bound on a tie. Use the same signed decoder on a generic
32-slot schedule to isolate the effect of the shorter live range.

### Measurements on the fragment path

The first proposal on W4A8 stops at the layout check. The shipped
IQ3_XXS fragment bank runs register MMA in the prefill profile.
Only that path changes here. For 32-slot and 64-slot jobs the
planner keeps its chosen jobs and their order. A warp works on
four column tiles (32 slots) with one 128-value visit in flight.
A 64-slot job issues two CTAs per 64 rows. The last may return
early. Reuse the sign decoder from the narrow Down path.

In the first two screens the 16-slot variant won on some short
jobs but lost on full jobs. Two weight visits often regressed on
the 5070 Ti. A bound of four helped the 3090 but lost much of
the advantage on the 4080 SUPER in 32-slot jobs. Use three,
with 146 registers and no spills in a local SM89 build. The
unchanged 32-slot pipeline with just the sign decoder is an
additional control in the table.

Qwen3.6 35B UD-IQ3_XXS, block 16, nine ABBA/BAAB event samples
per control. Compare to the fastest of four controls per cell.
The time columns show independently measured medians in us for
2,048 tokens with skewed routing. The ratios summarize all 33
sizes and distributions per GPU after normalization to each
control's paired reference.

| GPU | Fastest control | New | Geometric mean | Lowest |
|---|---:|---:|---:|---:|
| RTX 3090 | 1149.36 | 899.07 | 1.265x | 1.125x |
| RTX 4070 Ti | 1075.71 | 826.37 | 1.262x | 1.145x |
| RTX 4080 SUPER | 849.92 | 644.61 | 1.270x | 1.129x |
| RTX 5060 Ti | 1524.45 | 1308.64 | 1.170x | 1.113x |
| RTX 5070 Ti | 1525.26 | 1364.18 | 1.120x | 1.082x |

All 165 cells beat the best control by 5% or more under both
comparisons. The 60 additional cells using blocks remapped to
K=256 or 768 also cleared 5%. An independent block 0 run
covered six devices. On the 5080 at 36,864 tokens the reference
moved from 9.91 to 12.79 ms during the run. The new launch
lost by independent medians (10.75 vs 10.06 ms) but gained
9.5% relative to its paired reference.

A fresh block 0 run put all five variants in each of 13 shuffled
trials followed by the reverse order. Compare the candidate to
the fastest control within each trial. At 2,048 / 8,192 / 36,864
tokens the ratios were 1.120 / 1.092 / 1.076 on the 5070 Ti
and 1.153 / 1.116 / 1.098 on the 5080. All 78 trials won.
The 5080 long medians were 11.783 and 10.730 ms. Separate
boundary probes on five boards matched bytes in all 180 cases,
including empty jobs, padded strides, bias and nonfinite inputs.

Activations and routing are generated. These are isolated Down
measurements. The earlier W4A8 budget cannot be applied to an
unverified server configuration. No change to narrow decode,
relocated banks, split K or the price model.

- **Measured in the engine.** The plain upload of Qwen3.6 35B on an RTX 4070 Ti SUPER, with the
  IQ2_S gate/up: prompts +5.5 % at 8K tokens, +4.0 % at 37K.
- **Decision.** Kept for the 32- and 64-slot jobs of fragment banks: [391](decisions/391.md).
## Cache the IQ2 sign selectors for grouped prompt experts

- The pinned Qwen4 35B-A3B UD-IQ2_XXS records IQ2_XXS Gate
  and IQ2_XS Up at layers 0 through 23. Both stay in published
  order. Under fast activations the grouped path launches two
  Stage::Half calls. Up consumes the BF16-rounded gate. At layers
  24 through 31 and at the first 24 layers of UD-IQ2_XS both
  tensors use IQ2_XS and the corresponding launch is GateUp.
  A wide 64-slot job requires more than 32 slots per expert and
  space for two CTAs on the SM. The short R8 paths are separate.
- Current 64-row by 128-K visits decode 256 blocks per CTA. Four
  groups in each block use the same seven-bit sign-index mapping.
  Each does parity and a three-step bit spread before the two byte
  permutes. The whole CTA therefore does 1024 parity expansions
  per visit, or 16384 over K=2048. Computing all 128 selectors
  once would replace each expansion with a shared load that can
  overlap the level lookup. Stage the 256 or 512 level words too
  as a second alternative. A branch per actual job may also save
  half of both the k16 steps on IQ2_XS when at most 32 slots are
  needed. Keep the two separate k16 scalings and the intermediate
  BF16 rounding of mixed banks. Keep activation quantization,
  integer MMA, FP32 accumulation and the epilogue unchanged.
- Before measurements. If this preparation costs roughly a quarter
  of the call and its instruction count falls by one third, expect
  1.05 to 1.12 times the speed on full jobs, and a larger benefit
  on partial jobs with the narrower body. A second body may put
  pressure on registers. Shared bank conflicts and a new barrier
  may undo the savings. Compare to the original 64-, 32- and
  16-slot bodies on a fixed list. Include parity-only and adaptive
  controls for attribution. Require whole output byte equality,
  at least five percent vs the best measured stock control across
  families and no repeatable losses over two percent.

### Apply the same IQ2 selectors to prompt Down

- On the first 24 layers of Qwen4 35B-A3B UD-IQ2_XXS the Down
  bank is also IQ2_XS, hidden 2048 and K=512. Four visits per
  CTA give a smaller window for the 128 sign rows to pay than
  the first stage's 16 visits. Each visit still performs 1024
  parity expansions and as many 8-value decodes, independent of
  the number of active columns. The schedule remains 64 slots.
- Before timing. Try staged signs, staged signs plus levels,
  adaptive jobs and the original tile, varying decode time and
  prefetch. Compare the proposed independent store-pairing change
  both on its own and combined. Do not attribute the store change
  alone to selectors. Expect 5 to 15 percent more speed at T=2048
  if the register budget holds. Require unchanged BF16 bytes and
  no repeatable losses vs the best of these controls, including
  the store-pairing variant.

### Load the IQ2_XS scales in the order of the two MMA results

- The two scales of an IQ2_XS block are FP32. Every lane in the
  inner n8 tile needs those of weight rows 2t and 2t+1. The default
  vector path preloads four first scales and reads the second scales
  separately. A scalar path issues four loads to get the same four
  words. Neither uses the consumer's natural four-word grouping.
- Before any selector or scale pilot result. Use one float2 store
  per 32 weights and one aligned float4 load of the two rows at
  the consumer. Reorder four neighboring pairs on a block boundary
  to avoid bank conflicts for the four t values of a warp and the
  16 consecutive producers in each 128-byte store wavefront.
  This changes no arithmetic or shared bytes. Try this separately
  with unmodified global levels and with the staged selectors.
  If avoiding the preload releases 32 registers and the new map
  does not add spills, expect a further 3 to 8 percent. Compare
  against all the previous selectors and the unchanged tiles.

### Reuse the activation sum plane for IQ2 parity

- Follow-up to the wide pilot, before measurements here. A 32-slot
  body on 64 rows takes 30720 shared bytes. Staging both 512 level
  words and 128 signs adds 2560 bytes. With the driver reservation
  of 1024 bytes three CTAs need 102912, 512 bytes too much on a
  100 KiB SM. Neither IQ2_XS nor IQ2_XXS needs activation sums.
  Put the signs in the first stage's 128 unused sum words to fit
  in 101376 bytes without changing a single arithmetic operation.
- On the first screen the 32-slot control kept the lead for some
  short jobs on Blackwell. Compare both narrower native prompts
  and pairs of 32-slot tiles over the existing wide list. Keep the
  64-slot original, 32-slot original, 16-slot split, alternate
  carveout and pair-only Down controls. With three CTAs sharing
  an SM expect 5 to 15 percent more speed than the narrower tile
  as long as register pressure permits three. A limit of 168
  registers may need enforcing if the compiler crosses it.

- **Measured in the engine.** Qwen4 35B UD-IQ2_XXS on an RTX 5070 Ti: the Down call 1,161 to 900 us,
  gate/up 1,965 to 1,673, prompts +4.8 % at 8K tokens and +4.6 % at 37K.
- **Decision.** Kept: [381](decisions/381.md).

## Complete IQ2_S Down visits on the wide fragment-order prompt

- The pinned Qwen4 35B-A3B UD-IQ2_XS has 24 IQ2_S Down banks, and
  UD-IQ2_XXS has eight. K=512, H=2048, 256 experts, top eight.
  Even under fast, IQ2_S in fragment order takes register MMA.
  The GateUp bank can be on W4A8 independently. With 13 to 32 slots
  per expert the job has 32 columns and above 32 it normally has 64.
- Keep the accumulated k16 groups in order. With 32 columns the
  128-thread CTA holds 16 FP32 results per thread and one visit of
  two 32-value weight runs. Use the existing IQ2_S selector table,
  comparing it separately in the generic loop. Unlike IQ3_XXS,
  IQ2_S has eight scales per visit, a 2048-word staged grid and
  two byte selects per lane. The sign of a value needs no parity.
- Before timing. Try the single-visit tile of the IQ3_XXS Down
  proposal, 32 columns with one to four resident CTAs, plus the
  full 64-column variant. At K=512 this may save 10 to 30 percent
  of elapsed time over the best 8, 32 or 64 slot control. A larger
  staged grid may cost that on short jobs. Require at least 5 percent
  in speed on several generations, no repeatable losses over two
  percent and full BF16 equality. Test K=256 and 768 as well before
  proposing the short-K dispatch.

### Decision after screening and confirmation

- Use one step in flight and the 32-slot tile with three blocks
  per SM as the register budget. Four blocks did better on Ampere
  in the screen but incurred spills, and lost ground on the RTX
  5090. Keep one choice across devices. The common IQ3_XXS loop
  takes the decoder as a template argument. The 82 SM89 device
  functions in the IQ3_XXS fragment compilation kept the same SASS
  instruction words across the refactor.
- Confirmation compared public Qwen4 35B-A3B IQ2_S Down tensors
  (UD-IQ2_XS layer 12, UD-IQ2_XXS layer 28) with generated
  activations and routing. On RTX 3090, 4080 SUPER, 4090 and
  5070 Ti, 124 real-weight cells gave a geometric mean of 1.356x
  vs the deployed tile and 1.252x vs the fastest measured control,
  including the staged selector alone. The minimum paired median
  was 1.063x. There were 32 extra cells at K=256 and 768.
- The metric is a median of seven ABBA and BAAB ratios per arm,
  timed with CUDA events on single-node graphs. Across both banks
  all 1412 full output comparisons including controls matched.
  The long call at T=36864 on the RTX 4090 was noisy. Five of
  seven quartets improved but the separate medians regressed
  from 7689 to 8122 us. Keep that cell in the evidence. A new
  4090 ran the same case in 8993 vs 8074 us, all seven pairs
  faster. These timings cover just Down.

- **Decision.** Kept, one kernel with IQ3_XXS: [391](decisions/391.md).

## Reuse probability fragments across INT8 grouped PV columns

- **Regime.** Qwen3.8 27B and Qwen4 35B trace, D256 grouped INT8, 24
  query heads with four KV heads in a cached side-draft tile and sixteen
  with two KV heads in append tiles. The cached schedule maps six warps
  to three sets of sixteen query rows with thirty-two keys in each tile.
  At batch one the profiled 4070 Ti spends about 257 us in 16 calls.
- **Law.** The current PV loop reloads the same 16x16 probability fragment
  through volatile LDMATRIX.X4 for each 8-column output fragment. With two
  consumer warps per row tile that is 16 loads per K half. Move K outside
  the output loop to reuse the probability fragment across columns. Each
  output still consumes K in original order. This takes 32 volatile x4
  loads to two at the six-warp geometry and eight to two for four-output
  decode tiles. These savings may increase scheduling pressure on registers.
- **Alternatives.** B interchanges the PV loops. C uses the fact that
  issue_kv_tile zero-fills both the V code and its scale for every invalid
  key. Consume the full rectangular V tile in eight-value packets with
  exact pairwise widening and multiplication, with no second key predicate.
  D combines these changes. E keeps the scalar code conversions and
  removes the second key predicate alone. This is separate from the
  context-query and prompt decoders in #2077 and the FP8 and K8V4
  grouped schedules of #2099 and #2106.
- **Prediction before timing.** B saves 4–12% on the sixteen-fragment
  schedule, C 4–18% where V producers are scarce, D 6–24%, E 0–3%.
  The short append geometry may see little change or regress from register
  pressure. Reject systematic loss above 1% in served branches. Require
  at least 5% on multiple boards with bitwise cache and partial agreement.
- **Correctness.** Exercise append and read-only views, valid and padded
  rows, paged tails, mixed side positions and both head counts. Check
  every represented byte of the cache and all FP32 partials. Test paired
  half arithmetic over all signed bytes and scales before accepting C/D.

- **Second pass, before timing.** Cached PVNtPerWarp=16 had inconsistent
  latency after the loop interchange. Keep that register-heavy path intact.
  D reached 8–15% on H16 decode at 579 / 3019 keys but 3–4% at 111 keys.
  Next test the dense grouped decode schedule across one to three row
  tiles, including H24. Two QK producer warps split the keys of a row tile.
  Both warps publish their partial denominators, run a named barrier,
  reload both halves and both update the same sum. Only the first warp
  writes the result. Consume those two halves exactly once in the first
  warp after the already required CTA barrier, using the original alpha.
  This removes one named barrier per key tile with no new dependence or
  change in floating-point order. Also test a packed pair of probability
  stores, since neither swizzle changes the low bit of adjacent columns.
  F combines D with deferred denominator reads, G combines D and packed
  probability stores, H combines both, I uses the deferred reads alone.
  Expect 2–7% incremental savings over D, potentially erased by pressure
  in the PV phase. Compare each to the original and D before retention.

- **Confirmatory design before timing.** Retain D on decode tiles with
  32 keys where the V conversion needs more than four packets per loader
  thread on average (1024 packets to 192 lanes across six loader warps).
  At twelve loader warps each lane has less than three packets and the
  exploratory pass showed regressions. The four-packet cutoff separates
  the two issued schedules. Keep the 64-key tiles and prompts intact.
  Predict 8–20% on one row tile and 0–10% on three, allowing for register
  pressure. Check both kinds of input, masks, the four compiled head
  mappings and non-power-of-two splits. Include an unchanged two-row
  control and the delayed-sum/packed-store alternative to diagnose
  interactions. Defer the extra changes unless gains are reproducible.

- **Final confirmation before timing.** H had the best worst-case gain
  in direct replay and higher coverage on three row tiles. Keep H for
  grouped 32-key decode with two QK producers per row tile and over
  four V packets per loader. Keep parallel queries, including side
  drafts, out of this specialization. Compare the final implementation
  alone to master. Expect 5–12% on live one-token captures. The stronger
  D and F controls from the first experiments remain in the report.

### BJ. Retain the single BF16 row of a register-MMA projection

- **Regime.** The Qwen4 35B shared expert uses a one-row BF16 projection
  of width 2048. On a production eight-stream trace its 40 launches of
  RegisterMma w1x16 cost 169.1 us on a 3090. On a device using clusters
  the equivalent w1x8 c8 has 40 calls at 3.25 us on a 5070 Ti. The matrix
  is only 4 KiB plus 4 KiB per token of input. The generic reduction
  still stores 15 × 16 × 8 FP32 partials per non-cluster CTA. Only
  15 × 8 of these are consumed by the live output. In the cluster case
  only one sixteenth of each rank's partial tile reaches the output.
- **Prediction before timing.** Retain the same BF16 MMA operand order,
  warp K assignment, sequential warp reduction and sequential cluster
  rank addition. Store only the first quad of every warp's first row.
  Compare a compact epilogue with a short prefetched dot-product loop.
  For clustered reductions also compare emulating all logical ranks in
  one CTA, with one warp computing the eight independent rank sums before
  the ordered fold. The latter avoids both distributed memory barriers.
  Expect 1.15–1.65× at decode widths and 1.05–1.35× for wider calls.
- **Acceptance.** Compare against the actual selected register-MMA
  geometry and other applicable schedules. Byte equality with the source
  kernel includes padding and partial token tiles. Check independent
  dyadic CPU results, realistic arbitrary BF16 activations, row offsets
  and strides. Repeat across multiple GPUs, 1–32 tokens, hot and rotated
  working sets. Reject policy changes, a change to the summation order,
  PDL violations, or speed claims without production traces.
- **Prior work.** #1651 is a ring tile family and #459 concerned pricing
  a one-row low-bit projection. The multi-row clustered BF16 path for
  grouped GDN matrices is a different regime. The proposed change never
  exposes the unused 15 rows to a downstream reduction.

### BK. One live row under a clustered register-MMA reduction

- **Regime.** The one-row shared gate used with eight cluster ranks and
  eight K warps splits 64 logical accumulators over eight SMs. Simply
  packing four accumulators into each of sixteen physical warps regressed
  against the strongest schedule. In row293 on the 5090, K=2048 warm
  took 1.641 rather than 2.185 us, but rotating inputs took 2.875 rather
  than 2.560 us. Asking for all inputs together reverses this cold loss
  at the cost of a long startup and 91 registers for an eight-turn bound.
  The compact noncluster kernel from BJ keeps its original 16-warp sum.
  It cannot replace this schedule because its reduction order differs.
- **Prediction before timing.** When K <= 2048 each of 64 logical warps
  performs at most one step. For K <= 4096 it performs at most two.
  Compare a CTA of 16 or 32 physical warps that prefetches just this
  many steps, a 32-warp CTA with the straight loop, and the original
  cluster split with parallel distributed shared-memory (DSM) reduction.
  Compare a pull of each rank's compact sum against a push of uncombined
  partials to rank zero. Both folds preserve ascending K-warp and rank
  order. Expect 1.08–1.28× for at least one mechanism on warm and
  rotated 2048-column inputs. A failure at larger K is plausible because
  the clustered control streams the operands over eight independent SMs.
- **Acceptance.** Use row303's full menu to identify competitive existing
  geometries. Include C8, C2 and W16 in every trial. Check the same dyadic
  CPU oracle, all output bytes, partial final steps, strides, row starts,
  guards and token counts as BJ. Keep a proposal only if subsequent
  production profiles also improve. No GPU name or model identifier
  may participate in dispatch.
- **Measured, BJ and BK.** Keep the compact noncluster warp fold and
  the parallel pull of eight rank sums. Both preserve the selected
  schedule's addition order. Flattening the ranks into one block lost
  134 of 224 trials. Pushing individual warp results through DSM lost
  56 of 392. The pull won all 392 against the best of C2, C8 and W16.
- **Prediction check.** Relative to the fastest shipping register-MMA
  geometry, the 16-warp path measured 1.176× at T=1 and 1.150× at
  T=9–32, inside BJ's ranges. The clustered path at K=2048 measured
  1.566× warm and 1.579× rotating operands, above BK's 1.08–1.28×.
  These are geometric means across the measured widths and devices.
- **Controls.** Compare all 18 or 20 register-MMA schedules on RTX
  3060, 3090, 4060 Ti, 4070 Ti, 4070 Ti SUPER, 4090, 5070 Ti and
  5090. Each T from 1 to 32, K in 1024, 1536, 1984, 2048, 2080,
  3072 and 4096, warm and rotating operands after a 128 MiB sweep.
  Seven alternating ABBA/BAAB samples per rival, 16 projection nodes
  in one graph per leg. Take the median of each arm's pair
  averages. The best existing schedule to compact went from 2.777
  to 2.260 us (1.229× geometric mean). All 3584 cells beat 1.05×
  on both halves, with a 1.081× minimum on the combined samples.
- **Other families.** A separate linked run compared W16 or C8,
  Scalar and each admitted staged kernel on five GPUs at T in 1, 4,
  8, 16, 24 and 32. Compact won 420 of 420, with 417 at least 1.05×.
  Three comparisons to Scalar at K=1024, T=1 on the 4060 Ti and
  4070 Ti were 1.032–1.043×. No exception by device or model.
- **Production.** The Qwen4 35B A3B BF16 shared gate at K=2048 on
  3060 (IQ1_S), 3090 (IQ3_XXS), 4060 Ti and 5070 Ti (IQ2_XXS),
  1, 4 and 8 streams, startup timing at its default. Across matching
  CUDA graphs the node took 3.877 to 3.114 us per call, 1.245×
  geometric mean with 1.098× minimum. Both BAAB pairs cleared 1.05×
  in all 12 comparisons. All eight live output hashes matched.
  Unprofiled steady rounds were 0.998–1.005×. Exclude an earlier
  build that changed the dense benchmark digest and unrelated route
  choices. Keeping the device implementation with MoE leaves the
  benchmark input set and the selection rules intact.

### Remove per-quartet 64-bit division from the Volta MoE activation pack

- **Regime.** A Volta tensor-core expert prompt takes BF16 token rows and prepares its
  permuted FP16 planes once. The existing per-quartet conversion computes two 64-bit row
  coordinates, even when every input and output row has the same width.
- **Prediction.** Process a contiguous plane as a 1D grid. For padded and strided rows,
  launch along the row dimension and test only the live column. Compare four- and
  eight-value packet loads. Force the four-value path on misaligned pointers. Expect
  10–30% shorter times, especially for activations that fit in cache, given scalar
  conversion cost. Preserve the existing conversion exactly, including overflow.
- **Acceptance.** Compare against the current kernel and its repeat. Verify all 65,536
  BF16 encodings by byte against stock and with a finite CPU clamp, rounding and
  permutation oracle, strided tails, zero-fill, unaligned packets and guard regions.
  Require a 5% aggregate margin on two GPUs and a direct Volta run for a release claim.
  Distinguish portability runs from the live route. No matrix throughput claim.

- **Confirmation plan.** The 8-value packet won the contiguous domain on V100 by 11%,
  avoiding any loss above noise. The 2D padded version was marginal and the small-packet
  variant regressed, so keep the original code on every strided or padded input.
  Repeat the original widths plus extra widths and boundary lengths. Include a separate
  seed and the fallback. Require a direct SM70 run and at least one other device.
- **Measured.** Final operator comparison across 2 boards in the selected regime,
  1.116x, 118/198 at 1.05x or better, 8 below 1.0x, minimum 0.971x. The weakest cell was RTX 3070 flat K=2304, rows=2048.

### Merge short speculative groups with eight-lane subgroups

- **Regime.** BF16 speculative group finalization, WS23d geometry in the December register, 1 or
  4 rows of 2 to 16 columns. The launch uses 512 or 1024 threads. Test the complete non-sparse
  group and conditional emission kernel on SM80 through SM120. Raw and adjusted support 2 to 8.
- **Counted law.** A 32-list merge of eight valid ranks fills 256 out of 2048 slots. One warp
  can merge four pairs and then combine the four outputs in registers. Four such warps produce
  32 keys for the terminal warp. Each merge needs one block barrier instead of four and retains
  full score precision.
- **Prediction.** Expect 10 to 30% off group time at supports two to eight. Check the cost of
  the new branch above eight and at one.
- **Check.** Independently rank all groups on CPU, including ties above 65536, and compare all
  stored ranks, counter resets and emitted state against the shipping binary. Check the
  singleton, adjusted and wide controls. Require exact results and a conservative gain of 5%
  across the primary grid on at least two GPUs. Reject repeatable control regressions above 2%
  in the aggregate. Report slower cells and controls separately.
- **Measured.** Confirmation on 5 GPUs gave 10.174 to 8.241 us, 1.234x paired and 1.225x
  against the faster stock repeat. 960/960 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.108x on RTX 2080 Ti at `262144_1_1_3_5`. Other confirmation
  groups include singleton 0.995x paired and 0.979x strict (318/400 slower, minimum 0.913x),
  wide 0.994x paired and 0.986x strict (1055/1520 slower, minimum 0.926x).

### Remove per-quartet 64-bit division from the Volta MoE activation pack

- **Regime.** A Volta tensor-core expert prompt takes BF16 token rows and prepares its
  permuted FP16 planes once. The existing per-quartet conversion computes two 64-bit row
  coordinates, even when every input and output row has the same width.
- **Prediction.** Process a contiguous plane as a 1D grid. For padded and strided rows,
  launch along the row dimension and test only the live column. Compare four- and
  eight-value packet loads. Force the four-value path on misaligned pointers. Expect
  10–30% shorter times, especially for activations that fit in cache, given scalar
  conversion cost. Preserve the existing conversion exactly, including overflow.
- **Acceptance.** Compare against the current kernel and its repeat. Verify all 65,536
  BF16 encodings by byte against stock and with a finite CPU clamp, rounding and
  permutation oracle, strided tails, zero-fill, unaligned packets and guard regions.
  Require a 5% aggregate margin on two GPUs and a direct Volta run for a release claim.
  Distinguish portability runs from the live route. No matrix throughput claim.

- **Confirmation plan.** The 8-value packet won the contiguous domain on V100 by 11%,
  avoiding any loss above noise. The 2D padded version was marginal and the small-packet
  variant regressed, so keep the original code on every strided or padded input.
  Repeat the original widths plus extra widths and boundary lengths. Include a separate
  seed and the fallback. Require a direct SM70 run and at least one other device.
- **Measured.** Final operator comparison across 2 boards in the selected regime,
  1.116x, 118/198 at 1.05x or better, 8 below 1.0x, minimum 0.971x. The weakest cell was RTX 3070 flat K=2304, rows=2048.

### AY. A short MoE's eight-way combine with one BF16 pair per lane
- **Regime.** Generic MoE, separate combine with eight experts, H=2048–5120 and
  T=1–16 on SM70 to SM120a, including the A16 path. Baseline 2206ee76a,
  `combine_kernel<0>`. CW15 (#1836) found that specializing eight experts and
  pairing their indices alone regressed. This proposal changes where the
  permutation runs. Fused R8 and native Gemma4Moe bypass this operation.
- **Law.** The current CTA covers 512 features of a token with 64 threads.
  Each thread needs the slot indices before it can read any of its eight
  16-byte Y vectors. A CTA covering 64 features across all T tokens can read
  the 8T slots in order immediately. A warp stages eight consecutive slots,
  each thread copies two 16-byte vectors into a 1024T-byte shared tile, then
  the warp takes its token's slots in rank order, one BF16 pair per lane.
  Saves one dependent load (L2 latency at eight warps in isa_facts.json,
  94–143 ns). The new cost is a shared store, barrier and eight shared reads,
  offset by reducing 64 FMAs per lane to 16. Test 64 and 128 features per
  tile (B and C), and ordinary 2- and 4-value gathers (D and E) as controls.
- **Prediction** (28.12, before code). H=2816, 2048 and 4096, unshared store:
  T=1–4 expect 0.72–0.91 times baseline for B, 0.80–0.98 for C, 0.85–1.00
  for D/E. At T=5–16 expect 0.85–1.05 for B/C, 0.88–1.06 for D/E. The tile
  can lose to a gather if the ticket barrier dominates the saved latency.
- **Acceptance.** Byte equality for the full permutation and the optional
  shared expert, gate and residual including partial final tiles. Verify
  FP32 rank order independently. Require at least 5% over current master
  on multiple generations without a repeatable loss over 2%. Pick a tile
  only where it beats the simple gather control. Same PDL protocol, no
  workspace or state change. Require production Op controls before adoption.
- **First screen.** Warm ABBA on RTX 2080 Ti, 3060, 4070 Ti and 5070 Ti.
  B fell to 0.77x and C to 0.74x on wider calls. The straightforward two-value
  gather D gave the strongest minimum (1.023x) across H=2048,2816,4096,5120,
  T=1–16 and store, shared and gated stores. It wins without staging.
- **Production test frozen before implementation.** Keep the D geometry but
  give the existing kernel a vector width and retain its grid order, PDL,
  and epilogue. Expect 1.10–1.30x geometric mean against 2206ee76a, ordered
  FMA and exact packed output over all epilogues and adjacent controls. The
  separate eight-way combine covers one BF16 pair per lane through the short
  planning band. Wider calls keep the old path. Compare the earlier D layout
  too. Same acceptance gate. No fallback is changed to force the combine.
- **Second screen.** Keeping the original grid order and loading metadata
  after the shared expert was slower than D on all eight devices. On GV100
  the former lost in 46 of 192 cases, while D lost in two (largest H, T=15
  and 16, store only). A 128-CTA grid of the old width covers 65536 output
  scalars. At that size the wider packets can already use many SMs. Test
  adjacent feature blocks per token and preload the rank metadata before
  optional inputs. Predict D's 1.18–1.30x means at ordinary sizes. Keep
  the original packets above that grid size if wide-call losses reproduce.
- **Third screen.** With D's order the candidate averaged 1.18–1.33x on
  nine cards. The wider sweep revealed two caveats. GV100 lost 2% even on
  calls outside the new dispatch where a templated fallback changed the
  generated code. Above 128 original CTAs the small packets lost up to 15%
  on RTX 3060. Retain the wide kernel verbatim. Use an empirical ceiling
  of 96 original CTAs, the range with no losses across the six-device
  width sweep, and test the corresponding longer, narrower calls as a
  holdout. Predict at least 1.10x in aggregate and neutral speed outside.
  The real Qwen4 35B trace on RTX 4060 Ti includes 24 x 2048 output
  scalars (96 CTAs) as well as smaller grids.
- **Result, 2206ee76a versus pair gather.** The short grids benefit
  from less register pressure and more CTAs. A shared tile cost more than
  it saved. The retained path keeps the original gather and ordered FP32
  FMAs, with a BF16 pair per lane, no staging, and no new allocation.
  The original kernel handles every other fan-in and larger grids.
- **Measurement.** Warm, ordered-stream CUDA Graphs, nine ABBA samples
  with 96 nodes per graph, reporting geometric means of per-cell median
  paired speedups. Tested Quadro GV100 and RTX 2080 Ti, 3060, 3090,
  4070 Ti, 4070 Ti SUPER and 4090, with plain, shared and gated stores.
  On the initial grid above, the 1,113 changed cases took 1.830 to 1.460
  us (geometric means), 1.253x versus the predicted minimum of 1.10x.
  The 231 unchanged controls measured 1.000x. A second sweep over 14
  widths from 520 to 8192 and ten token counts from 1 to 32 gave 1.265x
  across 1,701 changed cases and 1.000x across 1,239 controls. These
  sweeps overlap. The previously untested longer narrow calls (T > 16)
  alone gave 1.206x over 504 cases. All changed cases improved, with
  three and nine below 1.05x respectively (2080 Ti, minimum 1.025x).
  Compare only the separate kernel. Neither an Op nor an engine speedup
  follows from these numbers.
- **Correctness.** The graph harness compared both paths byte for byte
  with guarded output and a separate ordered-FMA reference for ungated
  results. The layers test checks all six epilogues independently with
  exact sigmoid cases. It crosses the dispatch boundary in both T and H.
  The SM120a object passed the PDL pre-wait load audit.

## Stream Q4_K and Q5_K Store as one 128-bit nibble request per lane

Qwen4 35B-A3B's RTX 4060 Ti single-stream verify graph spends
1713.53 us on 30 Q4_K 12288×2048 projections and 1311.61 us
on a Q5_K 248320×2048 head. Both use the register MMA four-way
split with activation sums from the MMA with ones. At a 144-byte
or 176-byte block pitch, every other 64-byte nibble span starts
halfway into a 32-byte sector. Two independent 32-byte requests
then address the same middle sector. The published block must
stay byte-for-byte unchanged.

Try issuing one contiguous 64-byte request across the lane quad,
each lane holding 16 bytes, then an adjacent-lane exchange of
two words when computing. That should reduce eight nibble LDG
instructions to four per two K steps of two rows, and visit the
middle sector once. Separately test distributing the 16-byte
header, fast exact six-bit scale extraction and a compact loop
for full K packets. A fourth control evaluates whether exact FP32
activation sums of four groups can be shared by pairs of live
columns without a separate sums plane. The sum order must stay
identical. Keep all existing Store, Tiled, R8 and W4A8 paths as
controls including the cost to pack activations where necessary.
Do not count kernel variants as independent findings.

Predict at least five percent on short-to-medium N at T4 if
sector duplication limits issue. The long head is closer to its
bandwidth limit. Measure both, reject arithmetic drift, new
scratch or a result explained by changing the K partition.

## Bound the Q4_K and Q5_K packets retained by each K warp

The first Qwen4 35B-A3B Store comparison shows that the 2048 by
4096 tile can clear five percent on both Ampere cards, but the
first prototype ranks the unpipelined calls better at a larger
CTA count per SM and the paired calls better when there are few.
The 248320 head stays bandwidth bound. The previous timing used
a single event interval as short as 10 us and showed visible
one-microsecond steps.

For the bounded row-grid regime try a single K packet for the
eight-way partition, where the menu initially tried two packets.
A six-bit scale packet can be cheaper than a second weight load
issued early if it allows another resident CTA. Paired activation
sums must remain exact at T1..4. Predict five percent over all
applicable A16 controls on the small complete Store tile, keep
the same K partition per schedule and disallow board-name
selection. Repeat with rotating weight addresses for sixteen
layers under a single CUDA event, beside repeated addresses,
before deciding. Include controls on other shapes and GPUs.

## Give each two-way K reduction its own Q4_K or Q5_K row tile

The unmodified relative selector picks w2x2 at 2048 by 4096 on
one Ampere board and w1x8 on another. Changing to the preferred
K split of an experiment is inadmissible since the sums can change.
The first complete-tile experiment only measured four or eight K
warps. Extend it to two, comparing two independent row fragments
in one CTA against two CTAs with one row fragment each. The
second arrangement doubles the CTAs in the grid, a potential gain
where only one or two waves fit the original grid. Both keep the
same butterfly-free sequential K order and the full two-group sum
optimization from the earlier experiment.

Predict five percent at the 2048 by 4096 Store for each board's
original schedule against the fastest previous schedule. Measure
T1..4 and expose the nearby shapes separately. Use the same
16-layer graph in two cache regimes. No board ID, model identifier
or forced K schedule may be used for admission.

## Compact the output of the two-group Q45 activation sum

For T1..4 only the first two lanes of each four-lane group own live
columns. The existing final reduction publishes four floats from every
lane, waits, then asks one warp to read all other warps' partials. On
the largest Ada and Blackwell boards the original Store selects a
sixteen-way K split even at T=1. Reducing sixteen values with four
accumulators per lane stresses both the LSU and the register file.

Store two aligned pairs in contiguous shared-memory columns only from
the two live lanes, and assign two warps one row fragment each to
reduce 32 final values. Both warps visit K in the same increasing order,
including warp zero first. No additional cross-warp synchronization.
Compare a one-warp paired-reader alternative as well as an unmodified
reduction. Test with the original 16-way split on these boards and with
the 2-, 4- and 8-way splits from smaller devices. Use a single held
packet and the prefetched alternative. Predict a five percent gain over
the existing 16-way schedule at T4 with K=4096. Check lower widths,
neighbouring shapes and all existing schedules separately.

## Validate the compact Q45 Store at one grid wave

The two-warp reduction with a broadcast header and packet overlap,
using the existing eight or sixteen K warps, has the best combined
behavior in two activation formats. Preserve that implementation for
all boards. Confirm both Q4_K and Q5_K against paid A8 launches too,
including the vector kernel, its bounded T4 twin and the small integer
MMA tile on the same buffers. MMQ starts at T5. There is no A8 result
substitution and the new kernel is only a same-K implementation of
the original A16 dispatch.

The packet uses just over 100 registers, so WK8 fits two CTAs and
WK16 one CTA per 64K-register SM. At more than one wave of output rows
traffic will limit the value of the epilogue optimization. Predict a
five-percent win for the original WK8 or WK16 where all CTAs fit into
one wave and each warp has at least two passes. Compare T1..4 and
multiple adjacent grid and K counts to find counterexamples.

### Compact Store result and scope

The winning body is one change across Q4_K and Q5_K. It replaces
four of the eight 128-element activation-sum MMAs by using the empty
half of the column group to compute the next sum. It trades a pair
of 64-bit spans between adjacent lanes to issue one aligned 16-byte
nibble load per lane. Two warps reduce the live tile in K-warp order.
The memory layout and buffers stay unchanged. No extra conversion,
launch, activation scratch or persistent cache is needed.

Admit the existing nonclustered WM1 WK8 or WK16 Store on SM86
and SM120 only at T1..4. Use complete 16-row CTAs, 2..8 complete
128-element steps per K warp, and at most one wave of 16 warps
per SM. With at most one CTA per SM require WK16. Keep the existing
body on other shapes and whenever the launch cannot supply aligned
pointers or already has activation sums. The guard follows a sweep
of the K steps. At 24,576 columns a warm Q5_K call fell to 0.947
times the fastest A16 on the 5090. The SM89 screen had many misses.
Both stay on the existing path.

At 2206ee76a, ten paired and order-reversed turns per cell compared
the eligible bodies to all available A16 controls, including two and
eight CTAs per cluster on Blackwell. Cells include both a rotating
16-address graph and a graph primed at one address. They cover RTX
3060, 3090, 5070 Ti and 5090. The new output matched the old A16
schedule bit for bit at the same K split.

| Format | Cells at least 5% faster | Minimum | Median | At least 5% faster including paid A8 |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 216/216 | 1.059× | 1.215× | 148/216 |
| Q5_K | 208/216 | 1.000× | 1.172× | 150/216 |

The A8 comparison includes its own input preparation. Short T1..2
can favor activation quantization. At T3..4 the combined results
including A8 reach 1.05× on 206/216 cases. There is no new precision
decision. The selector keeps previous evidence on the original
schedule with its original fitted features. The live description,
standalone physical ranking and launch use actual extracted resources.
Repricing the prior evidence had changed 143 of 47,196 decisions,
including regressions between unchanged operators. The final replay
retains all 47,196 choices and relative scores. No selection golden
changes.

The two new schedules use 2,048 and 4,096 static shared bytes per
CTA. The Linux CUDA 13.4.92 facts on both targets and the Windows
CUDA 13.4.59 SM86 facts retained the 348 previous entries each.
They added four spill-free instances per target. The peak register
count across these builds is 122 per thread.

On a four-stream BAAB profile, matching the changed graph positions
individually gave the following sums in microseconds per replay.
Each arm uses the median of two per-run replay medians. Verify the
node ID, ordinal, shape and kernel on every replay. The first Gemma
run pooled 46 unchanged calls with the seven sites of interest.

| Board | Model | Type | Calls | Old → compact µs | Ratio |
| --- | --- | --- | ---: | ---: | ---: |
| 5090 | Gemma 4 E4B-it Q4_K_M | Q4_K | 7 | 68.832 → 60.144 | 1.1445× |
| 5070 Ti | Qwen4 35B-A3B UD-IQ1_S | Q4_K | 30 | 305.235 → 237.490 | 1.2853× |
| 5070 Ti | Qwen4 35B-A3B UD-IQ1_S | Q5_K | 10 | 109.690 → 91.776 | 1.1952× |
| 3090 | Qwen4 35B-A3B UD-IQ1_S | Q4_K | 30 | 334.412 → 284.227 | 1.1766× |
| 3090 | Qwen4 35B-A3B UD-IQ1_S | Q5_K | 10 | 112.394 → 94.161 | 1.1936× |

The two live prompt hashes and token counts match. Four-stream
all-in live medians on the 5090 and 5070 Ti differed by less than
0.3 percent. Treat this as a local improvement. Keep the evidence
archive with the draft to rerun the paired controls and graph checks.

## FP8 row-F32 Add with four K warps and four token tiles

### Prediction

Qwen3.8 27B uses FP8 row-F32 AddResidual at 5120 x 6144. At 24 and 32
tokens on Ampere the fastest existing tile was often m1.n4.w1x4 (slot 15).
One warp reduces and stores all 16 values per lane. Four warps could each
finish four values from the same output row, with one scale per lane.
The initial prediction was a 3 to 10 percent gain for packet ownership,
with 1 to 6 percent more from complete packets and earlier scale loads.
Reinstating both masks in the hot loop reduced the full-tile prototype's
gain. The prediction before peeling the K tail was 5 to 12 percent over
slot 15, within 3 percent of the full-tile prototype. Require identical
BF16 bytes, no spills, one counted K loop, and at least five percent
against the full menu on at least two boards.

### Implementation

The early row-scale load and cooperative finish use the latency variant
of slot 15. The scale load follows the dependency wait. Complete 64-value
K steps run in the main loop. The warp owning a partial final step executes
it last with the original masks on both operands. Read the first valid
weight row for a missing row, then discard its output after the barrier.

Each warp keeps its own packet in registers. Warp zero occupies the shared
slot the owner would have used. Read partials in the original order
0, 1, 2, 3. Shared storage remains 6144 bytes, with one CTA barrier.

### Scope from negative controls

The all-architectures prototype changed the production selector's
split over K on an RTX 4090 Store. A generation output hash changed in
both repetitions of that build. Keep all Store kernels and hardware
E4M3 conversion paths untouched. Add is qualified on native BF16 tensor
cores with software E4M3 conversion, sm_80 and sm_86 in release builds.

Replacing the plain slot's facts moved two short calls to four tiles
instead of two under the evidence policy. On a 3090 at 17408 x 5120
and T = 9 cold, the original two-tile kernel wins, 122.880 versus
131.072 microseconds. A two-tile packet variant also regressed. And on
a 3060 at 13312 x 5120 and T = 40, a CTA grid two columns wide lost to
the single-column eight-tile kernel. Use the latency variant for a single
CTA column that needs its second pair of token tiles, 16 < T <= 32.
The original instance and its facts remain available at all other widths.
The launcher, host description and analyzer use the same width rule.

### Measurements

Compare against all eligible register-MMA schedules, synthetic operands
on the measured model shape, seed 16101. Each pair of turns shuffles then
reverses the launch order. Times in microseconds are medians of 24 CUDA
events after evicting at least twice L2 or priming with the same operation.
The fastest existing schedule in the cells below was slot 15. The table
gives the separately compiled Add variant at 5120 x 6144, CUDA 13.4.92.

| RTX | T | Cold before | Cold after | Warm before | Warm after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3060 | 24 | 130.112 | 119.264 | 123.232 | 111.104 |
| 3060 | 32 | 138.736 | 124.928 | 131.072 | 120.368 |
| 3090 | 24 | 55.776 | 49.152 | 49.312 | 41.984 |
| 3090 | 32 | 58.368 | 51.200 | 53.248 | 48.128 |

At 17, 20, 24, 28 and 32 tokens (both cache states), median and minimum
speedups against the fastest prior kernel were 1.107x and 1.089x on
the 3060 and 1.137x and 1.091x on the 3090. The best 3090 result at
24 tokens warm exceeded the prediction. All 20 medians cleared 1.05x.
Across five additional Add shapes, 38 of 40 medians on the 3060 and
21 of 40 on the 3090 cleared that bar. At 6144 x 5120, 32 tokens cold,
on the 3090, slot 5 still wins: 0.858x for the proposed slot against
the fastest baseline. Against the slot it replaces, the minimum across
all six shapes was 1.034x on the 3060 and 1.022x on the 3090.
These kernel measurements do not measure end-to-end generation.

The direct checks compare every BF16 output byte against the plain
slot, guard regions, and sampled rows at every token with an independent
FP64 oracle. The new instance has 102 registers, zero stack and local
bytes. Linux CUDA 13.4.92 device links and independent Windows CUDA
13.4.59 / MSVC 14.50 device links reproduced every prior row of this
decoder and the same additional row per target. The release Windows
compiler 13.4.92 was unavailable on the measurement host.

### Preserve the fitted schedule's numerical choice

Feeding the changed execution price into an existing fit can change the
K split. On a simulated RTX 3080 at 17 tokens it moved from eight to
four K warps, even though each finish agrees with its own parent. Keep
the original schedule cost and residency as the relative features the
trees learned. Price the selected implementation from its own facts
for execution. The choice of an equivalent implementation follows the
schedule choice. The fit remains aged until the next complete race and
refit. To train on variant-specific features, update the feature export
and training together and repeat the numerical comparison.

A host replay over 36 SM86 PCI IDs, 5040 calls and 88128 route scores
found 31 route changes with the execution price fed into the old fit.
Using the fitted schedule reference preserved all 5040 choices and the
scores. The execution price changed for 2218 calls using the new packet
kernel. The replay included Add, Store and SwiGLU. It checks simulated
route selection independently from the two physical timing boards.

## A three-tile epilogue bound once per output row

The four-K-warp split Store for the 14336 x 5120 FP8 projection
has a 24-token gap. Measured on 3060, assigning three tile owners
inside a four-warp CTA improved a cold 17-token call by 9.4 percent
but a warm 24-token call lost 4.1 percent. A token tile owner handles
two rows, two scales and repeated output segment lookups. Instead
assign a (row half, token parity) pair to each of four warp owners.
Each owner receives three values, one from each 8-token tile, with
one scale and one bound segment. This preserves the lane, MMA and
K order of the four-warp baseline. The same row binding on an
eight-warp projection can exploit the existing two-value owners.
Compare scalar planes and paired plus scalar transfers, each with
one barrier and no additional shared bytes, and quantify segment
lookup separately using an otherwise identical owner organization.
At T17..24 predict 5..10 percent over the best current stock RMMA
for split Store on at least two GPUs and no wrong output bits even
for uneven segment lengths, nonzero row offsets and K tails. Reject
architecture coverage where any median loses against stock on this
workload. Also compare the earlier plain/three-owner instantiations,
unsegmented Store, Add, neighboring widths and cold and warm caches.

The offline sm86/89 three-owner implementation uses 80 registers, while
the four-owner instance uses 83 before a cap. This crosses a register
allocation boundary and can cost one of six resident 128-thread CTAs.
Before on-device timing, compile a six-CTA version alongside it on
these builds, keeping it only if the compiler produces no spills.

## FP8 row-F32 Store in three token tiles

A Qwen 27B Store on 16,384 by 5,120 weights runs n4 x WK4 on the
two Ampere boards. For T=17..24 it requests one column using four
token tiles while at most three contribute. Each unused token tile
takes one fourth of the tile's unrolled MMAs and accumulator storage.
Keep all four K warps, compute three live tiles, and assign each warp
one row half and one token parity for the three output packets. Only
the tile count changes, with exactly one CTA column at these widths.
The two-way and eight-way K splits remain in their original kernels.
The old four-tile slot continues to define the fitted schedule choice.

Before measuring the complete build expect 5..14 percent over the
fastest register-MMA control on the full Store at all measured in-band
widths. Require byte equivalence to both WK4 controls, matching
execution and fit descriptions, no change to unrelated launches and
a secondary sweep on additional matrix sizes. Reject broad activation
if a tested in-band workload loses materially under the selected
schedule. The earlier three-owner experiment lost on full tiles.
The split output lagged on one board in the first four-owner run.

The first secondary sweep found six losses to the existing WK4 kernel
in 72 cells on RTX 3090. The compiled instances have 101 and 83
registers per thread, respectively. Their allocation rounds to 104
and 88 in the SM's 65,536-register file, four and five resident CTAs.
Where the higher occupancy leaves an extra, thinner final wave, the
lower instruction count may not compensate. Use three tiles only
when the entire projection fits in one original wave or the number
of waves falls. Derive waves as ceil(ceil(rows / 16) / (SMs * CTAs)).
Test this rule independently with seed 20801, T=17,21,24, both
cache states and different shapes from 3,072 to 24,576 rows. Before
that test, predict at least five percent median over the best stock
control on both cards for activated cells. Keep equal multi-wave
cases on the old kernel even where that discards some gains.

**Measurements.** The pre-integration harness compared the median
of 24 interleaved turns with the fastest stock register-MMA at each
width, T=17 through 24, seed 18601. It checked the BF16 bits against
the controls with four K warps, guarded the allocations and sampled
a double-precision reference. The 16,384 by 5,120 Store figures below
are medians over the eight widths in microseconds.

| GPU | Cache | Fastest stock | Three tiles | Widths at least 1.05x |
| --- | --- | ---: | ---: | ---: |
| RTX 3060 | cold | 313.832 | 277.760 | 8/8 |
| RTX 3060 | warm | 308.736 | 274.536 | 8/8 |
| RTX 3090 | cold | 128.512 | 113.664 | 8/8 |
| RTX 3090 | warm | 123.920 | 105.896 | 8/8 |

The minimum ratio across both cache states was 1.093 on 3060 and
1.126 on 3090. The best cold control on 3090 used eight K warps.
It is a timing comparison only. Replacing the eight-warp execution
would reorder sums. Only a selected four-warp tile can use this path.
On the 14,336 by 5,120 segmented projection the unrestricted variant
won 16 of 16 cells on 3060 but only two on 3090. The wave test keeps
the original implementation on 3090. The full Store median ratio
on 4070 Ti, 4070 Ti SUPER, 4090, 5070 Ti and 5090 was 1.022, 1.000,
1.018, 1.039 and 1.000. Those builds do not compile the extra kernel.

Seed 19681 covered twelve full or segmented cases on each Ampere
board at T=17,20,24 with 12 turns in both cache states. Unrestricted,
70 of 72 on 3060 and 54 of 72 on 3090 cleared five percent against
the fastest control. The rule above retained 66 and 42 cells, all
above five percent, with minimum ratios 1.063 and 1.068. This was
the development set for the rule. It discarded some wins, including
10,240 by 5,120 on 3090.

For sm80 and sm86 the unrolled loop now issues 24 instead of
32 BF16 MMA instructions and shared storage drops from 6144 to
4608 bytes. The device-linked Linux facts used CUDA 13.4.92.
Independent Windows device links with 13.4.59 matched all 61 prior
FP8 rows on both architectures and produced the identical new row.
The Windows snapshot retains the 13.4.92 full-build provenance.
Verify against a full link using the release compiler before release.

Replay the public path on each build with
`ninferno_linear_bench --qtype fp8r32 --policy a16 --n 16384 --k 5120
--sweep 16:25:1 --execution graph --graph-calls 1 --warmup 8
--repeat 40 --flush-mib 256`. Record the projection route separately
with `NINFERNO_PROJECTION_RECORD`. The fitted slot still reads
`rmma.m1.n4.w1x4`. Its three-tile execution appears as a distinct
latency variant in kernel facts. The fit keeps its original inputs
until a new race. The numbers above concern one projection only.


### Rotate aligned K8V4 append in register packets on filled grids

- **Regime.** D256 standalone unmasked K8V4 append at least 32 warps per SM, aligned K, V and K codes. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/kv_cache/append/k8v4_kernel.cuh at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** Short grids lost to the deeper dependency chain. Misalignment made
  the packet reads scalar on adjacent feature stripes. With a full
  warp budget, use aligned 16-byte source packets, keep the same
  order of all H256 axes and remove the shared V transpose. Each
  lane contributes one aligned eight-byte K store. Keep masked
  batches on the old path because their live length is unknown.
- **Prediction.** 0.73 to 0.94 of current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 439 target cases, median stage time moved from
  13.4980 to 11.7060 us. The geometric mean paired speedup was 1.186x.
  The confirmation ranged from 1.093x to 1.258x per GPU.
  418 cases cleared 1.05x, 1 lost and the weakest reached 0.997x.
  Both arms passed the independent reference and byte checks.

### D256 G64 signed append on short and batched rows (29.12)

- **Gap.** One warp per head, 1..32 columns. Each warp issues sixteen BF16 reads and
  sixteen byte stores in addition to the 40 XOR shuffles of the exact K transform. Eight
  warps share one CTA, so 2..8 useful warps may serialize on just one SM.
- **Law.** Own adjacent pairs instead. The stride-one butterfly becomes local, strides
  2..32 run on the lane bits and 64/128 stay local. Keep every FP32 rounding boundary.
  Sixteen memory instructions disappear. Also measure 1/2/4/8 warps per CTA independently
  with both layouts to separate issue savings from better short-grid distribution.
- **Prediction.** 5..12% less isolated append time for the combined variant at 4..8
  columns. On a single row launch latency can dominate. Page tiles, prefix writers,
  the codec and the long-grid policy remain untouched.
- **Acceptance.** Byte equality of codes, represented scales, guards and masked rows.
  Compare to the fastest applicable shipped path. Require at least 1.05x at the kernel on
  multiple GPUs, check real captures and disclose neutral and negative subgroups.
- **First measurement.** The 2-warp scalar arm retained nearly all pair speed at
  4/8 tokens. Discard vector casts and their extra alignment contract. The first dynamic
  build up to four CTAs per SM lost on the 4060 Ti at four requests. In the first six GPU
  screens the scalar kernel took a speedup around 1.09..1.11x on batches up to one CTA per SM,
  versus 1.01..1.04x beyond two. Freeze a conservative one-wave ceiling (one 2-warp CTA
  per SM and at least eight rows per batch member) before the next model replay. Keep the
  full original matrix and report both policies, including every bypass.
- **Validation.** Repeat with 16 rotating buffers, a fresh seed, offset 11/57
  and batches of one, three and seven. Two or four heads, T=1..511, 154 cases on
  each of ten GPUs. Compare median graph time with the faster original flat or
  applicable page schedule. The changed 746 cases averaged 2.479 to 2.250 us
  geometrically (1.102x), 738 cleared 1.05x, minimum 1.042x. The other 794 cases
  kept eight warps (1.001x vs flat, minimum 0.958x). All bytes matched. This uses
  scalar accesses, no pair or input alignment requirement.
- **Model.** Qwen3.8 27B and Qwen4 35B, ABBA profiles on four GPUs. Of eleven
  matched groups using 64 threads, five exceeded 1.05x in both pairs, all on the
  4070 Ti and 4090. Smallest gain 1.012x on 5090. Six groups retained 256 threads.
  Independent BAAB generation steps ranged from 0.997 to 1.001x.

## Emit a verified q8_1 plane while writing a Gemma 4 FFN input

The 5090 Gemma 4 E4B-it Q4_K_M T4 replay spends 4.7 percent of
its span on 46 GGML activation conversions. It includes 42 gated
Q4_K vector MMA products. The isolated q8_1 conversion experiment
passed all byte checks yet missed five percent in all 48 cross-board
cells against the fastest block size. Its cost is dominated by
launching a small grid.

Emit the q8_1 plane from the rounded BF16 FFN input held in the
residual update's registers. Each group of four adjacent lanes
owns exactly 32 values. Keep both residual and normalized BF16
destinations and all output weights. Use identical binary32 divisions,
round away from zero and store the existing half2 scale and sum.
The GEMM consumer already recognizes a prepared GGML q8_1 provided
the source, K, stride and width all match. Admit only matching
feed-forward Vec routes and leave other representations untouched.

Compare against both the unmodified residual update and the earlier
short-row residual change, each followed by the stock converter.
Measure programmatic and ordinary stream ordering and preserve the
residual's incoming wait. Verify both BF16 planes and all quantized
bytes. Reject gains due to absent output or an omitted input wait.
Predict at least five percent against the best separate pair at
1536 and 2560 hidden widths for T1..8. When the register pressure
rises, reject any region slower than the separate pair. This is
one fusion, independent of the schedule-only residual work.

## Integrate the Gemma 4 FFN q8_1 producer at the existing Vec route

The two-kernel screen measured a 1.357x median and 1.200x minimum
over 24 cells on five boards for the plain shuffle reduction with
the original division and rounding operations. Choose that exact
form before the expanded shape sweep. Do not copy the faster
reciprocal prototype into the engine. At D=1536 and D=2560 the two
CTA sizes and the two norm sums are those of the existing short-row
path. Validate width and layout boundaries and both PDL settings,
including zeros and exceptional gains.

Only a dense, non-dump, single-output FFN whose normal GeGLU route
is GGML Vec may precompute q8_1. It must leave the residual and
the normalized input live, store the exact half2 plane at the
consumer's offset and provide a separate scratch slice valid through
the product. The standard call still resolves the route and checks
the prepared source. Any failure to meet the guard falls back to the
separate calls. Predict the same five percent pair benefit, without
claiming a fixed improvement in total token time.

## Release the dependent Vec product after both residual reductions

The first production replay of the fused q8_1 preparation on RTX
5090 removed 42 conversion launches. Coalescing overlapping producer
intervals shows 145.472 to 127.120 microseconds. The following
product, however, now starts just 0.434 microseconds after the
residual launch. The producer through the product takes 1023.7
microseconds instead of 1017.9.

Move the fused producer's outgoing trigger after the second sum.
The dependent MMA waits before using any activation, so its early
residency can cost a wave without fetching the weights early.
No other variant changes its trigger. Expect the same covered
producer gain and a shorter producer-through-product interval.
Recheck the PDL audit, all code and BF16 planes and real graph
timings. Treat this as a refinement of the same fusion.

Results for the combined producer. The separate control uses the
faster of the original residual or the short block version, each
followed by GGML Vec preparation. All 1,920 isolated medians on eight
boards exceeded the five percent target. The two Blackwell boards
repeated all 768 cases with the delayed trigger and passed again
(minimum 1.1281x, median 1.3185x). One warm paired 10th percentile
fell below target in each sweep. The first release placement was
slower through the consumer on a real model despite saving launches.

With the delayed trigger on RTX 5090, Gemma 4 E4B-it Q4_K_M at T4
used 42 combined producers. Relative to the short block version,
the sum of producer intervals fell from 145.472 to 127.106 us,
including any converter tail after the residual. Through the products
it fell from 1017.521 to 997.584 us. At T1 and T8 the selector chose
other consumers. The graph signatures at those widths were unchanged.
This retains the selector's existing price for GGML preparation.

## Schedule the ordered partial merge of the INT8-G64 QSA row launch

- **Regime.** Qwen4 35B trace, 16 query heads, one to 24 active rows.
  A split leaves a 256-float vector, maximum and sum per head. The graph
  uses qsa_live_row_merge_kernel eleven times at width four. A representative
  repeated graph on RTX 3090 spends about 52 us in those calls in total.
  At four rows, only sixteen four-warp CTAs touch roughly 1 MiB of vectors.
  The most common live map has sixteen or seventeen occupied splits.
- **Law.** The current fold repeats the same scalar rescale in all 32 lanes,
  with two exponentials per split after the first. The only cross-split
  dependency for the weights is the exclusive prefix maximum. Five warp
  shuffles obtain the inclusive prefix over 32 lanes. One more obtains
  the prior maximum. Compute both weights once per split and broadcast
  them in order. Preserve the existing two-product FP32 update for every
  accumulator, including the denominator. This replaces up to 33 per-lane
  exponentials by two and adds one shuffle per occupied split plus six.
- **Alternatives.** S uses that scan. T hoists the sixteen-prefix live guard
  above the unrolled body. U combines the two. V keeps S and doubles the
  vector lookahead from four to eight. W uses two warps per head and halves
  the serial dimension work. X reduces the CTA to one warp to scatter the
  same work over more SMs. Neither changes the scratch format or bytes.
- **Prediction before timing, 2026-12-28.** S 5–14%, T 0–8%, U or V 4–18%,
  W and X 5–25% on small grids, at risk of losing above one CTA per SM.
  The direct scalar dependencies go away but shuffles and memory may
  dominate. Reject variants losing systematically above 1% in their
  intended regime or failing 5% against the fastest prior kernel in the
  matching regime on several GPUs.
- **Correctness.** Exact BF16 bytes, including output sentinels. Check both
  head counts, holes, poisoned inactive planes, zero splits, ragged 16/17
  splits, trimmed calls, offset rows, unaligned gates and gate omission.
  Confirm the winner on unmodified producer outputs from actual model calls.

- **Follow-up before the second pass.** At H16 T4 B1 W forms 32 CTAs
  and saves 6–23% on all five boards seen so far. The previously independent
  full-prefix guard T saves 3–22%. The combined scan U is strongest on
  Blackwell at 25–27% there, near parity on 3060. Compare A, T, U and W to
  Y (T+W), Z (U+W), N (S+W), B (Z with eight lookahead groups), D (Z
  with one two-warp CTA per head). Expect Y and Z to beat W by 5–16%
  on 16+ occupied splits. D could help the one-row launch and hurt long
  batches. N may help the shorter prefixes. Do not select by GPU name or
  assume density from context length. Always test the actual live map.

- **Third pass, before timing.** D achieved 1.319x / 1.401x / 1.675x
  on the 3090 / 4060 Ti / 5090 Qwen4 inputs. Very short prefixes can lose
  10%. Retain the published launch when there is no gate or a full prefix
  is impossible (fewer than sixteen bitmap words). Give each remaining
  head one two-warp CTA. Compare the compact gated specialization F to D.
  G takes the scan only for full rows and uses the serial fold on sparse
  rows. H tests each four-split chunk once before specializing homogeneous
  chunks. I uses the same chunk guard only for the first 16 items and a
  direct in-order fold for sparse rows. Expect F and G to remain within
  3% of D on saturated rows. Expect G or I to avoid the losses observed for
  fewer than 16 live splits on Ampere. Keep holes and tails exact.

- **A/B, 2026-12-28.** I against `2206ee76a`. Two copies of the production
  `row_attention.cu` in separate shared libraries. Capture the full call,
  keep its merge nodes in stream order, with a separate prefilled scratch
  and output per layer. Verify all bytes before and after replay. Re-run
  synthetic cases with the producer and merge together as a control.
  Use CUDA events and alternating ABBA/BAAB rounds. Summarize each case
  by the median of paired ratios of the two leg means.
- **Synthetic coverage.** Sixteen rounds. Random INT8 K and V in paged
  storage, FP16 group scales, gates, selected pools, tails, masked rows,
  16 and 24 heads, and up to eleven layers. Test RTX
  3060, 3090, 4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti, 5090.
  All bytes matched. Cases below count split launches only. The dedicated
  merge applies to gated calls with at least sixteen bitmap words.
  The original path still handles all shorter envelopes and no-gate cases.
  Of 364 applicable cases at batches one through eight, 318 cleared
  1.05x with median 1.367x. The smallest ratio was 1.005x.

| Synthetic cases | Shapes × boards | At least 1.05x | Median | Minimum | >1% slower |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 heads, B ≤ 8 | 182 | 165 | 1.395x | 1.009x | 0 |
| 16 heads with producer | 62 | 41 | 1.089x | 1.003x | 0 |
| 24 heads, B ≤ 8 | 182 | 153 | 1.296x | 1.005x | 0 |
| 24 heads with producer | 62 | 37 | 1.057x | 0.999x | 0 |
| Stress, batches 32 and 48 | 18 | 9 | 1.045x | 1.000x | 0 |
| Unchanged launch controls | 28 | 0 | 1.000x | 0.995x | 0 |

- **Captured inputs.** Record complete layer inputs and outputs in a
  diagnostic build. Run the unmodified producer on the same board with
  the original queries, gates, masks, K/V bytes, scales and page numbers.
  Check the two BF16 outputs against each other and against the engine
  before timing. Timings are microseconds per merge in 24 alternating
  rounds. The main measurement uses five separately allocated sets of
  layers, twice per graph. The warm check reuses one set eight times.
  The Qwen4-35B-A3B case uses ten target layers at width four, batch
  one, first rank 3019 and 32 bitmap words.
  Qwen3.8-Flash-Next Q2_0 uses twelve layers at width one and batch
  one, first rank 3007 and 33 words.

| GPU | Heads | Before | After | A/B | Lowest round | ≥1.05x | Warm A/B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3090 | 16 | 4.956 | 3.564 | 1.390x | 1.379x | 24/24 | 1.390x |
| 4060 Ti | 16 | 6.185 | 5.944 | 1.041x | 1.038x | 0/24 | 1.423x |
| 5090 | 16 | 3.306 | 1.850 | 1.788x | 1.761x | 24/24 | 1.790x |
| 4070 Ti Super | 24 | 2.709 | 1.702 | 1.591x | 1.585x | 24/24 | 1.595x |

- **Independent checks.** Compare all 131072 live masks separately for
  both head counts, poisoning inactive planes with NaNs. Repeat with
  signed zeros, subnormals, extreme maxima, output sentinels, nonzero row
  offsets and gates shifted by zero through three BF16 elements. CUDA
  default math and `--use_fast_math` matched exactly on RTX
  3060, 3090, 4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti, 5090.
  Local CUDA 13.2 builds reported no spills for the new kernel on sm86,
  sm89 and sm120a.
- **What missed.** The scan alone saved about 3% on Qwen4 inputs on
  3090, 4060 Ti and 5090. The eight-packet lookahead lost up to 14%
  on a short synthetic case on 3090. Two warps per head and the dense
  prefix guard were more important. The five-set ring on the 4060 Ti
  touched about 53 MiB of FP32 vectors and missed 1.05x in all 24 rounds.
  The single-set replay on the same board reached 1.423x. Working-set
  size matters. Wider batches also showed markedly smaller gains.
- **Checks outside the kernel.** The Qwen4 QSA suite printed success for
  all four new context/head cases on 4060 Ti, 5070 Ti and 5090. The Qwen
  prefill token invariance checks passed there too. A separate ABBA
  whole-engine control on 4060 Ti and 5090 ranged from 0.9996x to 1.0066x
  with one, four and eight streams. It does not show a reliable whole-engine
  speedup.
- **Decision.** Use I as one merge algorithm. Full rows use a parallel
  prefix for coefficients only. The denominator and each numerator still
  consume one rounded product and one FMA per live split, in original
  order. Sparse rows retain the scalar fold. The four-split fast path
  requires every bit of its own mask. No shape predicts live bits.
  Run `ninferno_qwen4_qsa_test row_merge` to check the 15/16-word
  and 16/17-split transitions against a whole-row reference.

## Share QK results between output-dimension warps in QSA INT8 rows

- **Regime.** Qwen4 35B trace, INT8-G64 row kernel. In the most common captured
  graph on the RTX 4060 Ti, the eleven main calls span 166/514/1139 us at batch
  1/4/8 respectively. At batch eight this is a whole-row grid of 2x1x24 CTAs
  with two warps each. The RTX 5090 uses four warps and split grids of 2x17x24
  at that batch, about 214 us. Durations overlap. Also test 24 query heads.
- **Law.** A warp owns only 256/Warps output dimensions but computes all 32 keys'
  logits for every query head. Each 16-key half needs four groups of two INT8 MMA
  instructions for each eight heads. For 16 query heads, a split CTA now issues 64
  INT8 MMAs a tile and a whole-row CTA issues 32. Each logit is repeated four or
  two times. The final FP32 four-lane result of one 16-key half occupies 512 bytes
  per eight heads. The original shared query buffer fits four of these sets once
  its MMA fragments and scales are in registers.
- **Variants.** B exchanges the two halves within each warp pair. C uses exactly
  two producers, one per half, regardless of the CTA size. D distributes heads
  and key halves over available warps to limit idle lanes at 24 query heads.
  Keep each integer and floating operation in order, and reuse existing barriers.
  No layout, grid, shared size, tensor, workspace, routing or FP precision change.
- **Prediction before timing, 2026-12-28.** B saves 3–10% for four warps, C 4–14%
  when more CTAs can hide the idle warps, both 1–8% for whole rows. D can save
  5–12% on 24 heads. Extra shared traffic or spilling can reverse the result.
- **Prototype.** Compare all against master using identical masks and random INT8
  pages, irregular pending blocks, inactive rows and both head counts. Check all
  live split partials including sums and maxima, and whole-row output bytes.
- **Acceptance / refutation.** Require identical bytes, no added spills in the
  winning regime and at least 5% over the best equivalent launch on real inputs.
  Reject >1% consistent regressions in served groups. Confirm on multiple boards.
- **Follow-up before E.** At 24 heads a whole CTA still spills more than
  master under B on sm89. E allocates one eight-head register set per warp
  in both geometries and consumes both 16-key halves there only when two
  warps must cover both groups. It should remove these spills and improve
  whole rows by 6–13% over A. At 16 heads only two warps need to load the
  query fragments. Expect no reliable gain over C there, with the same
  acceptance gate over A. Check each arm against A independently.

- **Follow-up before L.** In the split launch for 2–32 bitmap words, each
  warp can issue its own BF16 query loads as soon as the bitmap confirms
  the split is live. There are 16 or 24 independent BF16 loads per lane for
  two or three heads. Overlap them with five shuffle steps of rank lookup,
  the page-table reads and a block barrier. Hold the results to the same
  Hadamard transform, with the original operation order. Expect 1–6% over E
  at 16 heads, subject to register pressure. No issue order changes on
  whole rows or when using the wide selection path.

- **A/B, 2026-12-28.** E+L against `2206ee76a` with the original INT8-G64
  dispatcher and scratch size. Two private shared libraries each contain
  the full `row_attention.cu`. Check the entire scratch buffer and final
  BF16 bytes for every layer, and outputs after synthetic replay. Capture
  host calls and take just their row nodes in stream order to time the
  producer. Also time the original graphs including any merge. These are
  CUDA event times per call. Each round alternates ABBA and BAAB order.
  Report the median of paired ratios of the two leg means.
- **Synthetic coverage.** Random paged INT8 K and V with independent FP16
  group scales, partial pools, masked tails and both query head counts. Up
  to eleven independent layers, sixteen rounds. Test RTX 3060, 3090,
  4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti and 5090.
  All bytes matched. Time seven shapes including the merge for eight rounds.
  The producer cleared 1.05x in 194/288 cases at batches one through eight.
  The median was 1.109x.
  The proposed four-warp whole launch in #2048 takes at most two words and
  16 heads. None of the timings reported here uses that regime.

| Synthetic cases | Shapes × boards | At least 1.05x | Median | Minimum | >1% slower |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 heads, split | 108 | 52 | 1.045x | 0.998x | 0 |
| 16 heads, whole | 36 | 8 | 1.016x | 1.001x | 0 |
| 24 heads, split | 108 | 103 | 1.281x | 1.017x | 0 |
| 24 heads, whole | 36 | 31 | 1.155x | 1.006x | 0 |
| 16 heads, merge included | 56 | 24 | 1.041x | 1.000x | 0 |
| 24 heads, merge included | 56 | 56 | 1.239x | 1.062x | 0 |
| Producer stress, batch 16/32/48 | 48 | 11 | 1.009x | 0.996x | 0 |

- **Captured model inputs.** Record each complete live call at the row
  boundary in a diagnostic build. Replay on the same board with recorded
  masks, queries, gates, K/V codes and scales, and page numbers. Both
  versions matched the engine's BF16 output exactly. The ring uses five
  separately allocated copies of the input set, repeated twice in each
  graph. These are microseconds per producer in 24 alternating rounds.
  The instrumented model supplied input data only. At batch one the
  Qwen4-35B-A3B case uses the ten target layers at width four, first
  rank 3019 and 32 bitmap words. The MTP layer is outside this comparison.
  Qwen3.8-Flash-Next Q2_0 uses twelve layers at width one, rank 3007
  and 33 words. The wide path does not issue the early query loads.

| GPU | Heads | Before | After | A/B | Lowest round | ≥1.05x | With merge A/B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3090 | 16 | 11.261 | 9.321 | 1.208x | 1.204x | 24/24 | 1.143x |
| 4060 Ti | 16 | 15.554 | 13.911 | 1.118x | 1.115x | 24/24 | 1.098x |
| 5090 | 16 | 6.962 | 6.191 | 1.124x | 1.119x | 24/24 | 1.086x |
| 4070 Ti Super | 24 | 13.318 | 10.046 | 1.327x | 1.323x | 24/24 | 1.254x |

- **Where the prediction missed.** Sharing also halves the query fragments
  per warp with 24 heads. CUDA 13.2 reports 76/88 spill store/load bytes
  in the original sm89 split kernel with a warp map and 4/4 after the
  change. Without that map it drops from 80/96 to zero. On sm120a these
  are 136/132 and 168/148 before, both 16/16 after. Both whole versions
  go to zero from 16/24 and 36/24. The 16-head cases had no such spills.
  Nsight Compute for E alone on 5090 at width four and batch one showed
  tensor instructions falling from 49728 to 24864 while the long-scoreboard
  stall fraction rose from 18.37% to 24.22%. E alone measured 0.994x on
  those captured inputs. The later L experiment against E, with the same
  target layers, gave 1.112x on 3090, 1.057x on 4060 Ti, 1.127x on 5090.
  Larger batches often show much smaller gains. At the one-row batch-48
  stress point the RTX 3090 DRAM reads held near 104.44 MB and tensor
  instructions halved, with little time saved by E.
- **Checks outside the kernel.** The Qwen4 QSA and Qwen prefill token
  invariance tests passed on 3090, 4060 Ti, 5070 Ti and 5090. In a separate
  one-ABBA whole-engine control on 3090, 4060 Ti and 5090 at one, four
  and eight streams, ratios lay between 1.001x and 1.007x. That small
  difference is insufficient to claim an end-to-end speedup.
- **Decision.** Keep E+L as one producer algorithm with the existing split
  and whole launch geometries. Reuse two existing barriers and the dead
  shared query storage. The merge, workspace and cache format stay unchanged.
  Run `ninferno_qwen4_qsa_test row_qk` for the split/whole parity check
  crossing the bitmap's 32-word boundary at both head counts.

## QSA top-512 selection with word ranks and an exhausted-bin cutoff

- **Regime.** Qwen4 selection after the four rectified head scores. One CTA per row,
  1024 threads. Keep the 1/2/16-key register tiles, streaming path, shared allocation
  and dispatch. No device or model labels enter the choice.
- **Law.** With fewer than 512 positive scores, take all positives and fill in pool
  order from zero. At exactly 512, every positive wins, even a subnormal. Otherwise
  the first digit ignores only exact zeros. Subsequent digits can include zeros
  again because at least 512 keys are strictly larger. If the remaining rank fills
  its bin, that bin's lower bound already separates winners from losers.
- **Law.** A split tie previously read scores twice at stride ceil(n/1024). Store
  the strict-winner and equality ballots in output scratch and the finished radix
  histogram. Scan up to 1024 equality popcounts, clipping at most one word. Carry
  the remaining rank to the next 32768 keys. Keys held in registers need no reload.
  A streamed tie needs one coalesced read. Each visible word has one writer, so the
  final copy can add the pending pool and zero padding without first clearing bits.
- **Variant.** Scan adjacent bins with vector loads. Each warp scans the same 32
  warp totals after a single barrier. One warp handles the 256-bin final digit.
  Load four streaming stripes before casting their dependent votes.
- **Prediction before timing, 2026-12-28.** Stopping at a complete bin (B) should
  cut distinct selection time by 10–26%. Omitting zero votes (C) should cut 18–45%
  when zeros fill the last places. Against the fastest A/B/C, the combined scan and
  bitmap prototype (D) should take 0.45–0.85 of time on ties from 8192 pools.
  Removing redundant barriers (G) should cut 5–12% on short rows relative to D.
  Reading four stripes (H) should save 12–30% on streaming rows. The last-digit
  specialization (I) had no separate numerical estimate.
- **Misses.** B and C both lost over 1% in some cells, notably on Turing. Matching
  duplicate votes per warp (F) cost too much on smooth rows. G saved about 3%
  on short rows, below the predicted 5–12%. With H the streaming gains were substantial.
  At 16384 pools, 1 row, scores in a single narrow bin, I reached only 1.041x on
  RTX 2080 Ti and 1.047x on Quadro GV100 relative to A.
- **Prototype.** Compare against master and every shortcut alone. Check all words
  against a stable CPU ordering and run the index Op on masked tiles. The synthetic
  screen requires 1.05x in the target regime and no production loss above 1%.
  Establish the real-model incidence and live impact separately.
- **A/B.** The ranks2 synthetic selector screen used the same A as 2206ee76a. One
  tile, batch 1, 13 pool counts between 513 and 65536, T = 1/4/8/16/32, ten score
  fixtures, 14 balanced timing rounds of 64 CUDA Graph calls. Ten boards from Quadro GV100
  and 2080 Ti through 3060/3090, 4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti
  and 5090. Exclude the 512-pool bypass. Of 6500 cells, 6498 reached 1.05x over
  A by ratio of medians. The median of those ratios was 1.718x. Against the fastest
  of A/B/C per cell, 4975 reached 1.05x and 145 lost over 1%, all on 2049–16384
  pools. Worst case, RTX 3090, 16384 pools, T=1, boundary fixture, A/B/I took
  8.303/5.200/5.360 us. Median over all cells against the fastest A/B/C was 1.148x.
  These synthetic cells are equally weighted, independent of model frequencies.
- **Object check.** Two real index.cu translation units from 2206ee76a before and
  after the change, wrapped only for direct launch. On the same ten boards, 12 pool
  counts from 513 to 65536, 1/8/32 rows, five synthetic score generators. Each timing
  round replays 64 selector calls on the same inputs. Over 16 alternating rounds the
  median of 1800 ratios was 1.664x. 1799 reached 1.05x by ratio of medians and 1797
  did so in all eight reversed-order pairs. The exception was an RTX 4090, 16384
  pools and 8 rows of random high-cardinality scores, 6.496 to 6.207 us (1.047x).
  For the sum of four rectified Gaussian scores the median was 1.331x, with all
  360 cells above 1.05x in every pair. On that input, 8192 pools and 8 rows, time
  fell from 8.293 to 6.657 us on RTX 2080 Ti and 4.899 to 4.099 us on RTX 5090.
  Each selector matched a stable CPU sort before and after graph capture.
- **Decision.** Candidate I for review. The screen does not measure a whole round.

## Short routed NVFP4 tiles with one descriptor per active expert

- **Regime.** SparseMoe prefill with a 256-expert top-eight NVFP4 bank. Each token picks
  each expert at most once. At 9 to 32 tokens, the indexed scan therefore has at most
  256 assignments and one job per nonempty expert, starting at column zero. A 64-column
  gate/up tile does at least twice as much tensor work as needed.
- **Law.** Use 16 or 32 columns for gate/up. Pack the expert id, starting index and
  assignment count in one word in place of tile bases that the indexed scan no longer
  needs. A block reads it and the source of each activation segment once for the 16
  gate/up K steps. Each gate/up block needs two divisors, each down block one. Keep
  the FP32 reciprocal rounding and multiplication order, and keep the original down tile.
- **Predictions recorded before each experiment.** Short tiles alone should speed up
  gate/up by 5 to 30 percent and down by 2 to 15. Compact descriptors should give
  1 to 8 and 3 to 12 percent respectively, binding the descriptor and source indices
  another 3 to 10 and 0 to 5, and hoisting divisors 3 to 15 and 5 to 20. Require
  identical outputs, no spills, no repeatable regression over one percent, and a
  speedup of at least five percent against the best equivalent route on both native GPUs.
- **Tradeoff.** Shortening both tiles regressed down for concentrated routing on the
  RTX 5070 Ti. The divisor specialization alone gave under one percent on gate/up on
  both boards. Evaluate the combined change with the original 64-column down tile.
### BU. Reduce a gated expert pair across its actual slots

- **Regime.** The 32-lane R8 gate/up kernel has one warp per row.
  Its current epilogue reduces each slot and each of the two rows
  separately. A uniform four-slot job executes 40 shuffles and
  eight five-level FP32 trees. An eight-slot job executes 80.
  Constant lane count alone helped primarily on repeated experts.
  The generic vector transpose in #1062 explicitly excludes gated
  row pairs. The HC reduce-scatter does not join their halves.
- **Counted law.** Pair gate and up during the distance-16 step.
  The low lanes keep gate and high lanes keep up. Each supplies its
  discarded operand to its partner. Halve the remaining slot array
  at distances 8, 4 and 2 as needed. At distance 1 keep the original
  FP32 tree. A final XOR-16 brings each slot's up sum to its gate
  owner. Four slots need 4+2+1+2+1=10 shuffles, eight need
  8+4+2+1+1+1=17. A singleton uses six. Selects add work and the
  old code skips missing slots, so compare a fixed batch with a
  singleton bypass, and two near/far batches with one complete
  fold. Keep the existing activation, bias, PDL and address math.
- **Prediction before timing.** Expect 1.05–1.2× on concentrated
  routing, 0.96–1.1× on scattered jobs because many have only one
  slot and the weight rate is near the memory limit. Compare a
  reduction-only constant trip count to the whole-row constant
  geometry and a staged grid. Require exact bytes for partial
  jobs, physical ends and non-multiple row counts, then verify
  the captured production call against the fastest prior plan.
- **Chosen schedule.** Each warp owns one gate/up pair. Reduce up to
  four near slots together and up to four far slots together. A job
  with one occupied slot skips the other accumulators. An NT=8 job
  with eight occupied slots takes 20 shuffles in two folds, compared
  with 80 initially. Four row warps share the existing magnitude grid,
  1 KiB for IQ3_XXS or 2 KiB for IQ3_S. Keep the existing route for
  one-slot calls, shorter lane groups, any other stage or codec, and
  calls where the grid and the near slots would exceed the ordinary
  shared-memory allowance. The test compares complete results with
  the FP64 reference and with one-column jobs.
- **Screen.** Across 384 cases on eight GPUs, interleaving two
  graph timings per arm in alternating ABBA and BAAB order, the median
  ratios gave 1.198× overall. Scattered jobs gave
  1.074× and jobs concentrated on the same eight experts gave
  1.337×. The concentrated gain exceeded the prediction.
  A constant final trip count alone gave 1.077× and staging
  with a constant row width gave 1.112×. An asynchronous copy
  with the paired reduction gave 1.207×. Kept the ordinary
  grid copy since the gain from the asynchronous path was small and
  its worst case was lower. Against fresh weights and H=1792, 2048,
  3072 and 4096 at T=1, 4, 8, 16 and 32 the initial screen reached
  1.081×, minimum 0.960× at T=1. The final guard
  leaves those singleton launches unchanged. The other 768 cases
  gave 1.090×, 24 below parity, minimum 0.994×.
- **Production.** Base 2206ee76a against the paired build, B A A B,
  E256 top-k 8 H2048 F512, IQ3_XXS in both layouts and IQ3_S, with
  IQ3_S Down. Time the GateUp node on each captured operation's own
  activations and jobs in ninferno_moe_bench. Compare one fixed R8
  run to the fastest of 16 old measurements across gate-up, widths,
  tiles and auto. Average each arm's two medians before comparing.
  T=2, 4, 8, 12, 16, 24 and 32 on 8 GPUs. The geometric mean
  across 168 cases went from 97.61 to 90.70 µs,
  1.076×, with 79 at least 1.05× and 1 below
  parity. The minimum was 0.993×. The automatic stage
  gave 1.079× and the complete fixed plan 1.041×.
  At the measured T values all 3,072 plan output digests matched four ways.
  The final host guard retains the same SASS on the paired path.
- **Service.** Qwen4 35B UD-IQ3_XXS on RTX 3090, 192 generated tokens,
  start timing disabled. The first run's six matched graph groups
  reached 1.226× for 24 fragment IQ3_XXS plus eight IQ3_S GateUp
  launches. Live steps at one, four and eight streams reached
  1.023×, 1.060× and 1.057×. A separate guarded run
  repeated the 3090 gain at 1.222× across six groups. On RTX 4090
  the seven strictly matched groups averaged 1.040×. Other formats can
  have no affected launches. Check the actual kernel names before interpreting timings.

### BZ. Transfer the gate pair fold to a packed IQ2 grid

- **Regime.** The 24 IQ2_XXS calls of a mixed Qwen4 35B trace use a
  256-word level grid. Reuse the same 32-lane IQ3 gate pair reduction,
  retaining the packed levels and signs, its static K shared-memory
  guard and the fallback for a one-column launch. Keep IQ2_XS and the
  fragment IQ2_S separate. Neither is affected.
- **Counted law.** Four slots still need ten shuffles in place of
  forty. The 1 KiB table replaces a lane-dependent global lookup and
  uses the same activation barrier. A single occupied slot in an
  otherwise wide call skips inactive sums.
- **Prediction before production timing.** The standalone gate pair
  screen found large gains under concentrated routing but small ones
  on some scattered workloads. Expect 1.04 to 1.15x across the 16
  existing operation measurements. Compare the fixed new R8 entry
  with the fastest original measurement in each case. Include the
  synthetic forced-occupancy checks, independent activation digests
  and real graph traces. Discard the extra sign table and arithmetic
  expansions unless independently favorable against the fold.
- **Screen.** Across 128 cases on eight GPUs, alternating ABBA and
  BAAB graph replay samples, the paired entry averaged 1.253×.
  Scattered routing averaged 1.118× and repeated hot experts
  1.404×. A constant final trip count averaged 1.110× and the
  fixed-width staged grid averaged 1.150×. Storing signs with the
  levels reached 1.268×. The extra decode machinery added only
  1.013× above the pair, so keep the existing sign decoder.
- **Production.** IQ2_XXS GateUp with IQ2_XS Down, E256 top-k 8,
  H2048 F512. Compare the fixed new R8 node against the fastest of
  16 old measurements in gate-up, widths, tiles and auto. Across
  7 GPUs at T=2,4,8,12,16,24,32 the geometric mean moved from
  72.77 to 66.19 µs, 1.099×. 28 of 49 reached 1.05×.
  The minimum was 1.000×. The matching auto stage reached
  1.100× and the full operation 1.050×. All 896 per-plan
  digests matched across four processes, including T=1.
- **Service.** Qwen4 35B UD-IQ2_XXS, timing at startup disabled,
  192 generated tokens. Across the RTX 3090 and RTX 4060 Ti, the
  24 affected launches averaged 1.176× in 13 matched groups.
  The eight IQ2_S fragment and eight IQ2_XS gates remain unchanged.

### Retain a row of NVFP4 residual quantization across the peak

- **Regime.** On sm_120a the grouped two-term FP4 preparation reads a BF16 row twice.
  Of the 256 threads per row only 32 have work at K=512, 72 at 1,152, 128 at 2,048.
  Each of the two first scales requires a separate residual and two second terms.
- **Prediction.** One row of at most 4,096 fits in as many warps as have groups, with one
  load per group and one warp peak instruction rather than five shuffle pairs. Retaining
  the values across the row peak should cut at least 15% for K of 512 and 1,152 and 5%
  beyond. Compare with trying the two first scales in parallel instead. Keep every FMA of
  the error fold and the earlier winner on ties.
- **Acceptance.** A geometric mean of at least 1.05x against the faster of two stock repeats
  on two or more sm_120a GPUs. Include all tested widths and lengths in reporting. Require
  byte identity of both residuals, scales and factors, guard regions and a sampled finite
  host oracle independent of the GPU encoders. Claim only the measured preparation.
- **Measured.** Held-out operator comparisons across 3 boards, 1.504x, 134/144 at 1.05x or better, 2 below 1.0x, minimum 0.999x.
  Worst cell on RTX 5080 A4 K=2048, rows=43. This includes all losses against the faster control.

### BX. Reuse expert divisors and load the scale plane by row groups

- **Regime.** The Gemma 4 26B NVFP4 4090 trace with eight streams
  shows 30 grouped R8 GateUp launches taking 5.90 ms per graph.
  Each of four warps owns one gated row pair. K 2816 gives 88
  32-value blocks, hence two or three iterations per lane. The
  current load reads a divisor at row / divisor_rows and the ready
  step forms its precise reciprocal in each round. The scale plane
  packs four 16-group rows 32 rows apart into a 16-byte stripe.
  A warp issues 16 two-halfword pairs 512 bytes apart for 64 bytes.
- **Counted law.** Hoist both reciprocals out of the round loop.
  If a divisor covers an expert or a concatenated half, index by
  the expert or expert and set. Other divisors retain the general
  row division. Compare a separate row mapping that co-locates
  rows 0,1,32,33 of each 64-row span, so one CTA can load four
  32-bit words from one sector for each scale tile. Measure the
  row grouping on its own and with a cooperative copy. Compare a
  direct scale prefetch to synchronous and asynchronous copies.
  Prior #2095 and #2102 change dense A16, #2085 changes the A4
  quantizer. These experiments target routed W4A8 row pairs.
- **Prediction before timing.** Expect 1.03–1.14x from the row
  divisor reuse and 0.94–1.12x from the cooperative scale copy.
  Include independent full-warp and paired-fold controls. Require
  matching bytes for global, per-expert, split-half and smaller
  divisor groups, both layouts and jobs holding one to eight
  slots. Test real Gemma dimensions and a second width. Reject
  losses on common shapes and verify the winning mechanism against
  the strongest production menu with its exact output digest.
- **Decision.** Leave the divisor and scale plane unchanged. Use
  the paired reduction from BU on the non-native grouped NVFP4
  GateUp path. Its codec has no codebook. Share the existing gate
  helper, retaining the stage, full-warp and slot guards. Direct
  trials on seven devices eligible for this codec averaged
  1.044× scattered and 1.290× on the same hot experts.
  The two native NVFP4 boards from the screen are excluded here.
- **Production.** Two width pairs H2816 F704 E128 and H2048 F512
  E256, top-k 8, T=2,4,8,12,16,24,32. Compare the paired R8 gate
  node with the fastest of 17 old timings per shape. Across
  56 affected cases on four GPUs the mean was 1.027×.
  RTX 3060 and RTX 3090 each passed 1.05× on average. RTX 4070 Ti
  and RTX 4090 were near parity. Five cases were slower than the
  old best RMMA, minimum 0.974×. Equivalent R8 plans reached
  1.030×, minimum 0.994×. All 1,088 per-plan digests matched
  four ways, including one-slot controls.
- **Service.** The most frequent Gemma 4 26B eight-stream graph
  summed 30 GateUp calls on RTX 3090 at 3708.70 to 3318.51 µs,
  1.118×. RTX 4090 gave 5908.55 to 5617.59 µs, 1.052×. Independent
  live steps measured 1.035× and 1.024×. Smaller groups can gain
  little or lose slightly. There is no change to the native path.

### Non-gated IQ3_XXS Up with a partial split-K iteration

- **Regime.** Grouped A16 register MMA, one eight-slot job per CTA,
  16 rows, eight K warps. The Pirola Nemotron 3.5 Lightning 30B
  IQ3_XXS file at revision 8708deb1c175 has 23 routed Up banks with
  K = 2816 (2688 plus 128 zero activation columns), 2048 rows per
  expert, 128 experts, top six. Relu2 takes Up alone. A file with
  a similar name can have IQ4_NL banks and never enter this path.
- **Counted work.** At K = 2816 a CTA takes 22 warp steps of
  128 values. Six warps take three steps, two take two. All steps
  are complete. One job and full row tiles remove the runtime job
  division, row predicates and partial step handling. Each live
  output still adds eight FP32 partials in order. With only one
  live slot the epilogue reduces 16 cells instead of all 128.
- **Prediction before timing.** One run at a time should gain
  10–20% at 1–8 tokens and over 5% on larger dispersed calls.
  Two or three runs in flight could hide latency at low occupancy
  at the cost of more registers. Reject any byte mismatch. Compare
  rotating banks before warm banks and report kernel time only.
- **Pilot.** On RTX 4080 Super one run beat two and three on all
  20 tested layout and width pairs. The geometric mean of paired
  median speedups over schedule 0 was 1.375× for fragment order and
  1.400× for published order at 1–32 tokens, exceeding the prediction.
  Real block 1 weights, synthetic BF16 inputs and expert routing.
  The registration stays restricted to complete rows, one subtile
  and native BF16. Wider schedules keep their original code.
- **Confirmation.** On the same public expert bank with a different
  seed, the two layouts and 13 widths from 1 to 48 gave 26 spread
  cells per device. Geometric means of the paired median speedups
  were 1.582× on RTX 3090, 1.362× on RTX 4080 Super and 1.432× on
  RTX 5070 Ti. Schedule 7 never beat schedule 0 on the same jobs.
  The smallest ratio was 1.325× in the spread cells and 1.183×
  including repeats, relocation and synthetic shapes. Byte checks
  and sampled FP64 comparisons passed. No serving claim.

### One K step at a time in grouped IQ3_S GateUp

- **Regime.** A16 grouped register MMA, GateUp only, 16 rows per
  CTA, eight K warps, one eight-slot job, K a multiple of 2048.
  The Qwen4-35B-A3B UD-IQ3_XXS GGUF e1bd2361e113 has IQ3_S in
  both routed projections of layers 8 through 39. In exact mode
  the invariant profile selects schedule 0 through T272 for
  E256 top-8 H2048 F512. R8 rounds use another kernel.
- **Counted work.** A complete slab gives each warp two K steps.
  Each lane decodes two projections of two rows with eight groups
  per step, 64 sign applications in all. There are 512 grid words
  per CTA or two per lane. Compare staging pairs of exact BF16 or
  FP16 words once to converting every lookup. This saves two
  permutations and two packed subtractions per lookup but doubles
  the table traffic. Also test a compact biased grid like the
  existing IQ3_S Down. Expand a sign nibble to four byte masks
  with one multiply and a sign-extending permutation. Combining
  the grid with bits 1 through 6 of those masks changes a biased
  magnitude 64+m to 64-m when m is odd in [1,15] and its sign is negative.
- **Before timing.** Test each against today's full GateUp on
  e06a7eb41. Also test the shared IQ3 GateUp slab without a new
  decoder, and the compact Down decoder alone. Predict 1.08–1.25×
  for complete slabs with a spread epilogue, preserving warp 0,
  +1 through +7 in that order. The compact masks may add 0–6%.
  The larger table may lose up to 10% to bank conflicts.
- **Acceptance.** Compare all bytes including relocated experts,
  check guards and sample scalar FP64 products. Require at least
  1.05× geometric mean against the current dispatch on each of
  two boards over the primary T1,2,4,8,12,16,24,32 at the spread
  of the model. Include repeated, scattered and wider controls,
  real IQ3_S projections and a fresh independent replay
  before changing production. Report losses. A decoder alone
  needs a repeatable advantage relative to the same slab with
  the existing decoder to justify extra code. No serving claim.
- **Before independent replay.** Seed 69157 chose the compact
  sign implementation already used on Down, shared with GateUp
  by scaling the loader to the CTA width. At the primary spreads,
  the full slab with these signs measured 1.528× on RTX 3090 and
  1.248× on RTX 4090, versus 1.376× and 1.238× with the original
  decoder. Test unchanged eligibility on seed 47561. Include
  real K2048 F512 and generated K4096 F384, widths through 272,
  resident and relocated pointers, scatter, repeated and synthetic
  model-like spreads. On each board require 1.05× geometric mean
  of the eight primary widths over the existing dispatch. Compare
  the new slab with the existing decoder as an ablation.
- **Refutation.** With a full pair live the sm_120a compiler
  reported 136 spill bytes per thread in each direction. With
  repeated experts RTX 5090 reached only 0.896×, 0.808× worst
  case. Ampere and Ada did not have these spills.
- **Second prediction.** Reducing the launch bound, moving a
  load past a product, a warp fence and a single-step loop were
  compared on seed 41783. One step at a time kept the register
  target of two CTAs without spills. The eight resident widths
  reached 1.387× on RTX 5090 and 1.273× on RTX 4090. Expect
  1.10–1.40× on a new set of inputs. Use only one K step on
  every native BF16 build. Keep the two-step IQ3_XXS entry.
  Retain the full slab requirement and the same gates and test
  matrix for seed 31027. Report all losses, including controls.
- **Result.** Seed 31027. Boards tested were RTX 3080, RTX 3090, RTX 4080 SUPER, RTX 4090, RTX 5090.
  On the primary widths with the real weight pair and generated
  expert assignments the single-step variant achieved 1.3854×, 80/80 at least 1.05×, 0 slower.
  Across all three patterns and widths up to 272, 1.3267×, 420/420 at least 1.05×, 0 slower
  with those weights. Including generated K4096 F384, 1.2739×, 837/840 at least 1.05×, 0 slower.
  The minimum, 1.0410×, was K4096 F384 on RTX 5090 with the
  same experts for all 272 tokens and resident pointers.
  Compared all output bytes on 792 launches per device and checked
  selected outputs against scalar FP64 products. Routed
  both resident banks and relocated pointers in device memory.
  The measurement covers GateUp alone.

### Overlap the sixteen DSA split reads before their ordered fold

- **Regime.** NemoChonk DSA, 16 splits, D256, multi-head decode and verification. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  dsa/dsa.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** Each of eight warps reads the same 16 maxima twice and each denominator once,
  behind two counted loops. A lane owns two adjacent outputs. Feed the
  16 statistics to one warp load, prefetch the 16 float pairs and preserve
  the order of both FP32 sums. Four warps cover the row.
- **Prediction.** 0.40 to 0.80 of the current combine time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 125 target cases, median stage time moved from
  3.0640 to 1.7280 us. The geometric mean paired speedup was 1.763x.
  The second sweep ranged from 1.716x to 1.956x per GPU.
  125 cases cleared 1.05x, 0 lost and the weakest reached 1.371x.
  Both arms passed the independent reference and byte checks.

### Process complete paired slabs on the split-K IQ3_XXS A16 gate

- **Regime.** Qwen4 35B A3B UD-IQ3_XXS, exact mode, grouped A16
  GateUp, 16 rows and eight warps along K, one subtile. H=2048
  gives 16 K steps of 128, two per warp. The current grouped GEMM
  tests partial rows, partial K steps, alternating loads and the
  run-time subtile divisor. The short Down path works on one K
  warp and is not applicable.
- **Law.** A complete slab covers 8 × 2 × 128 weights per row.
  Issue both steps before either is consumed, keep the same MMA
  accumulation and remove the partial-case guards. Each of the 8
  warps produces 2 × 4 × 32 FP32 values. The last 7 currently store
  these in shared memory and only the first warp adds and projects
  all columns. Test redistributing the final reads and activation to
  one warp per pair of live columns. A stride of 33 places the four
  values of each 8-lane row group on distinct shared banks. Retain
  the order warp 0, then +warp 1 through +warp 7. Reuse BB's direct
  masks as a separate control, with one table word per thread.
- **Prediction before timing.** Expect 1.08–1.25× from guaranteed
  complete slabs and direct masks, with an additional 0.96–1.12×
  from spreading the final reduction. Test both separately and
  together. A paired full-K slab can increase register demand. Gate
  on no byte mismatches with the exact production kernel, selected
  scalar reference outputs and a geometric mean of 1.05× on two
  devices over all primary scatter T=2,4,8,12,16,24,32. Check
  concentrated routing and other eligible shapes before merging.
  Do not change any route or the ordered reduction.
- **Measured.** The combined kernel exceeded the prediction on some
  cards. At K=2048, F=512, 256 experts, top 8, use Qwen4 35B A3B
  UD-IQ3_XXS block 0 gate and up weights, fragment order. Activations
  and assignments are synthetic. Stock is the selected 1×8 split-K
  A16 `moe_gemm_kernel` at e06a7eb41. For each primary T above, take
  the median of 11 paired ABBA/BAAB CUDA Graph event samples, then
  the geometric mean across T. Ratios use the paired samples.
  The minimum is over all 360 confirmation groups per GPU.

  | GPU | Stock µs | Combined µs | Speedup | Minimum |
  |---|---:|---:|---:|---:|
  | RTX 3090 | 142.19 | 82.94 | 1.716× | 1.381× |
  | RTX 4080S | 115.63 | 81.54 | 1.418× | 1.261× |
  | RTX 4090 | 76.67 | 61.15 | 1.254× | 1.115× |
  | RTX 5090 | 55.23 | 42.36 | 1.304× | 1.098× |

  A new seed covered both weight orders and direct and relocated
  banks, scattered, repeated and 48-expert routing, T=1–64 and a
  second synthetic shape K=4096, F=384. Checks through T=257 include
  sparse expert IDs. Across 4 GPUs, 11,568 byte comparisons of
  baseline and alternatives passed, with sampled FP64 reference
  checks. The reduction stores 8,448 instead of 7,168 shared bytes.
  On sm_120a the new kernels spilled 8–16 bytes each way. Only
  complete one-subtile jobs on this A16 schedule are eligible.
  These measurements cover the kernel only.
- **Served (DECISIONS 371, 372).** Qwen4 35B UD-IQ3_XXS, `--activations exact`, both formats together: four chats +4.6% on RTX 5090, +5.7% on RTX 4090, +8.6% on RTX 3090; one chat +3.8, +3.5 and +4.6%.

### One loop over whole K steps for the grouped A16 gate, up and down

- **Regime.** As the two sections above: exact mode, grouped A16, one
  subtile, whole tiles of 16 rows. Now for any decoder, any K of whole
  steps, eight warps along K for GateUp and Up, eight or four for Down. In a trace of four exact chats on an
  RTX 3090 the general kernel in IQ2_S takes 34% of Qwen3.6 35B
  UD-IQ3_XXS, whose gate and up are mostly IQ2_S.
- **Law.** With one step in flight a warp needs no even share of the
  steps: one that has none left leaves the loop. K, the order of the
  products and of the partial sums stay those of `moe_gemm_kernel`. IQ2
  decodes a pair of operands with two byte permutes from a table that a
  CTA expands once, as the Down tile does.
- **Prediction before timing.** 1.3-1.6x for IQ2_S on RTX 3090, 1.2x on
  RTX 4090, 1.1-1.2x for IQ4_XS and Q4_K; a further 10 and 5% from the
  IQ2 table. Down with four or eight warps: 1.3x for IQ4_NL and 1.25x
  for IQ3_S on RTX 3090, 1.1x on RTX 4090 and RTX 5090.
- **Measured GateUp (`ninferno_moe_bench --stages 1`, T=16).** IQ2_S 1.48x on
  RTX 3090, 1.31x on RTX 4090, 1.56x on RTX 5090. IQ2_XS 1.60, 1.45 and
  1.48x, Q4_K 1.46, 1.11 and 1.20x, IQ4_XS 1.31, 1.04 and 1.09x, NVFP4
  1.06, 1.02 and 0.98x. Q8 (0.96x) and BF16 (0.87x) lose on RTX 3090
  and keep the general kernel, as does FP8 (1.01x).
- **Measured Up and Down (`--exact 1 --stages 1`, T=16).** Down in
  IQ4_NL at K 1856 1.29x on RTX 3090, 1.03x on RTX 4090 and 1.15x on
  RTX 5090, in IQ3_S at K 512 1.66, 1.27 and 1.25x. Q6_K Down loses 2
  to 4% on RTX 4090 at K 2048 and keeps the general kernel, as does
  IQ4_XS Up on RTX 50. The table is in DECISIONS 377.
- **Served.** DECISIONS 377.

### BB. Factor the grouped IQ3_XXS operand table into magnitudes and signs

- **Regime.** Qwen4 35B UD-IQ2_XXS on RTX 4060 Ti, T=24. Eight
  register-MMA IQ3_XXS fragment Down calls took 4.49% of the recorded
  CUDA Graph span. Running at H=2048, F=512, with four warps and eight
  columns, each CTA decodes 32768 weights, with four per grid lookup.
  Today it expands four unsigned magnitudes into a pair of BF16x2
  registers and applies four signs including parity at each lookup.
- **Law.** At 8192 decodes, two byte permutes, two subtracts, parity,
  the sign-bit spread, two more permutes and two XORs are repeated. The
  codebook has only 256 rows. Once per CTA expand 256 rows and 128
  signs for each of two lane parities into 4096 bytes of shared memory.
  Decode with two 64-bit lookups and two XORs. This trades an extra
  shared read for most of the integer work, with 32x reuse of the
  expansions. Keep the existing accumulator and scale order. No new
  weight layout or rounding.
- **Controls and prediction before implementation (28.12).** Test the
  factored table (B), staging just the magnitudes (C), staging just the
  sign pairs (D), the old decoder and an unrolled copy (E), and a
  reduced 16-row sign table with register parity (F). Expect 1.06–1.2x
  for B, 0.96–1.11x for C and D, and 0.98–1.07x for E. Bank conflicts
  can dominate at concentrated routing. Require exact operands over
  256 grids x 128 signs x 2 lane parities, full byte equality against
  the two input layouts, and a sampled independent dot-product check.
  Do not fold a schedule change into this test.
- **IQ3 second screen.** B loses as much as 19% on concentrated experts.
  The positive table alone is faster by 3–11% in the early spread runs,
  with a 2.2% loss at one concentrated shape. Two integer multiplies by
  (2^30 + 2^15) and (2^28 + 2^13) put the low two and high two signs
  directly at bit 15 and 31 of each word. Mask and XOR in one LOP3 each.
  This saves both sign permutes in the inner loop. Compare with a compact
  256-word sign byte table and the original arithmetic, with and without
  folding the single subtile into the CTA index. Predict 1.04–1.14x
  with direct signs and 0.96–1.08x with the compact table.
- **IQ3 candidate.** The fully expanded grid lost up to 3.8% with
  concentrated routing even with direct sign masks. Keep the 256-word
  grid and unroll the two input loads, then multiply the sign field
  directly into the two operand pairs. Preserve the dynamic subtile
  indexing for this comparison so it checks the decoder alone. Predict
  1.03–1.14x with no extra shared storage, followed by the full-call
  check against every eligible streaming schedule.
- **Selected decoder.** Keep the original 256 unsigned grid words.
  The two products, masked with 0x80008000 and XORed into each pair,
  give the same sign bits for every possible byte and either FP16 or
  BF16. The decoder only applies to the 4x1 one-subtile Down stage,
  with the original published or fragment bank and no relocation.
- **Direct verification against 2206ee76a.** GV100, 2080 Ti, 3060, 3090,
  4060 Ti, 4070 Ti, 4070 Ti SUPER, 4090, 5070 Ti and 5090. H=2048,
  F=512, 256 experts, top 8, T=1,2,4,8,12,16,24,32. Rotating random
  banks, both layouts, spread and concentrated routing. Nine ABBA
  samples per cell, geometric mean of the per-cell median ratios.
  This decoder alone gave 34.07 to 31.63 us across cell medians,
  1.0772x and 250/320 at least 1.05x, minimum 1.0155x. The control
  also folding a single subtile into the CTA index was faster at 1.0911x.
  Keep that indexing change separate from this decoder. The old kernel
  matched byte-for-byte, with guarded output and sampled CPU dot checks.
  Every one of 256 x 128 x 2 grid, sign and lane combinations was
  checked against the scalar definition for each of four values.
- **Operator check.** The Down sweep of ninferno_moe_bench on
  all ten GPUs. IQ2_S GateUp, IQ3_XXS Down, both layouts, same shape,
  T=1,4,8,12,24,32, order ABBABAAB. Over four runs per build, the
  captured Down node after R8 GateUp went from 67.31 to 62.30 us
  (1.0804x on the same tile, 78/120 at least 1.05x). The only loss
  was 0.9994x at T=24 in fragment order on 4070 Ti. Relative to the
  fastest old A16 plan this was 1.0713x, 74/120 at least 1.05x,
  minimum 0.8995x. Including R8 Down, which quantizes activations,
  gave 0.9279x and 65/120 with minimum 0.2499x. GV100 runs the tested
  tile only when forced here. Its preferred R8 Down is much faster.
  Excluding GV100 gives 1.0797x against A16 and 1.0665x against all
  old plans. The router and policy are unchanged. The whole operation
  on the same synthetic plan was 1.0311x over ten GPUs, minimum 0.9951x.
  All paired plan digests and layer and fragment tests passed.
- **Model replay.** Qwen4 35B A3B UD-IQ2_XXS, ABBA, 1, 4 and 8 streams.
  Match repeated complete graphs by launch names, grid, block and
  multiplicity with the two versions of the kernel treated as one name.
  The most frequent match contained eight fragment-order IQ3_XXS Down
  launches. Their sum improved by 1.0498x, 1.0339x and 1.0390x on
  4060 Ti, and 1.0867x, 1.0953x and 1.0652x on 5070 Ti. Geometric mean
  1.0614x, 3/6 at least 1.05x. At one stream the sums changed from
  333.60 to 317.77 us and from 133.94 to 123.25 us respectively. The
  matching graph span moved by just 1.0024x and 1.0009x on average.
  Unprofiled ABBA ratios at 192 tokens ranged from 0.9954x to 1.0029x.
  Control prompt hashes matched in all four runs on each device.

### BQ. A full IQ3 block in a grouped Down CTA

- **Regime.** The grouped 4×1 IQ3_S schedule
  consumes two 128-value steps for every 256-value superblock. The
  same holds for IQ3_XXS, including ggml_frag_v1. A separate sign
  simplification for those banks already exists in #2145. Use it as
  the primary reference on plain banks. It bypasses relocated banks,
  so also measure its operand decoder there as an extra competitor.
- **Law.** In an aligned one-job CTA, issue both halves of a complete
  256-value block before computing its first step. The two halves
  share base addresses and scale. Remove the division by job
  sub-tiles, row predicates and partial-step loads. An IQ3_S control
  reduced static sm_89 instructions in the plain IQ3_S kernel by
  31 percent together with its sign change. Isolate that loop effect
  with the original IQ3_S decoder and the unmodified #2145 decoder.
  The IQ3_XXS grid includes even magnitudes and cannot use XOR 126.
  Instead, (64+m) XOR 127 followed by +1 gives 64-m for every grid
  magnitude m in [1,63]. Since no byte result overflows, four signs
  need one XOR and one ordinary add, with all eight operand positions
  tested against the original. Compare parity in registers and a
  256-entry parity-and-lane table. Keep each variant's original
  FP16 or BF16 operands, unscaled values, accumulation and K order.
- **Prediction before timing.** Expect 1.05–1.17× against #2145
  or the unchanged relocated schedule if instruction issue limits
  the hot loop. The raw layout may lose to vector-friendly fragment
  order. Require the strongest existing kernel per layout, exact
  operands and outputs and positive aggregate results across devices.
  Plain IQ3_S tests also vary K=256,512,768 to falsify shape fitting.

### BR. Budget for five IQ3 CTAs per SM

- **Regime.** The paired loop improves all first four full-menu
  comparisons. A second screen found a counterexample in concentrated
  routing with 24 jobs and 2048 output rows. At four row warps per CTA
  there are 32 blocks per job, 768 in total. With 170 SMs, five
  resident CTAs can cover them in one wave, four cannot. The original
  plain sm_120a IQ3_S kernel uses 96 registers per thread, allowing
  five 128-thread CTAs in 65536 registers. The paired loop uses 121,
  allowing only four. Its IQ3_XXS counterpart uses 110 and faces
  the same limit. The fragment order version uses 96 or 100.
- **Prediction before timing.** Compare compile-time launch bounds
  requiring four, five and six CTAs with the unmodified register budget
  and previous best decoder. Five CTAs imply 96 registers after
  allocation granularity and six imply 80. Predict 1.06–1.2× over the
  previous kernel at a wave boundary if scheduling can use 96 without
  spilling. Elsewhere allow losses from the tighter issue window. Use
  a single rule only if it transfers to sparse and repeated experts
  and additional cards. Do not select by name, width or exact SM count.
- **Measured.** Eight devices, direct and pointer-table banks, random
  and repeated experts. At 24 concentrated jobs on 5090 the initial
  natural-order tile lost all 25 samples at 0.981×. Requiring five
  CTAs per SM restored 1.173×. Against the faster of #2145 and its
  signed operands also on relocated banks, natural order averaged
  1.235× and fragment order 1.183×.
  Across 256 direct fragment cases the original two-CTA bound lost
  seven, four lost one, five lost none and six lost 90.
- **Production.** Base #2145 e0b7e27d4, unchanged ninferno_moe_bench,
  IQ2_S gate/up and IQ3_XXS Down. E256 top-k 8 H2048 F512, both
  layouts, T=1,2,4,8,12,16,24,32. B A A B with two passes of
  12 repeats. Compare the mean process medians of the new fixed 4×1
  A16 plan against the fastest old time across all 15 Down rows
  from down, tiles and widths. Include R8 and the W4A8 plans where
  available. All 1,920 four-way digests agreed. On
  3060, 3090, 4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti, 5090
  the geometric mean was 46.77→40.15 μs,
  1.165×. 118/128 cases cleared 1.05×,
  minimum 1.000×. Ratio of sums 1.184×.
  The complete operation on the same plan gave 1.057×.
  On 4060 Ti, Qwen4 35B A3B UD-IQ2_XXS replayed eight fragment
  Down launches per graph. At 1, 4 and 8 streams the most frequent
  matched groups measured
  1.038×, 1.007×, 1.071×
  across those launches. These are stage times.
- **Guarded repeat.** Repeat the full comparison using the short-K
  guard on the same 8 cards, 46.71→40.05 μs,
  1.166×. 118/128 at least 1.05×, minimum 1.000×.
  Across all 1,920 plans, digests matched all eight processes.
  The same-plan full operation gave 1.058×. The automatic
  Qwen4 35B service on 3090 measured
  1.250×, 1.334×, 1.299×
### BO. Pair IQ3_S operands and signs on grouped down

- **Regime.** The Qwen4 35B IQ3-mix 3090 trace contains 24 IQ3_S
  A16 grouped down calls occupying 10.7% of the recorded T=8
  graph span. F=512, H=2048, the 4×1 tile of 64 rows. This format
  has 512 four-value magnitude words and four independent signs
  per group. IQ3_XXS uses a different 256-word codebook with sign
  parity. The two formats do not share a decoder.
- **Counted law.** Every 128-thread CTA stages a 2 KiB codebook.
  At F=512, four K steps × two rows × eight groups × 128 threads
  convert 8192 grid words to exact BF16 or FP16 operands and apply
  32768 signs. Each word costs a shared read, two permutations,
  two packed subtractions, expansion of the sign nibble, two
  permutations of its bytes and two XOR. Pre-converting all 512
  entries once is 1/16 of those conversions and costs another
  2 KiB of shared memory. Sixteen pre-expanded sign patterns
  need 128 bytes more. A thread can fetch the magnitude and sign
  as two independent 64-bit reads, combining with two XOR.
- **Prediction before timing.** Expect 1.08–1.23× on issue-bound
  workloads. Allow for a loss where a 64-bit shared read, bank
  conflicts or the extra stage limits throughput. Compare paired
  magnitudes and signs together and apart, split banks, pre-aligned
  sign nibbles, exact odd-scale reconstruction, a register budget
  and a control that changes only the number of grid words in
  flight per thread. Preserve the underlying scale placement and
  K order. Require byte-exact results, independent reference checks
  and a gain against the complete original menu on several devices.
- **Measured.** The paired table with a four-CTA register budget
  averaged 0.930× in the natural and relocated screens on 3090,
  4070 Ti Super and 5070 Ti. The original grid with the four loads
  in flight reached 1.027×. On GV100 the paired table gave 1.69×
  but the old R8 Down already beat the A16 tile by 3.66–4.18×.
  Rejected.

### BP. Sign an IQ3_S magnitude before expanding its operand

- **Regime.** 64-row grouped IQ3_S A16 down tiles. Staging a 4 KiB
  table of ready operands saved work on the software MMA path but
  often lost on tensor MMA. A control that changed only how the
  2 KiB grid was loaded improved the latter by only 2 to 3 percent.
- **Counted law.** Every magnitude in the 512-word IQ3_S grid is
  odd in [1,15]. For odd m, (64+m) XOR 126 equals 64-m. Thus the
  staged grid can add bit 6 to each byte. XOR one sign mask per
  four codes before converting them with a 64-unit bias. Both the
  original and biased codes give exact unscaled FP16 or BF16.
  A 16-entry table costs 64 B. It replaces the existing multiply,
  shift, mask, two permutations and two XORs by one independent
  32-bit shared read and one XOR. At K=512 there are 8,192
  sign decisions of this kind per block. The nibble expansion
  can alternatively stay in registers and multiply by 126.
- **Prediction before timing.** Expect 1.05–1.16× if independent
  shared reads cover the latency and the smaller grid avoids
  the paired table's cost. Expect less where memory dominates.
  Test the register-only mask, the 16-word table, early activation
  loads, integral odd scale reconstruction, constant one-tile
  jobs and a full-chunk loop on rows and 256-value blocks.
  Compare full rotating inputs and repeated assignments, including
  pointer-table layouts. Verify all 512 words and all signs and
  preserve K order. Do not select variants per device name.
- **Measured.** Grouped IQ3_S Down, four row warps and one job
  sub-tile, complete 64-row tiles and K divisible by 256. Load
  both 128-value halves before computing either, then reuse the
  existing MMA step and scales. The full-block loop under the
  original decoder ran at 1.149× in a direct comparison on 3060,
  4060 Ti, 4070 Ti and 4090. The sign change alone averaged
  1.030× and both together gave 1.164×, 126/128 cases at least
  1.05× with a minimum 1.041×. The signs cost speed relative to
  the new loop alone in 38/128 cases. Against stock, H×F=1280×256
  and 3072×768 gave 1.342× and 1.188×. These controls alternated
  ABBA and BAAB on rotating GPU banks with scattered and repeated
  assignments and plain and relocated addresses.
- **Register bound.** The two-CTA version reached 1.172× over the
  full original operator menu on eight hosts. A direct screen
  found a loss on 5090 at 24 concentrated jobs. With 32 CTAs per
  job and 170 SMs, five per SM can cover the 768 CTAs in one
  wave. At 121 registers per thread the 128-thread CTA fits four.
  Forecast 1.06–1.2× at the wave boundary with a five-CTA launch
  bound. Expect a loss elsewhere if the instruction window narrows.
  The original proposal lost all 25 paired repeats there at 0.974×
  plain and 0.968× relocated. The five-CTA version ran at 1.145×
  and 1.138×. Directly over the eight-host grid, both address
  modes and both assignment patterns, the two, four, five and six
  CTA bounds measured 1.178×, 1.203×, 1.201× and 1.127×. Five was
  the only one with no losses. Its minimum was 1.044×.
- **Production.** Base 2206ee76a, ninferno_moe_bench before and
  after, IQ3_XXS gate/up and IQ3_S Down. E256 top-k 8 H2048 F512,
  both gate layouts, T=1,2,4,8,12,16,24,32. The captured Down
  stage ran in B A A B order with two passes of 12 samples per
  process. Compare the mean process medians of the new fixed 4×1
  A16 plan against the fastest old time across all 15 Down rows,
  including R8, W4A8 and repeats from the tiles and widths lists.
  On 3060, 3090, 4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti, 5090
  the geometric mean was 53.03→45.60 μs,
  1.163×. 124/128 cases cleared 1.05×,
  minimum 1.000×. The ratio of sums was
  1.174×. The complete operation on the same plan gave
  1.057×. All 1,920 four-way plan digests agreed.
  The Qwen4 35B A3B UD-IQ3_XXS service on 3090 ran 24 such
  launches per replay. Its most frequent matched replay groups
  at 1, 4 and 8 streams measured
  1.208×, 1.263×, 1.256×
  across those launches. These are stage times.
- **Guarded repeat.** Repeat the full comparison using the short-K
  guard on the same 8 cards, 53.08→45.55 μs,
  1.165×. 125/128 at least 1.05×, minimum 1.000×.
  Across all 1,920 plans, digests matched all eight processes.
  The same-plan full operation gave 1.056×. The automatic
  Qwen4 35B service on 3090 measured
  1.204×, 1.287×, 1.280×
  across the matched Down launches at 1, 4 and 8 streams.
- **Transfer.** On 8 cards, test both address modes at 1,4,8,16,24,32
  tokens. H×K=1280×256, 3072×768,
  2048×1024, 4096×1536, 2048×2048. Seven paired samples per case.
  Across the two shorter shapes, natural and fragment order gave
  1.237× and 1.147×, 0 losses in 384. The three longer shapes
  lost 52 and 89 cases of 288, minima 0.863× and 0.908×. Removing
  the cap still lost 11 and 9.
  Limit the new loop to one through three complete blocks of K.
- **Turing check.** RTX 2060 Super and 2070 Super, direct kernel
  comparison only, including both bank orders and pointer tables.
  Across H1280 K256, H2048 K512 and H3072 K768 it gave 1.167×,
  220/224 at least 1.05×, minimum 1.044×. Both devices also
  improved on long K. Keep the same guard given the losses above.
- **Decision.** Keep #2145's exact signed operands and use the
  full-block loop under tensor MMA on this schedule, natural and
  fragment banks, direct and relocated. Other paths stay unchanged.
  Across the two shorter shapes the stage gave 1.244×, minimum
  1.015×, 0 losses in 192. At four or more blocks it lost 82/288
  with a minimum 0.868×. Removing the bound still lost 13/288.
  Limit the new loop to one through three complete blocks of K.
- **Decision.** Keep the full-block loop with the biased grid
  under tensor MMA for this schedule. No new layout or policy.
  Keep the original decoder for all other cases.
### BA. Emit IQ2_XS A16 MMA operands directly with byte permutes

- **Regime.** Qwen4 35B UD-IQ2_XXS, RTX 4060 Ti, T=4,12,24. The 24
  layers with a grouped IQ2_XS register-MMA down stage take 6.47, 10.2,
  11.4% of the respective spans in the 2206ee76a baseline traces. Most
  use four warps, one M tile per warp and one N tile. Its up stage is
  independent. Prior IQ2 sign selectors target integer operands.
- **Law.** A lane decodes two runs by eight groups by four K steps for
  K=512. Each group needs four exact signed magnitudes from {8,25,43}.
  The BF16 encodings use just seven distinct bytes. A table word of four
  byte-permute selectors, with the sign selecting a second high byte,
  can generate all four operands by two permutations. FP16 uses nine
  bytes, but a common XOR of each high byte by 8 makes two bytes coincide,
  so it also fits, at a cost of two XORs. No scaling or rounding changes.
  The old path builds two FP pairs with subtracts and applies four sign
  bits separately with two more permutes and two XORs.
- **Controls.** B derives positive selectors while staging the 512-entry
  grid and adds a 256-word shared sign map. C reconstructs the sign mask
  in registers. D stages precomputed selectors for both and E for the
  positive bytes only. All use the original MMA, activation and epilogue.
- **Prediction before implementation (28.12).** On synthetic H=2048
  F=512, 256 experts, top-8 T=4,12,24, expect 1.06–1.28x for B/D,
  1.02–1.15x for C/E on BF16. FP16 saves two fewer instructions per
  group. Extra shared traffic may erase the gain. Require byte equality
  against all 512x128x2 entries on both operand types, guarded output on
  real dimensions, and 5% or more on multiple cards with no repeatable
  loss over 2%. Check other widths, schedules and the faster alternatives.
- **First screen.** D gave 1.73x on Volta but lost up to 9% on RTX
  4090, more at concentrated routing. SM89 uses 110 registers against
  126 before, both enough for only four CTAs. All four variants passed
  the bit comparisons. Test the cost of the new sign table separately.
  Move the staging barrier after the first weight fetch, vectorize the
  fixed 1280-word staging copy for 128 threads, bound registers for five
  CTAs, and try reading selectors through L1. Predict 1.05–1.2x for
  overlapped staging but only 0.8–1.15x for the L1 control.
- **Second screen.** A vectorized 5 KiB copy exposed a 1.10x cold
  speedup on RTX 4070 Ti and 4090, more with a fixed one-subtile plan.
  The latter still lost up to 7% on concentrated experts on RTX 2080 Ti.
  Try generating the selectors from the existing 512 32-bit words of
  levels. Each word makes two selectors through two byte permutes, halving
  table reads. The 128 threads of the measured schedule split the sign
  map one entry each. A second control only unrolls the original table
  copy. Predict 1.05–1.2x on BF16 and 0.97–1.06x on the FP16 path.
- **Third screen for Down.** Generating selectors from the existing
  levels and folding a single subtile into the CTA index (F) wins the
  spread and warm runs by 8–18% on the BF16 path. On the FP16 path it
  loses up to 7% with concentrated routing. Unrolling only the original
  FP16 grid copy (E) gains 4–5% with the old sign arithmetic. Combine
  these in the one-subtile Down wrapper, leaving other plans untouched.
  Expect 1.05–1.18x on BF16 and 1.02–1.07x on FP16. Test other inner
  widths before adopting this specialization.
- **IQ2_S and fragment extension, prediction before implementation.**
  In the same recorded 24-token graph, eight Down calls consume another
  4.37% of the span on the IQ2_S fragment layout. Its grid also uses
  8, 25 and 43 but has 1024 entries and independent eight-bit signs.
  At 128 threads, direct BF16 selectors need eight 32-bit loads, sixteen
  byte permutes and eight shared pair stores per thread during staging.
  Compare a 512-word sign table, a computed four-sign mask, a 16-word
  lookup, shared packed levels and the old decoder with just its staging
  loop unrolled. A shorter inner width may not amortize the extra staging.
  Require equality at 1024 x 256 x 8 operands and in guarded kernels on
  both the published and fragment layouts. Predict 1.03–1.17x on BF16
  and 1.02–1.08x on FP16 with the original unrolled copy.
- **Chosen extension.** The 16-entry sign table loses to the independent
  sign expression. Use a parity map only on IQ2_XS and the independent
  sign nibble on both IQ2_S layouts, with one common magnitude table
  generator. Check generated code and the whole operator on all three.
  Require no repeatable losses over 2% compared to the old Down tile.
- **Combined decoder.** Compare against 2206ee76a. The specialization
  is only for the existing 4x1, one-subtile, contiguous-bank Down
  stage. Preserve every plan, reduction order and scaling operation.
  No model names, board tables or new codebooks. Keep the one-subtile
  constant in the kernel body. Assigning to the kernel argument itself
  cost a 560-byte stack frame on SM120a in the discarded prototype.
- **Direct verification.** The final decoder on 2080 Ti, 3060, 3090,
  4060 Ti, 4070 Ti, 4070 Ti SUPER, 4090, 5070 Ti and 5090, H=2048,
  F=512, 256 experts, top 8, T=1,2,4,8,12,16,24,32. Over rotating
  random banks, spread and concentrated routing, both IQ2_S layouts and
  IQ2_XS, geometric means of per-cell median ABBA ratios (nine samples)
  gave 1.1183x, 28.80 to 25.75 us across cell medians. 417 of 432
  cleared 1.05x, the one loss was IQ2_XS concentrated T=24 on 5090
  at 0.9952x. Guarded outputs matched the baseline byte-for-byte, with
  sampled dot products checked against a CPU reference and independent
  verification of all 65536 x 8 IQ2_XS and 262144 x 8 IQ2_S operands.
- **Operator check.** The Down sweep of ninferno_moe_bench on 2080 Ti,
  3060, 4060 Ti, 4070 Ti, 4070 Ti SUPER, 4090, 5070 Ti and 5090,
  IQ2_XXS GateUp, IQ2_S Down in both layouts, same shape and
  T=1,4,8,12,24,32, order ABBABAAB. The isolated node after R8 GateUp
  went from 59.63 to 53.19 us (1.1210x on the same tile). Relative to
  the fastest prior A16 plan 96/96 cleared 1.05x, geometric mean
  1.1206x and minimum 1.0587x. Including lower-precision R8 Down
  reduced that to 80/96 and 1.0888x with minimum 0.7927x. The whole
  synthetic operation on the same plan was 1.0515x, minimum 1.0157x.
  All paired plan digests matched. The layer and fragment tests passed.
- **IQ2_XS control.** The preceding IQ2_XS-only build on the nine
  devices of the direct check, same shape and eight widths, delivered
  47.74 to 42.77 us, 1.1162x against the best old A16 tile, 68/72 at
  least 1.05x. Against all prior Down plans including R8, 61/72 cleared
  1.05x and the geometric mean was 1.0885x. The R8 alternatives are
  faster on 2080 Ti and GV100 but quantize the activations. The latter
  board selects another tile or R8 by default and is excluded here.
  On actual Qwen4 35B A3B UD-IQ2_XXS, ABBA, 1, 4 and 8 streams,
  the same IQ2_XS-only build gained 1.1139x on 4060 Ti and 1.0853x
  on 5070 Ti over the 24 IQ2_XS Down nodes of matched complete graphs.
  All six cleared 1.05x. The unprofiled round ratios were 1.0010x to
  1.0117x, with equal output hashes on two control prompts. Distinguish
  this prototype measurement from the combined decoder above.
- **Combined decoder on the model.** Repeat the ABBA replay profile on
  Qwen4 35B A3B UD-IQ2_XXS with the final build. Compare the most
  frequent complete matching graph by kernel name, grid, block and
  launch multiplicity, normalizing only changed Down symbols. Its 24
  IQ2_XS and eight fragment-order IQ2_S nodes at 1, 4 and 8 streams
  cleared 1.05x in all 12 format and device cells and in both pairs
  of each. Geometric means were 1.1226x on 4060 Ti and 1.1051x on
  5070 Ti, minimum 1.0832x. The most conservative individual pair was
  1.0640x. Sums of the two per-format medians at eight streams changed
  from 4565.93 to 4133.24 us and 1276.67 to 1159.44 us respectively.
  The two boards used different graph shapes at that concurrency.
  Matched groups covered at least 97% of recurring launches. Graph
  spans improved by 1.0128x and 1.0135x across the three stream counts.
### CD. Decode one Q2_0 code byte directly into a four-value MMA operand

- **Regime.** Qwen3.8-Flash-Next published Q2_0, H2560 F640,
  top ten of 512, eight-stream decode on RTX 4070 Ti Super, base
  2206ee76a, start timing off. A graph with 48 relocated 1x8
  GateUp launches and 48 relocated 4x1 Down launches spends
  6505.16 and 3084.05 microseconds there. At one stream the same
  stages take 1122.67 and 566.28 microseconds. The 1x8 GateUp
  has two or three K steps per warp. The Down warp has five.
- **Counted law.** Every step decodes eight Q2_0 bytes per row
  and lane. Each byte expands two-bit fields to four bytes, forms
  two positive pairs at an artificial exponent and subtracts a
  bias from both. That is at least two shifts, two combines, two
  permutes and two pair operations for a known set of only 256
  inputs. A 2 KiB shared lookup replaces those with a byte index
  and one 64-bit load, amortized over 16*2560*2/4 = 20,480
  lookups per GateUp CTA or 64*640/4 = 10,240 per Down CTA.
  A register-only alternative uses the same four values as byte
  constants. A second observation is that each lane reads two
  16-byte vectors to pick eight bytes while its quad reads the
  same vectors. A quad exchange can reduce these requested bytes
  fourfold. The actual DRAM footprint stays the same, at most
  80*1280*2560*18/64 = 73.728 MB for one GateUp call at T8,
  half that for Down. The bound can dominate on an already
  bandwidth-limited device. Predict 1.07-1.22x per affected
  stage on decode-limited devices and 0.96-1.04x if bandwidth
  dominates. Bank conflicts, extra barriers and register pressure
  can erase the gain.
- **Acceptance before experiments.** Compare unmodified and
  candidate grouped paths at 1,2,4,8,12,16,24,32 tokens with
  rotating banks. Use top ten spread and concentrated jobs,
  paired ABBA/BAAB event samples inside identical graphs and
  exact output checks including relocated rows. Require unchanged
  BF16 output bits and at least 1.05x on two GPUs in a common
  active regime, followed by full production plan controls and a
  real model trace before proposing. Exclude hot-only wins.
- **Measured.** Across seven boards the 2 KiB code table
  averaged 0.906x on GateUp and 0.908x on Down. Register-only
  conversion gave 1.008x and 0.983x. No cell of these paths
  reached 1.05x. Keep the published decoder and address map.

### CE. Assign the gated K reduction to the live column warps

- **Regime.** The Q2_0 1x8 gated projection has one to eight
  columns in a job. Eight warps compute a 16 by 8 tile for each
  of two projections. The other seven warps send their fragments
  to warp zero, including dead columns. On sm89 the relocated
  production kernel has 56 LDS in this fold. Even single-column
  jobs pay the same price. In the first screen on 5070 Ti, the
  2-KiB code dictionary lost (0.874x gate GM) and direct register
  unpacking gained only 1.010x. This test keeps the published
  decoder and changes where the full-precision reduction runs.
- **Counted law.** Put all eight partials in shared memory and
  give each live column one warp. Its first 16 lanes sum gates,
  its last 16 sum up values. Preserve the FP32 K summation order
  and shuffle the up values once. When a job has one column the
  reduction issues 8 shared loads and 7 adds instead of 56 and
  56. This costs 8 more shared stores across the whole CTA.
  For eight columns the warps make 64 loads in parallel in place
  of 56 in series. XOR the two low bits of the bank with the
  independent gate/row-half bits to keep stores and reads conflict
  free. A second design loads gate and up partials into the same
  lane, one warp per pair of columns. Alternative: reduce in
  warp zero and dynamically skip absent odd columns.
- **Independent control.** Remove predicates on closed row and
  K tiles where the launch guarantees them. A single-subtile
  job takes its index directly without the integer division.
  A short 2-3 step schedule can issue the initial loads
  unconditionally. These changes do not alter the decoder,
  number of warps or order of MMA updates.
- **Prediction before timing.** Expect 1.04-1.15x for one
  live column, 0.96-1.06x for dense jobs. Removing known-true
  predicates may add another 1.02-1.08x. Retain the same
  correctness and acceptance criteria as CD, testing each
  mechanism independently before a joint comparison.
- **Measured.** On rotating relocated inputs the column-pair
  reduction alone gave 1.041x and the short loop with the late
  final load 1.130x. Together they gave 1.181x over 112 cells
  on seven GPUs, two below 1.0x. The loop gain exceeded the
  initial estimate. Keep the original decoder and use the
  pair fold only on the closed tiles with two to three waves.
- **Production.** Base 2206ee76a, both binaries with Q2_0 enabled
  in moe_bench. BAAB, graph, stage replay, two passes of 12
  repeats, H2560 F640 E512 top ten, T1,2,4,8,12,16,24,32.
  Take the best old mean of each gate-up, tiles, widths and
  auto row independently per cell. Across RTX 3060, 4060 Ti,
  4070 Ti, 4090, 5070 Ti and 5090, the geometric mean fell
  from 132.01 to 117.61 us, 1.122x. 47/48 reached 1.05x.
  The 5090 at T32 gave 1.044x. All 672 plan and width
  digests matched across builds and reruns. The unforced
  projection gave 1.207x and the whole MoE call 1.115x.
- **Limits.** A separate direct/relocated control at H2048,
  2560 and 3072 measured 1.190x over the old 1x8 on mixed
  routing, all 288 cells faster. For ten fixed hot experts
  five of 288 cells were slower on a 5090 with relocated
  pointers, as low as 0.945x. Against the fastest of all
  four narrow schedules the same mixed and fixed workloads
  gave 1.093x and 1.004x. The 2x2 schedule is still faster
  in some high-reuse cases. This change leaves it available.

### Fold invariant QSA prefill in four two-column warps

- **Regime.** Invariant Qwen4 and Flash-Next prefill, width over eight at 16 split capacity. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  qwen4_qsa/sparse_attention.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The 128-lane register fold saves a CTA barrier and exposes all
  the pair loads. With one tile and the old short-kernel shortcut, this
  reduced issue width cost up to 10 percent on Blackwell. Keep that kernel
  for the whole decode and short-verify range. Only replace the wide merge.
- **Prediction.** 0.55 to 0.90 of the old wide merge, unchanged dispatch for W <= 8. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 1856 target cases, median stage time moved from
  8.4480 to 5.2407 us. The geometric mean paired speedup was 1.535x.
  The confirmation ranged from 1.325x to 1.926x per GPU.
  1820 cases cleared 1.05x, 0 lost and the weakest reached 1.019x.
  Both arms passed the independent reference and byte checks.

### Put four short GDP groups into two warps on busy grids

The grouped and contiguous paths profit from packed half warps. Use four groups for widths up to 128 when groups divide by four and there are at least 16 original group CTAs per SM. All other calls keep the one-warp layout. Compare generated data and output guards with the previous kernel across all widths up to 128, padded strides, partial and odd group counts. Require >=5% on two architectures and exact results, predict 20 to 70% on long prompts.

Measured against 81784a18b on generated inputs. All / 5.861 / 3.728 / 1.572× / 1543/1620 / 10 / 0.944× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). The strided subset alone reaches 1.573× in 810 active cases, minimum 0.946×. The harness launches on an ordinary stream. It does not time the dependent scan or any overlap with projection.

### Fold invariant QSA prefill in four two-column warps

- **Regime.** Invariant Qwen4 and Flash-Next prefill, width over eight at 16 split capacity. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  qwen4_qsa/sparse_attention.cu at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The 128-lane register fold saves a CTA barrier and exposes all
  the pair loads. With one tile and the old short-kernel shortcut, this
  reduced issue width cost up to 10 percent on Blackwell. Keep that kernel
  for the whole decode and short-verify range. Only replace the wide merge.
- **Prediction.** 0.55 to 0.90 of the old wide merge, unchanged dispatch for W <= 8. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 1856 target cases, median stage time moved from
  8.4480 to 5.2407 us. The geometric mean paired speedup was 1.535x.
  The confirmation ranged from 1.325x to 1.926x per GPU.
  1820 cases cleared 1.05x, 0 lost and the weakest reached 1.019x.
  Both arms passed the independent reference and byte checks.

### CH. Reuse an activation slab across the four grouped Down row warps

- **Regime.** Qwen3.8 Flash-Next Q2_0 H2560 F640 down: four
  warps covering 64 rows, all at the same K positions. The
  activation for the packed slots is identical across those
  warps. The decode-only CD arms on six devices lost here.
- **Counted law.** Every warp of each CTA requests eight
  8-byte chunks per activation group at every K step. Five
  steps times four warps is 160 load instructions for the
  same 40 addresses per lane. Have all four warps fill a
  single 10 KiB activation slab in 40 warp loads. Compare
  an aligned 16-byte variant. Four consumers of each chunk
  still need a shared read, so this wins only where the
  previous load latency was exposed. Independently let the
  lanes representing unused activation columns load the
  first live slot. The discarded columns no longer need
  zeroing or a load predicate. This is safe only for a
  positive slot count and a single tile with independent
  MMA columns. The store predicate stays in place. Compare
  the two ideas with removing tail predicates on complete
  tiles, and with an unrolled four-step prefix followed by
  one or two steps, without changing any K additions.
- **Prediction before timing.** Expect 0.90-1.10x for shared
  staging and 1.01-1.08x for eliminating dead-column
  predicates. For full-tile short loops expect 1.04-1.15x.
  Test direct and relocated banks against all four narrow
  schedules and require exact output and the same acceptance
  as CD.
- **Measured.** The short unroll with inactive columns reading the
  first live input and a five-CTA register bound gave 1.123x
  against the fastest narrow schedule on six GPUs, 131/192
  cells at 1.05x or above. The minimum was 0.9998x. Using the
  16-byte shared copy with the same unroll gave 1.084x with
  28 losses. Keep the original per-warp activation loads.
- **Production.** Hold CE fixed. BAAB with the same Q2_0 name
  in both executables, graph and stage replay, two passes of
  12 repeats, H2560 F640 top ten of 512, T1, 2, 4, 8, 12, 16,
  24 and 32. For each width take the best old Down mean over
  all 22 gate-up, down, tiles, widths and auto rows. RTX 3060,
  3090, 4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti and
  5090 gave 64.90 to 58.81 us (1.1035x geometric mean).
  42/64 were at least 1.05x. One 4090 T2 cell measured
  0.980x against a repeat of the same plan, 1.000x in the
  Down sweep itself. Same-plan and auto Down averaged 1.1145x
  and 1.1125x. All 1408 plan and width digests matched across
  the four processes. Unforced MoE calls averaged 1.031x.

## Pair the embedding broadcasts in short Qwen4 MTP stems

- **Regime.** Four HC streams with H=2048 or 2560, supplied or gathered
  embedding, before the MTP input projection. The existing embedding CTA
  writes four packed copies while each hidden CTA writes only one.
- **Prediction before timing on a441c49ca.** Split the four stores
  between two embedding CTAs and use a single barrier per row. Each
  warp combines the same eight sums of squares in XOR-4,2,1 order.
  Keep the 256-lane accumulation and FP32 quotient rounding. Expect
  10 to 25% on short calls. Only use six CTAs per column when the
  grid fits one block per SM.
- **Result.** 6 GPUs, 2.486 to 1.960 us, +18.39% over the best of
  both existing paths and 68cdcdda2. 213/232 cases reached 5%. The
  minimum was -3.71%, including the RTX 2080 Ti short-grid losses.
  The original five-CTA kernel and streaming fallback retain their
  device code. The possible 257 to 512 column extension did not
  improve on forced alternatives, so its dispatch is unchanged.
  Generated activation rows, kernel time only.

## Compute Qwen4 GDN rate and beta directly from two independent control banks

The RTX 3090 Qwen4 35B-A3B IQ1_S four-stream trace has 60 calls
of Q8Decoder Store with 32 rows, 2,048 inputs, a 16-warp K
reduction and one token tile. The Qwen4 published NVFP4 graph
on RTX 5090 has 60 BF16 controls using two token tiles and
eight cluster ranks. In each GDN layer these produce a pair of
columns for a third kernel to read. They have no input RMS
normalization. In this execution path beta and alpha can have
different allocations. No contiguous pair of weights is assumed.

Distribute the two banks across the row blocks of one launch.
Read each bank with its own code and scale pointers. Keep the
selected RegisterMma step, the K order inside each warp, the
ascending warp partials and any cluster-rank sums. Round the
projection to BF16 exactly where the original stored. The final
owner computes sigmoid for beta, or adds the time bias and
applies softplus and the log rate for alpha. Write the two FP32
planes directly. No intermediate BF16 global write or read.
Compare an alternative assigning both 16-row banks to the same
warp to share X, and a short fixed-length packet loop.

Compare every candidate to separate stock calls followed by
the current Qwen4 gating kernel including the PDL overlap of
the two stock projections. Retain the strongest same-precision
stock geometry and check the others separately. Verify each
candidate against its precise source schedule on random and
edge inputs, including a large time bias. Also compare both
FP32 planes against an independent CPU calculation. Expect
five percent over the fastest separate calls at the measured
short widths without selector, row-layout or arithmetic changes.

## Fused GDN controls after the register MMA screen

For 32-head, width-2048 controls on a Qwen4 graph the 16-warp CTA
and eight-rank, eight-warp CTA gave fast projections while keeping
each measured reduction tree. Use one 16-row bank per CTA and one
owner warp per output lane group. Loop one step at a time so there is
no hardcoded hidden size. No early loads or changes to the selector.
Use explicit bank selection instead of a dynamically indexed by-value
array, which generated a local stack in the first screen.

Expect at least a five percent gain over the best register MMA plus
postprocessing path for the two observed reductions. Include the
stronger controls of adjacent merged weights, W4A8 and R8 paths
including a paid shared quantization, and the standalone 35B direct
BF16 GDN kernels where available. Those direct kernels omit the
mandatory intermediate BF16 rounding of the measured Qwen4 path.
Report them separately. Verify all fused answers against their own
selected schedule bit for bit and compare to FP64.

### Result on the independent GDN control banks

The linked operation reduced two projections and their gate to a
single launch. The output follows the selected K reduction and
rounds each projection to BF16 at the original boundary. The
selector has no new route or fit. The original workspace is still
reserved. This saves the write and subsequent read of two BF16
planes, or 8 bytes per head per token.

Against the fastest available linked control for independent banks,
352 of 352 cases cleared five percent. Median speedup was 2.156x,
minimum 1.339x. These were 22 shapes in both a rotating and repeated
input graph on RTX 3060, 3090, 4060 Ti, 4070 Ti, 4070 Ti Super, 4090,
5070 Ti and 5090. The comparison includes admitted A8 routes and
their quantization cost. The separate AllowA8 policy check joined
144 cases and declined 32, keeping the original path. No AllowA8
case contributes a second time to the 352. A prototype comparison
that also allowed a physically merged bank and a different rounding
boundary cleared five percent on only 222 of 256 cases. Those paths
remain outside this fusion.

On Qwen4 35B-A3B the elapsed spans of the thirty control operations
in matched joined graphs fell by factors of 1.177 to 1.562 on RTX
5090 with NVFP4 and 2.464 to 2.530 on RTX 3090 with IQ1_S. Each of
the thirty spans cleared five percent in every such graph. One
signature on each device had no counterpart and was excluded.
Strict response hashes and speculative counts matched. Single
stream on 3090 and eight streams on 5090 retained the prior path.
The ratios refer to the control operations only.

The new self-contained CUDA unit uses the existing non-RDC archive.
Adding it to the relocatable group changed the device-link partitions
and exposed an existing shared-memory link overflow in unrelated
Gemma and FP8 objects on SM86 and SM89. The original partitions
remain intact. This does not resolve that independent build issue.
## Select the history tap before loading on multi-wave GDN grids

- **Regime.** Mixed convolution, recurrence and output gate in one verify
  launch. FP16 state, width below the existing mask boundary. Qwen4 35B uses
  32 value heads with a sigmoid gate. Qwen3.8 27B uses 48 with SiLU and side
  tokens. Both spend about 5% of a representative eight-stream graph here.
- **Law.** A convolution output needs four packets. Choosing a source for
  each causal tap before its load avoids a second history load path. Group
  four adjacent value packets by token. Preserve each thread's ordered four
  FP32 FMAs. Only the record's owner writes the gate. Empty rows do not
  read their 32 KiB of state per value head, and still participate in the
  global ticket and the final reduction.
- **Prediction.** A 128-thread CTA at 96 registers permits five resident
  blocks with 65536 registers per SM. Ask for eight on grids with more
  than two such waves of value tiles. Expect 5 to 18% on dense batches,
  with higher gains on padded ones. Check register spills and the cost of
  the new predicate. Small grids, non-half state and masked trees retain
  their launch. Compare causal and side calls against both the existing
  mixer and the independent eager operations.
- **Prior experiments.** Consolidating ticket updates and moving the head
  fence alone had little effect. The address rewrite in isolation increased
  a Blackwell side kernel from 96 to 120 registers and lost up to 15%.
  Bounding registers without changing the tap loads was also insufficient.
  A rotating-state test exposed a regression hidden by warm replays when
  sequences were empty. Check padded and dense rows separately.
- **Small grid control.** The first production version requested a
  minimum of one block per SM on the reference path. That annotation
  alone raised the original Turing side path from 72 to 96 registers
  and lost 15% for one batch at width 4. Keep separate kernel entry
  points and compare the old path independently.
- **Transfer check.** At 170 SMs the initial two-wave approximation
  also admitted a partially empty batch of six 36-head sequences. In
  a fresh sweep this lost as much as 6% at widths 5 through 11. Use
  two six-block waves for up to four tokens, where each warp stages
  at most one token. Above that, require two complete waves at the
  new eight-block limit. Test the boundaries and the short-call
  fallback on a separate random seed before accepting the change.

### Recheck short GDN verify after #2147

- **Regime.** FP16 state, no side columns, two to four tokens, at least 128
  value heads across sequences. Prioritize Qwen4's 16/32 heads at B4 and B8.
- **Prediction.** Before timing, expect 5–15% over current dispatch for B4 on
  large devices where the packed path stays off. At B8 the packed path may
  already cover the gain. Compare each existing kernel on the same inputs.
  Try the original short grid, packed plus per-head arrivals and the smaller
  change of one normalization token per warp alone. Compare six and eight
  resident CTAs for the packed short forms. Require identical bytes.
- **Screen.** On RTX 4090 B4 T3 cold, stock 14.080 µs, packed 12.320 µs,
  original per-head short 13.056 µs. The combined kernel ran in 11.776 µs.
  This invalidates the previous comparison against stock alone. Across
  the admitted shapes on this device the simpler packed norm-only kernel
  reached 1.021× median over the faster control. Six blocks with per-head
  publication gave 1.038×. Eight gave 1.069×, minimum 1.026×.
- **Refutation.** The 4090 and 5090 runs with seed 879531 refuted the all-gate rule. SiLU lost
  at 192 heads when packed was off. The final host guard retains the existing packing
  threshold for SiLU. Only sigmoid can enter early. Before this guard, 1.0866× median against
  the faster existing entry, 319/468 at or above 1.05×, 16 below 1.00×, minimum 0.8610×. The
  median relative to current dispatch was 1.1619×.
- **After the SiLU guard.** 1.0489× median against the faster existing entry, 400/816 at or above
  1.05×, 13 below 1.00×, minimum 0.9691×. The median relative to current dispatch was 1.0580×.
  The lowest ratio was on RTX 3090, Hq16/Hv48 B8 T2, padded warm.
- **Additional boards.** 1.0414× median against the faster existing entry, 154/468 at or above
  1.05×, 11 below 1.00×, minimum 0.9691×. The median relative to current dispatch was 1.0414×.
- **Depth limit.** A separate stress run (seed 547931) covered 128 to 896
  value heads across sequences, including partial batches. The combined
  grid lost to the faster entry in 63/264 cases on RTX 3090 and 138/264
  on RTX 3070. All 201 losses were past 16 reader CTAs per SM. Limit the
  short grid to two waves at its eight-block launch bound. This also skips
  all calls below 64 SMs. Keep both original entries as controls.
- **Tradeoff.** Applied to the four-board sweep, 426 cases remain. Median
  1.0721× over the faster control and 1.1072× over dispatch, 284 at least
  1.05×, one at 0.9999×. Of the 390 dropped cases, 116 were at least 1.05×.
  The stress run retains 24 cases, median 1.0633×, minimum 1.0369×.
- **Prediction before recheck.** On seed 907623 expect at least 1.05×
  median over the faster control inside the limit. Test 16 fixed grids
  including both sides of the limit, T2 to T4, both gates and full and
  partial batches. Report excluded wins and all selected losses.
- **Recheck.** On the 3 devices, 456 cases switched. Median
  1.0961× over the faster control and 1.1296× over dispatch.
  334 reached 1.05× and 1 fell below parity, minimum
  0.9997×. Above the new ceiling, 204/456 would have reached
  1.05×. The captured public dispatch matched all 106 checks per device.
- **Served (DECISIONS 362).** Qwen4 35B IQ3_XXS, four chats: +1.6% on RTX 5090, +0.6% on RTX 4090; eight chats: +0.8% and 0.

### SM75 Q4 A16 paired SwiGLU, direct producer for the four small-T tiles

Prediction recorded before combining the screened direct paths. The four-warps-by-one-stage
pairwise projection can keep the code row, matching half scale and activation chunk in
the consuming lane, removing intermediate CTA traffic. Expect a gain over the fastest
same-input-precision path throughout T=2..32 on Turing, including partial tiles.
One 16-row tile suffices for 8 columns. Two reduce repeated X loads at larger widths.
For 24/32 columns, permit a three-CTA register budget to avoid spills.
Compare exact BF16 output against the previous R32 W4 primary kernel and require
matching K accumulation order. Treat activation-quantized routes separately and include
packing cost in end-to-end comparisons. Keep native BF16, non-paired, partial-K and
one-token paths unchanged. Count the combination once.

### Full-width activation addresses on the one-tile Q4 path

The first production-shaped one-fragment kernel beat the best A16
alternative by only 4.0–4.9 percent at seven tokens in two seeds on
a held-out Turing GPU, despite a gain above five percent at its other
widths. Test whether removing predicated input loads in partially
occupied warps improves consistency. Compare saturation to the last
active token, fallback to token zero and retaining the original
zero-fill. All addresses must remain inside the actual input and
all active fragments must remain bitwise equal. Evaluate all widths
from two to eight on multiple devices, preserve the same reduction
and count this as an ablation of the single Q4 direct change.

Result using the production direct kernel at T2..32 on
4 Turing devices, both cache states and all 31 widths.
Against the fastest of six dedicated schedules, 18 RMMA and three
Tiled A16 controls, 248/248 reached 1.05x, minimum 1.055x and median 1.276x.
Including A8 with input packing, 226/248 reached 1.05x, minimum 0.963x and median 1.244x.
Paired tenth percentile versus that A16 control, 245/248 reached 1.05x, minimum 1.039x and median 1.266x.

CUDA 13.2 SM75, full T8 uses 2048 shared bytes instead of 9472
per CTA and 75 registers instead of 121, with twice as many CTAs.
Full T32 requires 16384 shared bytes instead of 21760 and 161
registers instead of 128, with a three-block launch bound.
Both retain two CTA barriers. For scale planes aligned only to four bytes the host
retains the old launch. The output matched the stock four-way
split bitwise on every tested width.

RTX 2080 Ti, Qwen3.8 27B UD-IQ2_XXS DFlash2, earlier narrow
build in ABBA order. The five paired projections per graph at one
stream averaged 534.783 to 177.985 us per call, at two streams
678.060 to 257.219 us. Live output hashes matched for both prompts.
The same board's earlier T7 A16 probe reached only 1.049x cold
and 1.040x warm against the fastest alternative.

The final build's three dominant graphs matched in BAAB order after
normalizing just the paired kernel geometry. The five paired projections
per replay on RTX 2080 Ti took 552.791 to 176.444 us per call at one
stream, 705.198 to 229.321 at two streams, and 927.690 to 401.726 at
four streams. Minor four-stream groups differed and were excluded.
Both live hashes and all checked speculation counters matched.
Temperatures rose from 52°C to 77°C in the isolated RTX 2080 Ti run.
## IQ1_S in the generic register MMA, emit exact half values on Turing

A Qwen3.8 27B UD-IQ2_XXS DFlash2 trace with one stream and six
columns contains 23 generic IQ1_S SwiGLU projections at 319.7 us
each on RTX 2080 Ti. The shared codebook stores trits. The current
generic decoder emits BF16 values and SM75 emulation converts each
of them back to half at the MMA. All six trit-plus-delta values
are exactly representable in half. Use the existing four-byte
lookup with half low/high bytes instead of BF16 bytes only inside
the generic SM75 MMA step. Reuse its exact activation conversion.
The public decoder, MoE codebook, table format and K order stay
unchanged. This is separate from changing MoE byte-permute
selectors or how warp-sized tiles stage the codebook.

Test all generic RMMA, Tiled and packed A8 alternatives at T1 to
T8 with the same input and output layouts. Include both SwiGLU
and ordinary stores, question the benefit on held-out widths and
check raw half operands against exact grid-plus-delta values.
Predict at least 5% over the best A16 launch on two Turing devices
and no change to the original multiplication and accumulation.
No production change until compiler facts, selector effects and
model-level output stability have also been checked.

### Launch the exact IQ1_S packet only after selecting the reduction schedule

Feeding lower instruction counts into a previously trained ranker changed entire
reduction schedules on two Turing PCI IDs in the first prototype. Keep the four
original instances for feature definitions and for wider launches. Emit the four
packet implementations as distinct one-token-tile latency instances. Predict
identical schedule choices, calibrated execution pricing and the same arithmetic
for the tested narrow calls. Verify freshly extracted rows against the direct
prototype, and replay both activation precision policies on every listed Turing
device. This is the same decoder change with a release guard.

### Result for generic IQ1_S on Turing

An earlier DFlash2 graph of Qwen3.8 27B UD-IQ2_XXS at T6 on an RTX 2080 Ti
called IQ1_S SwiGLU 23 times at 319.651 µs per call and IQ1_S Store
29 times. The recorded Store sizes are 6144, 10240, 16384 and 17408
rows. This trace identifies hot projections. The controlled timings use
synthetic weights and activations at the same projection shapes.

Turing uses half inputs for MMA. The original decoder writes BF16 pairs
then converts them to half before use. Emit the low and high half bytes
directly from the same signed trits. The six possible values are exact
in both formats. Keep the table, shared memory, scales, K partition,
accumulation order and epilogue. This change only applies to generic
IQ1_S, one row tile and one token tile, one M warp, four or eight K warps,
one CTA per cluster, T1..8, Store or gated projections on SM75.
AddResidual, grouped MoE and wider calls keep their existing code.

#### Real Qwen3.8 27B UD-IQ2_XXS, RTX 2080 Ti

DFlash2 with five draft tokens, startup timing off and an eight-request
concurrency limit. Two independent starts per build in BAAB order. A is
the tree of 2206ee76a. B is ebc5b21e760b0f15a4bff565737fd425569480c9.
Only the proposal and generic linear tests differ from B in this patch.

Each one-stream capture includes 20 replays of a 752-kernel graph. Match
the full multiset of kernel names, grid, block and call count per replay.
The only change is the template flag of the 52 targeted IQ1_S instances.
All of them retain one M warp and eight K warps. The nine IQ1_S residual
adds and twenty R8 calls are unchanged. Timings are the median of the two
capture summaries per build, divided by calls per graph.

| Projection | Output rows | Calls | Old µs | New µs | Speedup |
|---|---:|---:|---:|---:|---:|
| SwiGLU | 17408 | 23 | 319.008 | 203.104 | 1.571× |
| Store | 17408 | 9 | 169.548 | 126.527 | 1.340× |
| Store | 16384 | 8 | 164.516 | 121.958 | 1.349× |
| Store | 10240 | 6 | 106.401 | 79.671 | 1.335× |
| Store | 6144 | 6 | 66.126 | 49.427 | 1.338× |

The five groups sum to 11214.391 → 7560.397 µs per graph, 1.483×.
Kernel durations can overlap. Even comparing the faster A with the
slower B separately for each projection gives at least 1.332×.

| Streams | Replays × kernels | Primary graph span, µs | Separate live step, ms | Live ratio |
|---:|---:|---:|---:|---:|
| 1 | 20 × 752 | 51636.919 → 48043.345 | 51.9625 → 48.2915 | 1.076× |
| 4 | 24 × 1582 | 89890.680 → 89902.373 | 91.2070 → 90.9535 | 1.003× |
| 8 | 24 × 1794 | 136131.559 → 136470.763 | 139.5115 → 139.0635 | 1.003× |

The primary graphs at four and eight streams match without normalization
and contain no affected launches. Treat them as controls. Secondary
replay groups differ at four streams in both B runs and at eight in one
B run. No speedup is attributed to these controls. The summaries cannot
establish node order or identity of the entire trace.

All four starts reproduced the recorded SHA-256 and token counters for
the profiling check prompt and both 96-token live checks. Per-stream
accepted and drafted counts match across the four traces. The separate
timed rounds also match on tokens per step, acceptance and plain tokens.
Those rounds have no per-stream output hashes. Temperatures peaked at
74 °C while profiling and 76 °C during the separate live runs.

The full SM75 build passed the packet oracle, launch descriptions
(1,267,200 comparisons), live kernel facts (1,170 instances) and selector
goldens. The oracle also passed on SM86, SM89 and SM120a. The Windows
snapshot still needs confirmation with its release compiler.

#### Controlled kernel timings

K=5120. SwiGLU shows physical gate and up rows before pairing. Each row
combines eight widths, two cache states and both compiled schedules.
The T6 example uses eight K warps, the schedule seen in the trace.
For each cell take the fastest median of all 16 applicable stock A16
RMMA schedules and divide it by that candidate's median. This compares
both new schedules independently of which schedule the selector picks.

| Card | Projection | Samples ≥1.05× | Min / median vs A16 | T6 cold, previous → new (µs) | T6 fastest A16 (µs) |
|---|---|---:|---:|---:|---:|
| RTX 2060 | SwiGLU 34816 | 32/32 | 1.496× / 1.563× | 607.872 → 390.480 | 607.872 |
| RTX 2060 | Store 6144 | 32/32 | 1.248× / 1.338× | 122.752 → 90.048 | 116.176 |
| RTX 2070 SUPER | SwiGLU 34816 | 32/32 | 1.513× / 1.592× | 496.944 → 315.344 | 496.944 |
| RTX 2070 SUPER | Store 6144 | 32/32 | 1.298× / 1.392× | 102.400 → 72.192 | 98.128 |

The production probe used seed 25013 and 12 paired turns in CUDA graphs.
Order was shuffled then reversed for the next turn. Cold samples use a
separate cache scrub of at least 128 MiB. Warm samples pre-run the graph
and time two calls. Against A16, 128/128 at least 1.05×, minimum 1.248×, median 1.498×.
The lowest per-cell paired tenth percentile was 1.232×.
The earlier operand-only experiment used seed 24947 and ten turns.
For the same two schedules it recorded 128/128 at least 1.05×, minimum 1.254×, median 1.507×.
An additional schedule in the screening data was dropped.

W4A8 and R8 controls that need quantization include it. Considering
these controls as well as A16, T5..8 had 64/64 at least 1.05×, minimum 1.127×, median 1.252×.
T1..4 often favor A8, with a minimum ratio of 0.460×.
Prepacked R8 matrix-only results are separate. GGML MMQ, MMVQ and the
INT8 ring are outside this comparison. No claim about overall A8 route
selection or end-to-end throughput follows from these numbers.

#### Remaining Store sizes in the same trace

Fresh seed 25031, with the same 16 A16 controls and test protocol.

| Card | Projection | Samples ≥1.05× | Min / median vs A16 | T6 cold, previous → new (µs) | T6 fastest A16 (µs) |
|---|---|---:|---:|---:|---:|
| RTX 2060 | Store 10240 | 32/32 | 1.281× / 1.383× | 208.896 → 147.584 | 194.272 |
| RTX 2060 | Store 16384 | 32/32 | 1.293× / 1.395× | 326.368 → 230.896 | 305.088 |
| RTX 2060 | Store 17408 | 32/32 | 1.298× / 1.391× | 346.064 → 244.192 | 322.336 |
| RTX 2070 SUPER | Store 10240 | 32/32 | 1.317× / 1.411× | 156.080 → 112.032 | 151.504 |
| RTX 2070 SUPER | Store 16384 | 32/32 | 1.298× / 1.402× | 242.336 → 172.384 | 229.568 |
| RTX 2070 SUPER | Store 17408 | 32/32 | 1.308× / 1.395× | 258.560 → 182.912 | 245.472 |

These sizes yielded 192/192 at least 1.05×, minimum 1.281×, median 1.396×.
The comparison including A8 preparation cost yielded 96/192 at least 1.05×, minimum 0.467×, median 1.038×.

#### Selection, correctness and cost

* Compare all 2048 table entries, both deltas, all four lanes and eight
  operand slots to the existing conversion on the GPU. Match each full
  BF16 output byte for byte with the same prior schedule. Check sentinel
  regions, missing outputs and nonfinite values. Allow relative L2 up to
  2% only for alternative controls that can differ in arithmetic.
* An initial replacement changed 444 relative score arrays and 88
  selected routes in a 7104-query replay. The final implementation keeps
  the trained feature definition on the original instance and prices
  the new launch for execution. The same 32 Turing PCI IDs, 37 widths,
  three projections and two policies had zero changed score arrays and
  zero route changes. The feature hashes are explicitly aged pending
  new release races. The selector golden host test passed on SM75.
  Route analyzer and relative selector host tests passed for 75, 86,
  89 and 120a. Independent patches that change the same feature inputs
  must recompute the identity from the combined source.
* Four latency instances are added to each SM75 fact table. All 54 prior
  IQ1_S facts matched their originals. The isolated linked Linux objects
  used CUDA 13.4.92. A separate Windows build with CUDA 13.4.59 reproduced
  all the old rows and the same four new rows. Windows 13.4.92 was
  unavailable. The linked Linux SM75 image passed the live facts test.
* Store uses 105 registers and 9728 or 11776 shared bytes. SwiGLU uses
  155 or 128 registers and 11264 or 15360 shared bytes. All four report
  zero stack and local memory. No extra shared memory, scratch or input
  traffic is introduced. In the independent CUDA 13.2 probe, Store's
  F2F count fell from 192 to 64 and SwiGLU's from 384 to 64 per function.
  The eight-warp SwiGLU instance uses two additional registers in that
  build. The new instances increase the size of the SM75 binary.
### Overlap file-backed expert reads with the mapped stage copy

- **Regime and cost.** The Qwen4 35B A3B 8-stream graph with four file-backed
  layers on a 2080 Ti spends 3.95–6.53 ms per replay in 40 stage_copy_kernel
  launches (sm202). This includes waiting and PCIe transfers. A 2048×512
  IQ2_S and IQ3_XXS expert takes (82×8192 + 98×4096) bytes = 1048 KiB.
  With m misses and host and bus rates R and B, a full-batch publication
  costs m×s×(1/R+1/B). Publishing as each expert becomes readable changes
  the ideal bound to s×(1/R+1/B)+(m−1)×s/min(R,B). For R=22 GB/s and
  B=12 GB/s at 12 misses this permits 1.48×, before contention. CPU-pinned
  layers skip this wait and should show no overlap gain.
- **Frozen arms.** O is the actual copy kernel at 2206ee76a. C copies each
  plane in CTA stripes, removing a 64-bit divide and plane search per 16 B,
  still waiting for the entire call. D splits that work across four expert
  groups. Expect 0.94–1.08× versus O once bandwidth-bound. I starts each
  slot on its own ready word in issue order. Q consumes a completion-order
  index, G publishes two separate banks per expert, P assigns completed
  experts to four stripes. Each drains the ordinary done word before exit.
  Estimate 1.06–1.50× for I/Q/G/P with ≥8 file-backed misses on a warm
  page cache. At a single miss expect parity or a regression except for G.
- **Acceptance.** Compare all new arms to the faster measured prior path,
  require no byte or padding changes under changing and shuffled expert
  addresses, empty plans, odd planes, delayed readers, all per-call
  sequence values checked. Compare actual stage launch with the same
  planner and host thread count, both mirrored halves, ≥1.05× on multiple
  machines. Keep explicit host-pinned controls. Reject a host optimization
  masquerading as a kernel win. Test real serve with file offload and no
  file layers before any recommendation.
- **Scope check.** #1586 introduced the file fetch, #1758 bounded in-flight
  PCIe traffic, #2023–25 and #2035 changed planning and cache publication,
  #2040 consumes prestaged weights, #2117 merges CPU results. None of the
  checked paths streams ready pieces of a file-backed call to the GPU.

### File fetch split by independent expert banks or slot ranges

- **Regime.** Stage213's completion-order P variant won at 24 misses
  (1.12–1.50× for four machines) but loses at 1 on every board. At one
  1048 KiB miss, one reader issues both reads in series, then a 32-CTA
  device grid reads the entire slot. The other readers are idle. For four
  workers a range of 256 KiB exposes 4–5 independent reads with no traffic
  increase on the link. At 1, force the first publication to wait for
  ≈25% of the slot instead of 100%. At many misses this adds system calls.
- **Frozen arms.** Keep O and stage213 P/G as anchors. R uses the same
  stripes as P but publishes by fixed slot. V uses eight groups. Both
  should be 0.96–1.09× relative to P. B turns the two expert banks into
  independent reader tasks (1.05–1.28× vs O at 1). K, L and M partition
  each slot into aligned 128, 256 or 512 KiB tasks, each publishing a
  ticket once all its plane intersections are visible. N uses L's split
  with twice as many CTA groups. Relative to O, expect 1.10–1.40×
  at 1–4 misses and 1.06–1.45× at ≥12; require separate proof they
  improve the best prior member at high counts. Retain the ordinary P
  schedule or O away from the winning region.
- **Acceptance before measurement.** Same CPU byte oracle with altered
  slot set, poison padding, delayed first readers and empty plans. Require
  ≥1.05× on at least two machines over the faster relevant controls, both
  mirrored halves. Include low-reader and high-reader cases. Account for
  the page-cache setup, bounce limits and publication overhead. No claim
  for a cold disk or a real request from the shortlist alone.

### File-backed progressive copy in the production reader

- **Regime.** A mapped stage copy waits for an entire group of file
  reads before starting DMA. A single 1048 KiB miss on a warm cache
  leaves three of four readers idle. The law and first isolated results
  are recorded above. Compare the 256 KiB range pipeline in N
  with the original file path. Each resident range is first transferred
  to the existing bounce slot, then copied by up to eight CTA groups.
  The transfer size, per-layer stride, cache policy and plan stay fixed.
- **Prediction before production.** Expect 1.08–1.40× on file-backed
  layers with a warm page cache. Small (< 512 KiB) and queue-overflow
  cases take the prior protocol. Resident and CPU mailboxes stay separate.
  Host contention, cold storage and a low hit count can hide the gain.
  Require a bitwise mixed-plane check including split reads, fallback
  readers, empty calls and wraparound. Compare on several hosts, measure
  real models and reject losses against the original production path.
### BL. Compile IQ1 deltas into byte selectors for grouped gate/up

- **Regime.** Qwen4 35B A3B IQ1_S, H=2048 and F=512, plan 1×8.
  The original 3060 profile has 24 IQ1_S and eight IQ1_M relocated
  gate/up launches. At one stream they take 43.3 and 49.2 us per
  call. At eight streams they take 230 and 267 us. At 2048 columns
  a warp processes two 128-value steps for 16 gate rows and 16 up
  rows. Each lane decodes 2 × 4 × 8 groups of four trits. The
  minus/plus delta selects two sets of three values. A four-permute
  conversion consumes 256 permutes per thread. The codebook costs
  8192 B of shared storage and 2048 staged words per CTA.
- **Prediction before timing.** All six BF16 outputs use seven
  distinct byte values. Their shared selector structure should
  remove a source select and one permute per group, or two permutes
  at twice the staged table size. Test against the original,
  independent table staging, direct read-only codebook loads and
  early high-index alignment. The latter saves repeated variable
  shifts for IQ1_S. Predict 1.04–1.14× from reducing integer issue
  pressure, with a possible loss when the extra staged table limits
  occupancy. Direct read-only indices are expected to lose on larger
  K where shared reuse outlasts the initial staging cost.
- **Acceptance.** Compare complete grouped projections at T=1–32,
  random sparse and heavily reused experts, in-place and pointer
  table banks, including alternate widths and the best other legal
  plans. Verify every trit group, delta sign and operand position,
  CPU dot products and deterministic output bytes. Keep summation
  order, bias and activation semantics. Require model coverage and
  a gain over the best previous eligible implementation on more
  than one GPU. Do not select by GPU name or model identifier.

### BL.1. Remove selector masks and separate the shared-memory lane pair

- **Regime.** The first grouped trial improved IQ1_M by about 10% on
  three devices. Expanded selectors often lost for IQ1_S. The local
  SM89 SASS replaced 112 permutes with 80 extra LOP3 and 66 extra
  integer multiplies. Two adjacent lanes in a quad select different
  words of one grid entry. They were staged 2048 words apart, a
  guaranteed bank conflict. The byte-permute intrinsic also masks
  each nibble despite every selector here being below eight.
- **Prediction before timing.** Use paired words and an interleaved
  lane offset. Compare masked and direct PTX byte permutes on the
  same table. Try a seven-byte vocabulary with a shared sign bit on
  a compact stage. Try a second representation of each odd integer
  subscale as the difference of two exact FP32 values. Expect 1.08
  to 1.18× on both formats for the interleaved and raw control, at
  some risk from the table footprint. Repeat all byte, CPU, layout
  and residency comparisons from BL before drawing conclusions.

### BL.2. Retain the eight-way gate/up order with serial K chains

- **Regime.** The original 2206ee76a schedule sweep has a faster
  IQ1_S path at four warps over rows, with 64 rows per block, even
  where the serving policy selected eight K warps for 16 rows.
  At T=32 on 4060 Ti the original 64-row tile is 1.398× faster.
  Its warp walks 16 steps in K order. Switching schedules would alter
  accumulation and therefore does not meet the byte requirement.
- **Prediction before timing.** Give the same 64-row grid eight
  independent K chains per warp. Visit chain c in the order c,
  c+8, ... and immediately fold its result into the running total
  before starting the next. At H=2048 this performs two steps per
  chain. Each CTA now stages one IQ1 table for four times as many
  rows and removes a shared reduction of 7 × 16 × 8 × 2 floats
  and a barrier. Compare the original decoder, compact trit and
  paired selector representations. Also measure their direct
  four-row-warp order for explicit plans that already use it.
  Expect 1.12–1.4× against the serving schedule when several waves
  are active. Expect losses at T=1 on devices that exceed the grid
  in available SMs. A comparison with all original plans is essential.
- **Acceptance.** Each new variant must match every output byte
  of the original schedule whose chain order it implements. Verify
  partial last chains, both bank representations and all cache
  patterns before timing. A gain in one order cannot justify
  changing arithmetic to the other.

### One token per block for joined ranks in a full row of warps

Avoid division beyond two waves when the rank has at least 256 values and the joined result still fits in 512 threads. The smaller ranks had too much partial-warp overhead. Predict 6–12% on prompt lengths for 256 and 320, measure other ranks and tails. Require 5% mean on multiple generations. No claim for separate inject weights.

Measured against 4f786813b on generated inputs. All / 2.844 / 2.516 / 1.130× / 1014/1170 / 40 / 0.868× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). This only helps files that store the extra four rows in the Down projection on the unfused route. A rank-320 file with separate injection weights bypasses this operation. The initial 192-wide screen lost up to 12%, so short ranks retain the old cutoff. The standalone graph has no overlapping dependent.

### BL.3. Keep four IQ1 row-warp blocks in flight

- **Regime.** The 64-row one-token-tile schedule of grouped A16
  GateUp. For IQ1_S its compact selectors leave little of the
  expected improvement under the random relocated stream on the
  3090. For IQ1_M the paired variant can lose on that row tile.
- **Counted law.** With 128 threads, 65,536 registers and allocation
  rounded up to eight registers per thread, HJB on the relocated
  path takes 145 registers for IQ1_S and 175 for IQ1_M on sm_86/89,
  or 148 and 166 on sm_120a. That is three, two, three and three
  blocks. A 128-register ceiling allows four. A 168-register ceiling
  allows three. The 8 KiB table, even the 16 KiB paired table, fits
  four times in the shared-memory budget. The weight waits or the
  instruction issue rate may still dominate.
- **Prediction before timing.** Expect 1.03–1.20× over the compact
  representation when enough independent jobs are present and a
  longer dependency chain hides global loads. Expect losses at low
  width or with spills. Vary only the launch bound for the old,
  compact and paired decoders. In a separate trial move the odd
  subscale conversion off the integer conversion path. Compare
  directly with the old row tile and also the old K tile, with
  both job distributions. Reject a production bound that spills
  or changes the exact output of the schedule it replaces.

### BL.4. Grouped IQ1 gate/up measurements

- **Outcome.** Keep the compact selector on the 4×1 tile of 128
  threads and on IQ1_S with the 1×8 tile. IQ1_M on the 256-thread
  1×8 tile stages two adjacent selector words per entry, 16 KiB
  in place of 8 KiB. The plan, summation order and scale application
  are unchanged. Only tensor-MMA builds, GateUp and one sub-tile.
- **Method.** Against 2206ee76a, both builds with the same IQ1
  benchmark support. CUDA graph gate/up nodes of ninferno_moe_bench
  with 256 MiB cache flush, two passes of 12 timed samples per run,
  candidate, base, base, candidate. Average the two run medians.
  E=256, top-k=8, H=2048, F=512, IQ1_S with IQ2_XXS down and IQ1_M
  with IQ2_XS down, T=1,2,4,8,12,16,24,32. Freeze the fastest old
  A16 plan from --plans gate-up and run that plan unchanged. The
  stricter baseline is the fastest old stage across all 13 rows from
  gate-up, tiles and widths, including grouped A8. A8 has different
  arithmetic. All 1,040 plan digests matched across the four runs.
- **Measured.** Geometric means by GPU against the strict baseline
  (before to after, microseconds): 3090 91.59 to 81.96 (1.118×),
  4060 Ti 138.41 to 125.18 (1.106×), 4070 Ti Super 79.26 to
  71.35 (1.111×), 4090 48.73 to 45.52 (1.071×), 5070 Ti 77.36 to
  73.26 (1.056×). Overall 1.092×, 61 of 80 at least 1.05× and
  one tie. With equal precision and the old winner held fixed,
  1.121×, within BL.1's 1.08–1.18× estimate. Holding out the old
  process used to pick that plan also gives 1.121×. The complete
  synthetic Op measured 1.076×, with two slower cases on the 4090.
- **Limits.** The 1×8-only prototype reached 0.998× against all
  original rows on four GPUs. Serial K chains missed BL.2's
  prediction and additional CTA residency was uneven. Neither
  ships. A separate direct replay of rotating device banks and
  repeated experts at the original faster tile measured 1.121×
  plain and 1.093× relocated. The latter had three slower IQ1_S
  cases in 160, worst 0.955× at T=12 on a 3090. It measures the
  device pointer table and excludes transfers. This change does
  not repair a schedule that was already slower than another.
### Encode the NVFP4 packet scale through the FP32 E4M3 path

- **Regime.** Packed NVFP4 group scales on architectures below SM89. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/kv_cache/nvfp4_group16_codec.cuh at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** Every scale lies in [2^-9,448]. Reuse the exact E4M3 integer encoder
  on architectures where toolkit conversion goes through double and
  expand this nonnegative scale with a fixed exponent bias. Keep the
  midpoint comparisons and representable boundaries unchanged.
- **Prediction.** 0.73 to 0.92 of the original time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 774 target cases, median stage time moved from
  4.2927 to 3.9353 us. The geometric mean paired speedup was 1.091x.
  The confirmation ranged from 1.087x to 1.092x per GPU.
  766 cases cleared 1.05x, 0 lost and the weakest reached 1.014x.
  Both arms passed the independent reference and byte checks.

### CO. Reuse E4M3 as a low-exponent FP32, before multiplying NVFP4 levels
- **Regime.** A16 NVFP4 on native BF16 tensor instructions without an E4M3 converter.
  At production-linked H=2816 and 2048, the complete-tile CTA table is 1.059x over
  the full menu with one 0.94x loss. Revisit the original expense, the scale conversion.
- **Law.** Shift the seven magnitude bits up to bit 20. The result is a binary32 number
  with four exponent bits and three fraction bits, whose bias is now 127. Multiply by
  2^119 to obtain half the block scale, including the seven nonzero subnormals and both
  zero signs. For magnitude 127, select canonical NaN first. The first seven subnormals of
  the positive FP8 are FP32 subnormals while shifted, so the multiply must not flush inputs.
  An explicit mul.rn.f32 has gradual underflow. The result is exact and normal or zero.
- **Variants.** Test this conversion inside the loop and in a table. Compare the table,
  the full-tile route, and the simpler no-bias epilogue for a scalar or per-expert divisor.
  Keep raw digests for every ordered code pair and every scale, including both NaNs.
- **Prediction before implementation.** On real 2x2 Down, expect 1.04-1.10x from removing
  table construction and repeated shared reads, less if memory-bound or already distributed.
- **Acceptance.** Compare against original dispatch, the previous complete-tile table and
  the strongest legal plan, with exact raw equality by split and FP64 dot checks.
- **Measured.** RTX 3060 and RTX 3090, T = 1, 2, 4, 8, 12, 16, 24 and 32. The linked MoE
  benchmark replays the Down launch from a captured graph. Per device and case, take the
  mean of two process medians and compare with the fastest of 17 old rows including R8,
  widths, tiles and automatic selection. Rows can repeat schedules. Geometric means in us.
  - Gemma 4 NVFP4 layers 0 and 15, H=2816, F=704, 128 experts, top 8, real router, scales
    and banks with synthetic normalized activations. ABBA, 117.93 on the same plan, 111.23
    best old, 102.01 new (1.090x over best, 30/32 at least 1.05x, 0 slower).
  - Synthetic banks at H/F=2816/704 and 2048/512, BAAB. Same plan 90.92, best 85.53,
    new 80.17 (1.067x over best, 27/32 at least 1.05x, 1 slower).
    A 3090 T=1, F=704 synthetic run tied the old 2x2 at 17.41 us and lost to the old
    4x1 at 16.38 us. Both real layers at T=1 on that device tied the fastest old time.
  - Standalone paired A16 screen, repeated and spread routes, scalar and per-expert
    divisors, 1.100x over the best normalized split, 11/128 slower. The paired table
    alternative G reached 1.066x. The increment over the table was smaller than predicted.
    The unchanged split in the linked measurement is 1.156x on the replay.
- **Checks.** All 1088 linked output digests match by row in all four processes. The regression
  suite checks 90 cases against the CPU reference and compares output bytes to a two-subtile
  control. The standalone screen checks every scale and every ordered code pair.
- **Decision.** Keep the register conversion and shared expert divisor on full, direct,
  single-subtile 2x2 Down calls with native BF16 and software E4M3. Other launches retain
  their decoder. The speedup is for this stage. No throughput claim for a whole model.
### BF. Eight-slot R8 gate/up with a staged fragment-order IQ2_S grid

- **Regime.** The Qwen4 35B A3B UD-IQ2_XXS graph includes eight
  fragment-order IQ2_S gate/up calls per decode step. At H=2048 each
  activation costs 2304 bytes. Four activation rows and the staged 4 KiB
  table take 13312 bytes per CTA. The last four slots keep two sums per
  thread each in local memory, even when few experts receive that many
  tokens. A fixed full-warp reduction alone (AZ) leaves that cost intact.
- **Prediction before the first screen.** Move the tail into shared
  memory (0.94–1.14x against AZ). This lost on 2080 Ti with the
  smaller IQ2_XXS table when occupancy fell from six to four CTAs.
  With two near activation rows the alternatives were six shared
  slots (S, 0.91–1.17x) or all sums in registers (T, 0.91–1.12x).
  Compare both with 2206ee76a and AZ in the ordinary MoE build.
  Require byte equality at the same plan and at least 1.05x against the
  fastest existing gate/up across multiple GPUs.
- **Restriction after the screen.** Try T only on eight-slot calls
  with a staged fragment-order IQ2_S table and complete rows, one
  full warp per row. With H=2048 a CTA takes 8704 bytes. The two
  near activations and table stay in shared memory. The other six
  activations use the router's packed rows. Unroll all eight sums
  separately in the original order, including the fixed butterfly.
  Compare this restricted build again. Expect 1.10–1.20x against
  the faster control on the two devices with a staged table.
  The broader experiment left short calls and non-staged grids
  near parity on some devices. Keep those on the original schedule.
- **Relocation follow-up, before the measurement.** The Qwen4 graph
  on RTX 2080 Ti used eight relocated fragment gate/up launches at
  eight streams. An address table selects the expert's three planes,
  with the first row at offset zero. The same full-row geometry,
  packed router columns and slot count still apply. Instantiate the
  same two-near-row schedule with the relocated loader. Hold the
  table lookup, row stride, pointer lifetimes and synchronization
  fixed. Expect 1.02–1.28x on resident relocated experts. Transfers
  from mapped memory can mask the gain. Compare to the relocated
  kernel from the prior build, with the original contiguous path as
  a separate control. Check shuffled planes, mapped memory, staging,
  cache replacement and file fetches against contiguous results.

### BG. Thread-private sums on eight-slot IQ2 R8 gate/up

- **Regime.** Four full warps and one row per warp. On the Qwen4 35B
  A3B UD-IQ2_XXS graph at H=2048, F=512 most jobs have few tokens.
  The original kernel stages four activation rows but uses a dynamically
  indexed local array for the last four pairs of sums. A warp butterfly
  alone leaves that array in place.
- **Prediction before the first screen.** Stage the tail sums as
  [slot][set][row][thread] so each lane owns consecutive bank indices
  across a warp. A first version with four near activations predicted
  0.94–1.14x and reduced occupancy on the smaller shared configurations.
  With two near rows and six pairs of sums the prediction was 0.91–1.17x.
  Reject activation staging changes for short jobs.
- **Isolated test after the screen.** Eight-slot jobs only. The tail
  costs 6144 bytes. At H=2048 two packed activations cost 4608 bytes.
  Include any staged table, shared allocation granularity and driver
  reserve. Only use the specialization if shared memory accommodates
  eight CTAs, the capacity of 65536 registers at 128 threads and 64
  registers per thread. At 80 registers the bound is six CTAs. A
  companion using 12288 registers can reduce those bounds to six and
  five. Eight is a shared capacity requirement, not a residency claim.
  Check actual code generation and active blocks for each codec.
  H=2304 and H=2560 straddle the shared boundary on a 100 KiB SM
  without a staged table. H=1536 and H=1792 straddle the full-warp
  boundary. Compare the selected path with both 2206ee76a and the
  previous fixed butterfly across the measured menu and in the full
  graph. Expect 0.97–1.14x against the faster control. Require exact
  same-plan bytes and at least 1.05x on multiple devices.
- **Dispatch hypothesis before the held-out check.** Enough resident
  blocks alone did not predict a gain. At H=2048, F=512 the same
  eight-slot path beat the faster control by 9.8–12.0% on RTX 5070 Ti
  and only 0.5–1.1% on RTX 4090 across the two measured banks in the
  operator sweep. Reuse the existing SwiGLU bandwidth boundary from
  generic_gemm_launch.cuh for two sets of rows and staged activations.
  It is an independent prior for the crossover between a streamed
  kernel and a latency-sensitive one. Keep the shared capacity check
  as a second condition. No threshold was fitted to these timings.
  Check the unchanged rule on RTX 3060, absent from the operator sweep.
  Expect 1.03–1.15x against the faster control in the active range.
  The known risks are compiler register shifts and expert congestion.
- **Restriction after the operator sweep.** IQ2_S in published order at
  H=1792, F=256 lost to the fixed butterfly across four widths on RTX
  3090 despite higher occupancy. Keep only the parity-coded IQ2_XS
  layout with the full grid in L1. It used 64 registers instead of
  79 and removed 32 bytes per thread of local memory in the R8 build
  on RTX 3060 and RTX 3090. Across the two devices, H/F=1792/256,
  2048/512 and 2304/768, T=5,8,16,32 and 256 experts, top 8, 23 of 24
  cases beat every measured prior GateUp by at least 5% in both halves
  of the O AZ S S AZ O sweep. AZ was the previous fixed butterfly.
  The broader build measured 1.093x on RTX 3060 and 1.078x on RTX 3090.
  These numbers apply to the gate-up sweep only. Check the restricted
  build against the full measured operator menu. Expect 1.04–1.12x on
  enabled calls. The inactive path is unchanged from the base tree.
## Share the Q3_K head's activation conversion and decode centred scales in one permutation

The Qwen3.8 27B UD-IQ2_XXS DFlash2 trace on SM75 spends 1.720 ms
on the 248320 by 5120 Store, 1.003 ms on 163840 by 5120 and
0.130 ms on 17408 by 5120 at six tokens. The existing head
uses one M warp, four K warps, one token tile and delayed unpack.
These measurements concern the generic RMMA, separate from the
Volta HMMA head previously noted here.

Each row tile converts an identical BF16 activation tile to FP16 on
Turing. Compare a single graph-local FP16 conversion, including its
time and workspace, against conversion in every CTA. Independently,
extract centred six-bit scales by putting one byte into a unit-spaced
FP32 mantissa and subtracting the base plus 32. Compare assembling
each signed three-bit operand directly with two four-entry tables
against the existing byte conversion. A further control pre-shifts
the mask into the same byte position during unpack. None may change
operand bits, the K partition, the order of sums or the output.

Predict a joint gain of at least five percent at the long Store
shapes over the fastest A16 schedule on Turing, and test the scale and
operand changes independently on native BF16. Check both latency and
plain variants where compiled. Include full R8 and W4A8 quantization
costs separately. Reject changes with no safe representation for the
workspace, architecture-specific arithmetic drift or regressions on
the smaller Store. Count combined pieces as one change unless they
independently clear the requirements in disjoint production kernels.

## Coalesce the Q3_K high mask and codes within the MMA row quad

At T6 the dedicated BF16-to-half prepass only yielded 1.047x cold
against the fastest A16 on one card at 248320 rows. The simpler
scale and code changes alone were near noise. Avoid the prepass.

Each lane currently reads two 4-byte words 16 bytes apart, both
for the Q3_K high mask and the low codes. A four-lane group thus
requests each 32-byte sector in two separate instructions. Load
aligned 8-byte chunks in lane order 0, 2, 1, 3. Exchange one word
between adjacent lanes at unpack so every lane sees exactly its
original word pair in its original order. Independently let the
four lanes fetch the three distinct words of scale metadata, with
one repeated word and no read outside the 12-byte header. Broadcast
them on demand at unpack. Keep the final half scale load, the
existing raw prefetch, activation format and MMA order untouched.

Expect an improvement of at least five percent on long streamed
Store projections if fewer scattered memory requests outweigh
extra shuffles. Compare coalescing the codes and high masks together
and separately, metadata distribution alone and their combination.
Check all valid and masked rows, all input lengths and both cache
states. Require unchanged output bits and no additional workspace.

## Walk complete Q3_K row tiles by half-superblock

A compiler check of the quad exchange inside the general look-ahead
kernel reduced 72 global loads to 48 but added 48 bytes of spill
space on SM75. Test the same exchange in a compact complete-tile
body. Use the already selected 4- or 8-warp Store split when K is a
whole multiple of 128 times that warp count and rows form whole
16-row tiles. With an even number of K warps the low or high half
of every 256-value block is invariant for a warp. Maintain metadata
and activation indices directly, eliminate the general tail and
segment machinery before the epilogue and test aliasing inactive
input lanes to the last active column. Compare single-step and
overlapped reads. Keep all operands and reductions unchanged.

Expect a five percent gain on the large Store shapes if exposing
these invariants removes the spills and scattered sectors. Test
against both eager and delayed original launches and reject a
consumer with extra scratch or a different result.

## Share one activation step across two Q3_K row fragments without changing the reduction split

The generic menu's two-row Q3_K Store uses four M warps and one
K warp. To retain an already selected four- or eight-way K split,
instead let one M warp compute two independent m16 results at the
same K position. Reuse each activation load and, on Turing, the
saturating conversion across both fragments. The input need not be
packed. A full CTA writes 32 rows, preserving every K assignment.

Predict a measurable gain at 17408, 163840 and 248320 rows over
the one-row implementation when memory issue is limiting. Compare
against all registered schedules, the compact one-row kernel and
an unmodified generic two-row body at the same K split. Check the
four-way and eight-way sums separately. Reject spills that erase
the gain, and keep incomplete row tiles on the previous path.

## Saturate a pair of finite BF16 overflows after exact Turing conversion

Both the Store head on Q3_K and the Turing A16 input helpers clamp
BF16 to the finite half range before each conversion. The largest
finite BF16 magnitude below that limit is 65280 (0x477f). The next
is 65536 (0x4780), which rounds to infinity in binary16. Infinity and
NaN start at BF16 magnitude 0x7f80. In a pair of 16-bit integers,
the magnitude plus 0x3880 sets the high bit for every overflow and
the magnitude plus 0x0080 for every nonfinite input. No lane carries.
Their XOR therefore marks exactly the finite overflows. Convert
normally and subtract one only from each marked unsigned output
word. From either 0x7c00 or 0xfc00 this yields the nearest signed
finite half and never borrows into the neighbor.

Compare to the original saturation independently of the Q3_K scale
or table experiments. Use all 65536 input bit patterns on both
sides of a pair and independent mixed neighbors, including NaNs
and signed zeros. Check full Store outputs, memory and the fastest
original schedule. Predict at least a five percent gain on SM75
without a separate prepass or scratch. Test more formats only
after the target kernel clears the comparison. Keep native BF16
and Volta paths unchanged.

### Measured outcome on complete Turing Store tiles

The private half-conversion prepass and table combination missed the
five percent gate in five of eight measurements. The paired clamp
missed all four. Keep neither. A compact complete-tile, one-fragment
body won against A16 but missed three of 48 comparisons including R8
and W4A8. Sharing each converted activation and the pipelined sector
reads over two m16 results was the stronger four-way alternative.

The final separate probe ran T1 through T8 at 17408, 163840 and 248320
rows by 5120, both cache states, eight paired turns per cell, RTX 2060,
2060 SUPER and 2070 SUPER. Against the fastest median of all 22
nonclustered RMMA controls it won by at least five percent in 144/144
cells, minimum 1.243x, median 1.434x. Including W4A8 with conversion
and inline R8 where available the minimum was 1.063x. The complete BF16
output matched the original delayed four-way path in every measured
case and 20 small-tile checks per board. These are isolated projection
measurements on the Qwen3.8 27B UD-IQ2_XXS DFlash2 shapes. The earlier
paired screen reached five percent in only 2/28 cells on seven later
cards, so only SM75 is enabled. No new schedule, workspace or fit.

## Measured Qwen3.8 27B UD-IQ2_XXS with DFlash2

With five draft tokens, a one-stream replay uses T6 at the three
affected Q3_K Stores. The RTX 2080 Ti ran the built executables in
BAAB order against 2206ee76a. The candidate code tree was
`49e2ce28d9c0a60b6583b9a475eba2411fa2bd0a`, the base tree
`08552c64c1b8726febe5697797769ae1993eda48`. Startup timing was off.
Each timing below takes the median of two per-run CUPTI node medians.
Both pairs improved independently.

| Rows by K | Old µs | Paired µs | Ratio | First / second pair |
| --- | ---: | ---: | ---: | ---: |
| 17408 by 5120 | 129.593 | 99.808 | 1.2984× | 1.2954 / 1.3015 |
| 163840 by 5120 | 1000.556 | 741.219 | 1.3499× | 1.3459 / 1.3539 |
| 248320 by 5120 | 1716.247 | 1184.413 | 1.4490× | 1.4467 / 1.4514 |
| Sum of node medians | 2846.396 | 2025.440 | 1.4053× | |

At one stream all four traces have a dominant graph with 20 replays
of 752 nodes. Exactly three signatures change. The original delayed
four-way kernel becomes the paired variant with half the row CTAs.
The multiset of all other kernel names, grids, blocks and invocation
counts matches. The graph span changed from 51.669 to 50.830 ms.
The two- and four-stream graphs have 24 replays of 1382 and 1582
nodes, respectively. Neither graph takes the new path. Both main
signatures are unchanged. Some secondary groups differ and are
excluded. Accepted and drafted counts match at every stream count.

The independent live BAAB sequence reproduced both prompt output
hashes, input and generated token counts, steps and speculative
counters. One-stream wall time was 51.8765 → 50.9790 ms (1.0176×).
Two streams measured 68.1160 → 68.0970 ms and four 91.0560 → 91.0370 ms.
Peak temperature was 73 °C in profiling and 74 °C in live checks.
The five-percent test applies to the kernel only.

## FP32 row multipliers on the registered FP8 kernels

- Regime: `fp8_e4m3fn_row_f32` at the registered FP8 shapes, linear, linear_add, linear_swiglu and the fused attention and GDN inputs, every width, all boards. NVIDIA's `Qwen3.8-27B-NVFP4` stores its attention and GDN projections this way.
- Weight: 60 % of the busy time of a 16K prompt of that model on an RTX 5090 (rmma of `Fp8RowF32Decoder`: 44.3 % store, 15.6 % add).
- Law: the generic register MMA multiplies BF16 activations, 209.5 TFLOP/s on that board, and the FP8 A8 kernels of the same shapes E4M3 ones, 838. Neither depends on the word of the multiplier, which enters once a row, behind the K loop. Measured before the change at 1,024 tokens: `[14336,5120]` 770 us against 231 with BF16 multipliers, `[5120,6144]` 371 against 94.
- Variant: the scale's type is a template parameter of the six FP8 kernels, BF16 or FP32. The launchers pick it from the weight.
- Prediction (frozen 2026-12-29): FP32 multipliers run in the time of BF16 ones, within 3 %, at every width. A 16K prompt of the model goes from 6.6K to 12.5K to 13.5K tokens a second on an RTX 5090. The RTX 3090 has no E4M3 MMA: only the choice among its BF16 kernels changes there.
- Prototype: `ninferno_linear_bench --qtype fp8r32 --policy a8` at the two shapes.
- Cost: a second instance of each FP8 kernel in the binary.
- Acceptance / refutation (frozen): at least 10K tokens a second at 16K; refuted below 8.5K. The kernels of BF16 multipliers within 1 % of themselves before. No served group of 1, 4 or 8 requests more than 1 % slower. The mean KLD of a prompt against `--activations exact` at most a quarter higher than before.
- A/B (29.12, `ninferno_linear_bench`, automatic starts of the model in ABBA on an RTX 5090 and an RTX 4090): FP32 multipliers run in the time of BF16 ones on the RTX 5090. The 16K prompt went from 6.6K to 11.4K tokens a second: accepted, and below the 12.5K predicted, because nine layers hold both words and stay on the generic path, 12 % of the busy time. The kernels of BF16 multipliers kept their machine code. Mean KLD of a prompt: +3 % on the RTX 5090; on the RTX 4090 0.00103 -> 0.00221, which fails the bound of a quarter (decision 284 says why it is kept). Not predicted: the generic path is the faster one on an RTX 3090, and on an RTX 4090 at 2 to 16 tokens, so both keep it there. One served group failed the 1 % bound, code at one request on the RTX 4090, -4.2 %: a round takes the same time and the 14 texts are other ones; 98 new texts gave -0.2 % with a standard error of 0.6.
- Decision: decisions.md 284.

## One scale word for a fused parent of row-scaled FP8

- Regime: the fused attention and GDN inputs of a layer whose row-scaled FP8 matrices hold BF16 multipliers in one object and FP32 ones in another. Nine of the 64 layers of NVIDIA's `Qwen3.8-27B-NVFP4` are stored so, since the converter keeps a multiplier in BF16 where its value is one.
- Weight: 12 % of the busy time of a 16K prompt of that model on an RTX 5090: 19 calls of the generic register MMA a chunk of 1,024 tokens (10 of `Fp8RowF32Decoder`, 668 us each, and 9 of `Fp8Decoder`, 529 us).
- Law: each such layer takes 2 to 4 generic calls with BF16 activations. As one parent it takes one call of the fused FP8 kernel, 229 us (`[14336,5120]`) or 252 us (`[16384,5120]`) at 1,024 tokens. That leaves 2.2 ms of 11.4 ms a chunk.
- Variant: the load lays the objects of such a layer into one parent on the device with FP32 multipliers. A BF16 word is the upper half of the FP32 word of the same value. The artifact is not changed and not converted again.
- Prediction (frozen 2026-12-29, before the code): prompts of 1.3K, 8K and 32K tokens gain 8 to 11 % on an RTX 5090 and 3.5 to 4.5 % on an RTX 4090. A round gets 0.5 to 1 % shorter at one request, 1 to 2 % at four and 2 to 3 % at eight on the RTX 5090, 0 to 1 % on the RTX 4090. The mean KLD of a prompt against `--activations exact` rises by 0 to 3 % on the RTX 5090 and by 3 to 8 % on the RTX 4090, as these layers take E4M3 activations like the other 55.
- Cost: under 1 MiB of device memory, and one small read an object at load.
- Acceptance / refutation (frozen): at least 3 % on each of the three prompts on the RTX 5090, else it is not finished. No group of 1, 4 or 8 requests with rounds more than 1 % longer. KLD of a prompt at most 10 % higher than before on either board.
- A/B (29.12, one artifact, automatic starts in ABBA): prompts of 1.3K, 8K and 32K tokens +7.8, +8.7 and +7.2 % on an RTX 5090 and +3.3, +3.5 and +3.3 % on an RTX 4090: accepted, at the lower edge of the prediction or just below it. A round 0.6, 0.6 and 0.5 % shorter at 1, 4 and 8 requests on the RTX 5090 (less than predicted at 4 and 8), 0.6, 0.0 and 0.2 % on the RTX 4090. One kind of one cell broke the bound of 1 %: mathematics at four requests on the RTX 4090, rounds 1.1 % longer. KLD of a prompt +1.5 % and +0.7 %.
- Decision: decisions.md 292.

## Row-scaled FP8 at any N and K on the E4M3 tile

- Regime: `fp8_e4m3fn_row_f32` and `row_bf16` at shapes no FP8 kernel is registered for, a prompt's calls from 17 tokens. NVIDIA's `Qwen3.6-35B-A3B-NVFP4` stores its attention and GDN projections this way: `[12288,2048]`, `[9216,2048]`, `[2048,4096]`.
- Weight: 39 to 54 % of a prompt's kernel time of that model on an RTX 5090, 33 to 44 % on an RTX 4090 (520 to 20,600 tokens).
- Law: the register MMA multiplies BF16 activations, at most 226 TFLOP/s on an RTX 5090 and 174 on an RTX 4090, and reached 0.69 to 0.75 and 0.49 to 0.58 of that. The registered FP8 kernels multiply E4M3 ones at 670 to 725 and 172 to 294.
- Variant: `fp8_a8_tma_mma_kernel` with K at run time, any first row and the generic epilogue; tiles of 128 x 256, 128 x 128, 64 x 64 and 32 x 128 (tokens x rows).
- Prediction (frozen 2026-12-31): `[12288,2048]` at 4,096 tokens 330 us on the RTX 5090, 780 on the 5070 Ti, 800 on the 4090, 1,550 on the 4070 Ti SUPER; `[2048,4096]` 135 on the 5090, 310 on the 4090. First token on the RTX 5090 -30 % at 500 tokens, -38 at 2K, -39 at 8K, -36 at 24K. Mean KLD from the exact mode at most +0.0005 on sm_120 and +0.0010 on Ada.
- Acceptance / refutation (frozen, the KLD limit changed once, see the decision): KLD at most 10 % above master's, top-1 at most 0.2 points lower, decode within 0.5 %.
- A/B: 332, 663, 806 and 1,508 us; 141 and 278. First token -22, -38, -40, -34 %. KLD +0.0007 on the RTX 5090 (+3.4 %), accepted; +0.0028 on the RTX 4090 (+56 %, top-1 -0.84 points), refuted there: Ada keeps 16-bit activations. Not predicted: 12 CTAs without a seat cost a 32-token call a second turn on 66 SMs, which the 32 x 128 tile was added for.
- Decision: decisions.md 335.

## Consume projected BF16 logits in the short sigmoid planner

- **Reach.** The exact NemoChonk path has 28 expert calls at
  E512 K10. Through T12 the assignments fit the short planner.
  The BF16 scores from shortcut_routed are already rounded.
  With no R8 input to pack, a separate projected router only
  writes an FP32 row for the next launch to read.
- **Forecast.** Remove a launch and 4 KiB of scratch traffic per
  token. Expect 10 to 30 percent on T1 to T8, less through T12.
  Compare widening directly, staging FP32, and spreading the
  sigmoid work across the CTA. Keep the rank fallback, pick
  order, weights, job ordering and ticket clearing byte exact.
- **Screen.** A 512-thread score pass in existing shared memory
  gained 38.72 percent at T1 to T4 but lost 13.23 percent at
  T5 to T16. Use it through four scores per thread. Beyond
  that, widen BF16 inside each selecting warp.
- **Confirmation.** On real block 12 and 37 bias tensors with
  generated BF16 logits, six GPUs from RTX 2080 Ti to RTX 5080,
  E512 K10 T1 to T12 gained 21.73 percent at the median across
  144 cases. The least gain was 13.07 percent. The 48 T1 to T4
  cases gained 17.62 percent over direct widening alone. All
  output and guard words matched. A separate ProjectedRow keeps
  the BF16 pointer out of the scratch arguments of the other
  routes. Their Windows device text matched the base across
  four targets. These timings exclude the projection, experts
  and possible overlap with other streams.

### Stage softmax exponents before the short expert plan

- **Reach.** Qwen3.8 Flash-Next, E512 K10, 48 generic MoE calls
  at T1 to T8. The 256-thread short-plan CTA leaves a selecting
  warp to evaluate 16 exponentials per lane.
- **Prediction.** Split only the maximum reduction and exponentials
  across the available warps. Keep all sums in the original order.
  Expect 8 to 25 percent through T4, less through T8. Require exact
  ids, weights, packed slots, job lists and ticket clearing.
- **Screen.** On RTX 3090 and 4080 SUPER no eight-warp rows gained
  5 percent in 72 tests. The generic builds used 120 to 122 registers
  instead of 90. On a 5080 all 36 rows cleared 5 percent, at 64
  instead of 75 registers. Bounding the local rank queue lost on
  concentrated inputs. Two scoring warps per token gained
  7.69 percent on real gate matrices on the 5070 Ti, 5080
  and 5090. Automatic groups of eight, four, two or one gained
  13.07 percent in the same comparison.
- **Decision.** Use automatic groups in full SM12x builds. With a
  fresh activation seed and the proposed launcher, E512 K10 gained
  12.52 percent at the median across 48 selections and
  6.00 percent with the SIMT gate projection included.
  The two public gate matrices are from blocks 2 and 35. Activations
  are generated. All GPU words matched. The four added kernels
  total 158,464 device-text bytes on 120a.

## Router scores that come ready

- Regime: a mixture whose gate reads another input than its experts and is multiplied before the MoE Op: Mistral 5 Nano (512 experts, top-10, a latent of 768), every width.
- Weight: a `memset`, a 2D copy and an identity matrix multiplied, in each of the 28 MoE layers of a token.
- Law: a layer has two launches less, about 1 us each, and the router's kernel reads 512 values a token in place of a matrix.
- Variant: `projected_router_kernel` (moe_router_simt.cu) widens the BF16 scores to FP32 and quantizes the experts' input where a stage reads eight bits. A template flag, two instances.
- Prediction (frozen 2026-12-31, before the served runs): 83 to 97 us of a step on an RTX 5090, 2.4 to 2.7 %.
- Acceptance / refutation (frozen): the same texts and at least 0.5 % of a decode step; the kernels of a mixture of 256 experts, top-8, the same to the byte.
- A/B (three servers a side, turned order): -5.0 % on the start without flags, -4.2 % with `--expert-offload auto`. Twice the forecast: the two nodes also kept the next kernels from an early launch.
- Decision: decisions.md 350.

## Fit the serial Q8 Up grid on smaller devices

- Regime. Exact BF16 MMA, Q8 HC Up, four streams at H2048 and rank 256.
  The current short-tile dispatcher introduced in #2409 keeps stock Up
  below 64 SMs at H2048 even when more than one CTA can reside on an SM. Keep
  widths up to four and early launches outside this experiment.
- Count. There are 512 warps of four channels at H2048. Four warps per
  CTA give a grid of 128, eight give 64. One CTA per SM is a sufficient
  condition, not the occupancy limit. A four-warp tile using 101 or
  135 registers per thread can admit several CTAs on 65,536 registers.
  The 8-column tile stages 8,704 activation bytes plus 768 bytes per
  warp. The 16-column tile doubles that allocation. Two submitted
  eight-warp blocks can also fit one SM for the shorter tile. Packet
  loads remove repeated scale reads at both widths. More concurrent
  work can still lose from tails, register pressure or repeated staging.
- Screen existing kernels on widths 5–16, rotating and repeated weight
  addresses. Compare 4, 8 and 16 warps with stock and extra MMA controls.
  Predict 1.08–1.35× for a fitting packet over stock, with 4 warps the
  better candidate at the high register count. No benefit presumed from
  a 16-warp tile. A new dispatch must demonstrate at least 1.05× over
  the fastest existing control per affected width band as a geometric
  mean on two or more GPU classes in a fresh run, a positive paired
  Down/Up result, and identical bytes. Record all losses and the
  observed register, shared-memory and residency limits.

The screen picked four warps when the eight-warp grid already exceeds
the SM count. At that point the one-block-per-SM argument for eight
warps no longer applies. Keep the four-warp grid of the fallback, so
the change there is how Q8 is read and staged. Keep existing one-wave
choices. Confirm the rule on fresh inputs and check H1536 through H4608
as well as the unchanged boundary cases.

The first confirmation beat the band targets but did not clear the
per-width reversal check in decision 368. On the 60-SM device at 9–11
columns with repeated weights the chain ratios were 0.963, 0.969 and
0.994. The screen showed the same losses. Keep that failed result.
For a separate confirmation, keep stock when less than half of the
second eight-column packet is live on the newly covered grids only.
Do not change existing single-block-per-SM choices. Retest all 12
widths including the discarded ones with a fresh seed. Require the
same floors for each retained band, and no repeated chain reversal
on either cache regime in the newly selected widths.

On fresh Qwen4 35B UD-IQ3_XXS tensor replays, the retained 5–8 and
12–16 bands cleared 1.05× on each board. Equal-weight geometric means
over both bands and cache regimes, relative to the fastest non-packet
control per cell, were 1.483× on RTX 3060, 1.327× on RTX 3060 Ti,
1.207× on RTX 4060 Ti and 1.228× on RTX 4070 Ti. The paired Down and
Up graph improved 1.105–1.328× over stock. Six of 72 isolated cells
missed five percent. None lost time in the final run. All 16 widths
passed the paired graph byte and dispatch checks on all four boards.
These are kernel and graph measurements with synthetic activations.

- **Measured in the engine.** RTX 3060, `exact`, a whole mix, us: 32.8 to 29.0 at 8 columns, 45.9 to
  41.2 at 16. Served with offloaded experts: +0.7 % at two chats, +0.4 % at four.
- **Decision.** Kept at 5 to 8 and 12 to 16 columns: [382](decisions/382.md).

## Pipeline the Q8 packets across a dependent hyper-connection mix

- Regime. Exact Q8, four streams, rank 256, native BF16 tensor cores,
  5–16 columns on the dependent path. The current kernel preloads and
  decodes weights before the wait. The serial packet kernel blocks
  before its first scale or code load, forfeiting that overlap.
- Count. Each lane needs 2 rows × 8 blocks × 2 words = 32 code words
  and two 16-byte scale vectors. Their addresses depend only on immutable
  weights and hidden width. Issue both before waiting. Keep the 32 packed
  words live instead of 64 expanded ones. Convert immediately before use
  and share each group between both column tiles. This saves one shared
  load for each pair of activation halves. The activation, residual and
  normalization reads must still wait. Test whether the extra registers
  cost more than the overlap buys.
- Predict 1.08–1.25× over stock Up for 9–16 columns, 1.03–1.12× in
  the paired chain. Less room expected at 5–8 columns. Screen four and
  eight warps against stock and the unmodified packet with dependent
  launch enabled in every arm. Require on a fresh run a geometric mean
  of at least 1.05× over the shipping Up and a positive paired chain per
  admitted band on two or more boards. Require byte identity, a scalar
  check and an audit of every pre-wait read. Report all bands and losses.


The first chain on RTX 5070 Ti and 5080 gained 12–13% at 9–16
columns over stock, but isolated Up only gained 2–3% against the
fastest alternate control on those widths. Do not select it there.
At 5–8 columns eight warps gained 15–17% over the strongest isolated
control and 14–19% in the pair over stock. Confirm the latter band
on a fresh seed, including an eight-warp stock control in the chain.
Select only when the eight-warp grid fits one block per SM and the
four-warp grid does not. Keep the rest on their previous dispatch.

On the wider 170-SM device at 5–8 columns, the eight-warp launch
also improved isolated Up against the fastest prior control by 15%
and the pair by 10% against the alternate eight-warp MMA tile. A
four-warp packet was competitive on its own but lost this advantage
in the chain. Retest eight warps wherever the eight-warp grid fits
one CTA per SM, keeping the 5–8 band only. No changes to the serial
width and occupancy policy. Check the revised decision in the product
graph, the object-code pre-wait audit and an independent timing run.

In the independent run (seed 658553) the fastest existing Up control
per width and cache mode took 9.229, 4.594 and 3.737 us on RTX 5070 Ti,
5080 and 5090. The proposed Up took 8.034, 3.911 and 3.225 us. The
geometric means of the ratios were 1.149×, 1.175× and 1.159× at 5–8
columns. The paired 83-mix graphs improved 1.054×, 1.105× and 1.111×
over the faster of stock and eight-warp MMA. The original prediction
at 9–16 did not survive the stronger baseline. All graph bytes and
sampled oracles passed, including the 36-SM device kept on stock.
The Linux pre-wait audit found no undeclared loads in 116 kernels.

## Grouped A16 IQ3 GateUp with an incomplete K slab

- **Regime.** Streaming 1×8 split-K, one sub-tile with 16 complete rows and
  at most eight tokens per expert job, native BF16. At K=2304 or 2816 the
  grouped path falls back to generic MMA for IQ3_S and both IQ3_XXS layouts.
- **Law.** A warp consumes 128 K values, eight warps advance by 1024. At
  K=2304 two warps have a third step and six finish after two. At K=2816
  six have a third step and two finish after two. A 256-value IQ3 block
  always supplies two complete steps. Reuse the single-step loop and the
  distributed reduction. No masked loads or change to split-K summation.
  Keep the original launches where a paired slab already fits.
- **Prediction (before timing).** The same partial-sum traffic and three
  successive steps on the critical warps leave less room than K=2048 with
  paired loads. Expect 1.08–1.28× over generic GateUp at K=2304 and 2816.
- **Acceptance.** For each primary K and weight layout, at least 1.05×
  geometric mean of paired median speedups on two or more GPUs across
  spread T=1,2,3,4,6,8,12,16,24,32. Require identical BF16 bytes, sample
  a scalar reference and check relocation, concentrated routing, other
  legal remainders and unchanged complete-slab controls. Report losses.
- **A/B.** Compare the selected production launcher with the schedule-0 generic A16
  GateUp of 9d6fd6d7e. Pinned UD-IQ3_XXS tensors include Gemma 4 26B
  block 29 (IQ3_S K=2816 F=704, GeGLU-tanh) and Inkling 2 Mini block 9
  (IQ3_XXS K=2304 F=1152, Situ) in both IQ3_XXS layouts. BF16 inputs
  and assignments are synthetic. At each primary T take the median
  paired ratio of 11 alternating ABBA/BAAB CUDA Graph event samples,
  then the geometric mean across T. Times are geometric means of the
  individual medians. These rows use direct planes and spread routing.

  | GPU | Weights | Stock µs | Single step µs | Speedup | Min |
  |---|---|---:|---:|---:|---:|
  | RTX 3090 | Gemma 4 IQ3_S | 130.43 | 85.04 | 1.534× | 1.493× |
  | RTX 3090 | Inkling fragment | 177.23 | 106.53 | 1.664× | 1.570× |
  | RTX 3090 | Inkling natural | 186.58 | 111.09 | 1.679× | 1.598× |
  | RTX 5060 Ti | Gemma 4 IQ3_S | 196.58 | 136.23 | 1.443× | 1.405× |
  | RTX 5060 Ti | Inkling fragment | 299.22 | 180.65 | 1.656× | 1.586× |
  | RTX 5060 Ti | Inkling natural | 313.28 | 184.87 | 1.695× | 1.587× |
  | RTX 4080 SUPER | Gemma 4 IQ3_S | 106.43 | 79.91 | 1.332× | 1.284× |
  | RTX 4080 SUPER | Inkling fragment | 140.91 | 104.70 | 1.346× | 1.296× |
  | RTX 4080 SUPER | Inkling natural | 149.52 | 107.30 | 1.394× | 1.367× |

  5,076 full-output byte checks passed, with sampled scalar oracles.
  Both primary widths exceeded the 1.08–1.28× forecast on all three GPUs.
  All 1080 partial-K confirmation cells exceeded 1.05× (minimum 1.152×).
  The 30 unchanged launches per GPU serve as noise controls.
  Synthetic checks also cover every 256-wide remainder from K=1024
  to 4352 on 16-row tiles. No change to plan selection or A8. The
  timings cover one A16 stage only. On 360 additional real-bank cases,
  the minimum against the faster of stock 8 and 32 slots was 1.157×.
### Exact IQ4_NL grouped Down over two 32-value blocks at a time

- Regime. A16 Down in the narrow invariant route. One eight-slot job,
  complete 16-row tiles, four or eight K warps, the IQ4_NL planes of
  32 weights per FP16 scale. Public UD-IQ3_XXS files have this format
  at Gemma 4 F=704 H=2816, Inkling 2 F=1152 H=2304 and Nemotron 3.5
  F=1856 H=2688. Keep R8, MMQ, wide calls and non-native BF16 unchanged.
- Counts. At F=704 and 1856 the bank has 22 and 58 blocks per row.
  Both end with 64 values. The general decoder takes load_blocks for
  every 128-value step because the row is two blocks off a multiple of
  four. Two aligned 32-bit loads can fetch the four scales of each
  complete step instead of four 16-bit reads, and the final two blocks
  need only one such load. Preserve the final group's original ordered
  FP32 sum. No warp has more than two steps at the measured shapes.
- The existing nonlinear codebook computes two BF16 pairs from a
  quartet of indices using nine byte-permute instructions plus masks.
  A 256-entry shared table indexed by two adjacent nibbles returns
  a BF16 pair directly. It costs a 1 KiB table, one barrier and two
  shared reads per quartet in place of the permutes. Test that cost
  against a simple register-decoded short loop, not just against the
  generic implementation. Keep the original weight and activation
  layouts, ordered split-K reduction, bias, PDL and BF16 conversion.
- Prediction before timing. A 1.10 to 1.35 times speedup at F=704
  and F=1856 with rotating banks. F=1152 has no tail, so 1.03 to 1.15
  times is more likely there. The shared table can lose on tiny
  jobs if the startup and bank conflicts outweigh the permutes.
  Reject any changed output byte. Require at least 5% against the
  best applicable exact schedule on multiple device generations and
  no repeatable losses over 2%. Check relocated and contiguous inputs,
  bias, tail jobs, synthetic shapes, an independent scalar reference,
  and real expert weights before proposing a production change.
- Measured in the standalone grouped Down benchmark. Nine alternating
  ABBA/BAAB samples per cell with CUDA events over graphs. One raw
  bank per checkpoint, synthetic BF16 intermediates, proxy routes,
  T in 1 through 8, 12, 16, 24, 32, 48. A is the shipped narrow tile.
  W is the wide tile at the same split on the same jobs. The result
  uses the faster of the two per cell. Microseconds at T=8 and the
  geometric mean ratios over all 13 widths are shown below.

| GPU | Gemma 4 | Inkling 2 | Nemotron 3.5 | All widths |
|---|---|---|---|---|
| RTX 3090 | 86.78 → 67.65 (1.318×) | 119.15 → 105.69 (1.134×) | 200.91 → 147.05 (1.298×) | 1.247× |
| RTX 4070 Ti | 100.03 → 95.87 (1.067×) | 164.72 → 135.46 (1.202×) | 235.32 → 229.38 (1.038×) | 1.100× |
| RTX 4080 SUPER | 72.38 → 65.92 (1.143×) | 115.42 → 95.15 (1.188×) | 170.60 → 158.11 (1.097×) | 1.142× |
| RTX 5060 Ti | 161.30 → 112.08 (1.439×) | 253.58 → 162.27 (1.542×) | 373.49 → 257.57 (1.456×) | 1.478× |
| RTX 5070 Ti | 134.62 → 104.68 (1.281×) | 203.56 → 144.01 (1.425×) | 307.25 → 239.10 (1.294×) | 1.332× |

1.253× across 195 real-weight spread cells. 180 reached
1.05×. Every median improved. The smallest speedup was 1.026× on
RTX 4070 Ti, K=1856, T=8. The 705 secondary cells
also improved in every case. These are isolated kernel results.

- The short register loop and coalesced stores captured much of the
  improvement even with the original scale loader. The table did not
  consistently improve on scale pairs. A second probe issuing both
  visits early reached 1.206× but fell to 0.960× on 5070 Ti at K=704,
  T=48. The proposed implementation keeps the
  simple loop and retains the original load on relocated planes.
- The prior range underpredicted some gains, especially at F=1152.
  That shape has no partial visit. Its improvement cannot be credited
  to the tail loader. Static sm_89 code shrank from 1,816 to 776
  instruction slots at split four and from 1,848 to 784 at split
  eight in the standalone build. These are static counts. Profiling
  is still needed for a stall attribution and any cost-model change.
- 16,620 byte comparisons in the proof, no difference. Independent
  scalar dots read original GGUF codes for sampled values. The proof
  exercises the guarded kernel directly. Full-model performance and
  the linked public Op regression are pending.
## K8V4 parallel prompts, spare warps on small grids

A 17-token turn after 2,048 keys at 24/4 needs eight parallel CTAs
per key block, 24 in all on a 170-SM RTX 5090. The four warps in
each CTA fetch a 16 KiB FP8 tile and decode both halves of a 16,384
element NVFP4 tile as well as running a query, softmax and PV.
Let additional warps help with staging and decoding so each thread
handles one paired chunk instead of two per half. These warps own
no query, skip the warp-local dot work and join every CTA barrier.
Test 64, 32 and 16 real queries per CTA, forcing full and underfilled
grids to identify the crossover. Do not change the key split, MMA
order or merge. Expect 5–15% when each CTA lands alone on its SM,
a loss on grids that now need a second wave. Require identical bytes
including partially active rows and ≥5% on multiple boards with a
structural dispatch. Controls are A stock and B bank only. C 64/8
warps, D 32/2, E 32/4, F 32/8, G 16/4, H 16/8 and I 64/8 with bank.

## K8V4 short-grid confirmation

Pilot H had one query warp plus seven workers. Admit it only when
the 16-row CTAs all fit at once, one per SM. A second wave of the
taller paired schedule still fits concurrently so there is no
two-wave exception here. Expect 5–12% on admitted grids, with no
change in output or workspace, and same speed on skipped ones.
Original 64 A, its bank permutation B, proposed C, proposed plus
bank D. Compare Qwen's 24/4 and 16/2 dimensions, lengths straddling
the wave limit and independent seed, with padded tail checks and
full workspace byte comparison. Include negative controls and
preserve the same block cuts and merge.

## Admit the K8V4 worker tile after scheduling only

Changing few_rows in the host cost model changed 23 of 1,843,200
sweep/merge schedules in a CPU grid. Keep the original scheduler
unchanged and choose the worker tile only after the key blocks and
sweep are fixed. Require the admitted 16-row CTAs to fit a single
wave at one CTA per SM. Use the bank permutation only for these
workers. Expect 5–12% on covered calls and identical code paths for
other shapes. Compare A current and B bank-only to C the new
production path, with full scratch, outputs and padded-tail checks
including the mixed schedule at W655 and 4096 preceding keys.

## Check the same K8V4 workers with the Ampere prompt conversions

Use the identical one-wave guard and worker kernel on top of the
software E4M3 conversion patch. A is the optimized Ampere baseline,
B adds only the bank permutation, C adds staging workers with that
permutation on the one-wave grids, leaving skipped grids as A.
Expect 5–12% on covered grids. Keep all byte checks, multiple Ampere
boards, and report any crossover where the faster query changes the
balance. This is a separate integration test, with no retuning.

## Where a 32-row K8V4 CTA also fits

Use the same eight staging warps with one or two active query warps
and the same V bank permutation in both. The smaller variant tied
or won on the pilot intersection before the permutation, but the
larger variant can reach extra grids. Require the larger grid to
fit one CTA per SM before counting a variant as an available
alternative. Compare both against 64 rows, 32 with no staging help,
32 assisted by two more warps and 64 with four more. Check identical
outputs and scratch. Expect within 3% of each other and 5–12% over
the shipped launch when admitted. Report any wider scope missed.
These are alternative settings of the same mechanism.

## Two query warps on the one-wave worker CTA

The crossover screen's 32/8 worker variant reached 23 additional
grids on 4090, 5070 Ti and 5090. The grid for 32 rows must still
fit a single wave of one CTA per SM. One shape, two query warps
and six staging-only warps, keeps the same 256-thread tile and
bank assignment. Expect 5–15% over current when admitted and
1–2% less on the overlap with 16/8 in exchange for wider reach.
Check both vanilla and software E4M3 optimized sources. Keep all
padded and mixed-tail tests, exact scratch and untouched scheduler.
Choose the single variant with the greater savings across the
common grid. Do not retain a second specialization.

The initial standalone tests used CUDA 12.8 and -rdc=true with
shuffled synthetic KV pages. Changing the host cost model moved
23 of 1,843,200 schedules. The final launch chooses after scheduling
and preserves the original costs and cuts. Forcing 32/8 on the 48
grids beyond one wave gave 0.6512× vs current. On the 102 that fit,
1.0979×, or 1.1408× vs ordinary 32/2. It trailed 16/8 by 1.1% over
the 79 that fit both. With fallback on misses, summing once per
shape over all 150 shapes, 32/8 saved 358 µs against 264 µs for
16/8. Keep only 32/8. The 16/8 launcher itself averaged 1.1054×
on 352 admitted shapes and 1.1841× on 123 with Ampere conversions.
With 32/8 the launcher measured 1.0984× over 431 admitted shapes,
1.1659× on 101 with Ampere conversions.

## Check the compiler mode of the attention target

The standalone comparison used relocatable device code. The attention
object library uses whole-program compilation. Retest the original
source, seeds and thresholds with -rdc=false for all arms. Expect
the same output and scratch bytes and retained acceleration. Report
losses and use this replay as the primary measurement.

CUDA 12.8 with -rdc=false. Production launch including merge, 431
admitted shapes on 6 RTX cards. Geometric mean 48.27 → 44.20 µs.
Median per shape of nine random-order and reverse paired ratios,
then geometric mean 1.0922×. 1 medians below current, 383 at least
5% faster. Against the faster of current or just the V bank
permutation, 1.0753× with a minimum of 0.9821×. The 169 other
shapes took the original launch, 0.99988×. With the independent
Ampere software E4M3 changes, 1.1420× on 167 admitted shapes.
All scratch, outputs and guards matched. No serving claim.

**Kept, decision 410.** In the tree, on five boards.

### Superseded forecast for a W4A8 IQ2_S GateUp job

- Original assumption. GateUp under fast on a wide prompt, IQ2_S in the fragment
  and published layouts, native int8 MMA and cp.async. The 37K Qwen3.6
  35B UD-IQ3_XXS trace on RTX 4070 Ti SUPER in #2416 spends 27% in
  IQ2_S GateUp. All 40 gate and up pairs use IQ2_S.
  A 256-expert top-8 layer reaches over 32 slots per expert at T>1024.
- Count. The current CTA holds two 20 KiB stages. It outputs 64 slots
  by 32 gated rows from 64 weight rows in four warps. At two resident
  CTAs each SM has eight issue warps. Each thread holds 32 FP32
  accumulators and loads two 32-value weight blocks per visit. IQ2_S
  has two separately scaled k16 integer products per 32 values. Each
  four-code weight block asks for four magnitude lookups and four
  signed selector expansions by three integer multiplies and masks.
  The scale4 flavor can keep 48 extra floats live before those MMAs.
- Test eight warps, split 2 x 4 and 4 x 2. That gives the same CTA
  output, shared footprint and 256 weight loads, but 16 accumulators
  and one loaded block per thread. Extra warp-local activation or
  weight reads can erase the gain. Compare loading scales on demand,
  overlapping two visits, and replacing the sign multiplies with a
  256-entry lookup. Keep all k16 dots and ordered FP32 updates. A
  fallback control with only a flavor change isolates that benefit.
- Before timing. Expect 1.08 to 1.25 times the production tile's
  speed from the best wide variant on Ampere/Ada/Blackwell, more
  likely at complete jobs. A second visit or a shared sign grid may
  lose when its barriers or register pressure take back the gains.
  Require a five percent gain on multiple boards, no repeatable losses
  over two percent and exact BF16 bytes. The served opportunity clears
  a 0.3% prompt budget at full exposure with only 1.012x kernel speed.
  Compare against all applicable shipped controls at matched job width.
  Recheck real weights and both adjacent and spread expert jobs before
  proposing a change. Leave short jobs' 16/32-column kernels untouched.
- Withdrawn before testing. The layout check below ruled out this
  assumption for the default fragment-order bank. No W4A8 change.

### Start short complete prompt folds with the first rounded mean

- **Regime.** D256 parallel prompt merge of two to four blocks in a single pass, ordinary and rotated. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  dense/causal_cache/prompt/kernel.cuh at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** A loop-bound-only specialization did not clear the target on
  Ampere. Specialize the exact panel size to issue its loads together.
  The initial block already has half-precision means and needs only
  the positive-zero addition of its empty predecessor. Keep the
  original ordered rescaling and half roundings on every later block.
- **Prediction.** 0.72 to 0.90 of the old stage time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 1440 target cases, median stage time moved from
  1.9920 to 1.7746 us. The geometric mean paired speedup was 1.131x.
  The confirmation ranged from 1.108x to 1.153x per GPU.
  1326 cases cleared 1.05x, 26 lost and the weakest reached 0.919x.
  Both arms passed the independent reference and byte checks.

### Complete IQ2_S GateUp steps for register-MMA prompt tiles

- Route correction, before timing. The W4A8 proposal is relevant to
  explicitly published planes. The default conversion uses GgmlFrag
  for both IQ2_S and IQ3_XXS (expert_layout.cpp), a layout admitted
  for W4A8 only for Q4_0 and Q4_K (ggml_frag.cpp). Thus in the fast
  profile the targeted wide IQ2_S prompt is a register-MMA job.
  Test that path first. A 64-column job uses schedule 5 above 32 slots
  per expert, e.g. Qwen3.6 at T > 1024. The 27% trace share from
  #2416 establishes potential leverage only.
- Count. Each warp has two sets of eight four-float fragments, 64
  persistent FP32 accumulators. The two-slot ring nominally carries
  another 56 words for four IQ2_S rows in each of two K visits,
  plus eight activation pointers. K is a multiple of 256. A single
  visit suffices for the 128 values a warp needs before its eight
  independently scaled k16 MMAs. Each group dequantizes four row
  operands for eight activation columns per lane. Reuse the Down
  decoder's staged byte pairs, keeping sign, scale, ordered FP32
  updates and SwiGLU rounding exactly. A shorter 32-column subtile
  reduces live accumulators at the cost of reading each row twice.
- Forecast before timing. A one-visit GateUp with staged selectors
  should reach 1.10 to 1.40 times the speed of schedule 5 at full
  jobs on Ampere/Ada/Blackwell. The controls are the original 64-
  and 32-column tiles with the same jobs and the selector-only
  variant. Compare exact BF16 bytes, reject any difference. Keep a
  variant only with at least 5% measured speed over the strongest
  applicable existing schedule on multiple device generations and
  no repeatable losses over 2%. Check a dense middle expert layer,
  edge columns, real and generated weights before proposing a change.

### More room for IQ2_S prompt activation fragments

- Before the second probe. In a local sm_89 build of the first kit
  the default 64-column tile held 255 registers, 52 spill-store bytes
  and 76 spill-load bytes. One visit and selector staging still left
  255 registers and 40 spill bytes each way. A 32-column subtile used
  204 registers with no spills, but has to read these weights twice.
- Four warps read the same eight 16-value activation groups of 64
  slots. Each visit therefore issues 64 KiB of activation reads per
  CTA for 16 KiB of unique addresses. Compare cooperative copies into
  two 18 KiB padded stages, arriving ahead of each step. A pitch of
  144 BF16 values offsets four consecutive rows by 32 bytes per row
  modulo 128, matching a quad of lanes reading a uint2 each.
- Separate a branch-free SwiGLU epilogue for the common no-bias case
  from that staging change. Also try grouping visits into halves of a
  warp's column tile to cut live activation state. Preserve each MMA,
  scale and FP32 addition. Expect 1.03 to 1.15 times the plain
  selector loop's performance if registers or activation requests
  limit it. A barrier and two 18 KiB stages may cost more than the L1
  traffic they save. Require equality on every output and reject a
  new specialization unless it beats the simpler path consistently.
- Measured in the standalone confirmation on 4 GPUs across Ampere,
  Ada and Blackwell. Use a single 32-slot visit tile with a minimum
  of three CTAs per SM. A second CTA handles the other half of a
  64-slot job. Four CTAs fell to 0.822x on balanced 4096-token jobs
  on a 5070 Ti. Staging and specializing SwiGLU did not consistently
  improve the simpler kernel. The local sm89 build used 167 registers
  per thread with no spills.
- On real IQ2_S banks from Qwen3.6, Gemma 4 and Inkling 2 Mini with
  generated BF16 inputs and top-eight routes, 84 cells gave a geometric
  mean of 1.349x over the best measured schedule of 3, 4 and 5, minimum
  1.143x. All 964 full BF16 comparisons matched across candidates
  and controls. The 36864-token Qwen probe ran at 1.132 to 1.388 times
  the original speed.
- Measured in the engine: Qwen3.6 35B, prompts of 8K and 37K tokens, this change alone: +3.1 and
  +2.2 % on an RTX 4070 Ti SUPER, about +3 and +2 % on an RTX 3090, +1.7 and +0.7 % on an RTX 5090.
- Decision: kept, [384](decisions/384.md).

## Pack the Q8 up projection of Qwen4's invariant hyper-connection mix

- Regime. The four-stream, rank-256 mix on native BF16 tensor cores without dependent launches.
  A trace with Qwen4 35B UD-IQ3_XXS, four exact chats with drafts on an RTX 4090, gave 5.2 %
  of the round to this Up projection. Its weights are Q8, unlike the BF16 packet of #2378.
- Law. A warp takes sixteen rows of eight groups. At each group four lanes of a row issue
  two loads of sixteen code bytes and read the group's scale again. Each thread requests
  sixteen separate scales across its two rows and stages its BF16 activation in two planes.
  A single aligned read of eight scales per row replaces those requests. Put both halves of
  a four-value activation in one vector and share four-channel residual packets in a warp.
  Measure changing the weight issue order and packing signed bytes by exact BF16 arithmetic
  independently. Keep each product, the order over K, scales and the final reduction.
- Prediction before timing. A gain of 20 to 30 percent over the selected Up kernel at
  9 to 16 columns, at least five percent at 3 to 8. Require a median of at least five percent
  over the fastest of existing MMA, SIMT and wide controls per admitted width band per GPU
  in an independent run. Check each BF16 bit and tail guards against native MMA, verify
  represented operands against FP64, and rerun with the paired Down of #2386. Include warm
  and rotating weights, negative cases and the original bucket boundaries.
- Measured on 628078d14 with the eight attention and FFN Up weights and norms of blocks
  0, 1, 20 and 39 from Qwen4 35B-A3B UD-IQ3_XXS and generated activations, H 2048.
  For each width 3 through 16 and each of repeated or rotating addresses take the median
  of 20 graph trials. Median stock time divided by candidate time per cell at 9 to 16
  was 1.597 on RTX 3090 and 1.238 on RTX 4090. Against the fastest control per cell,
  including extra MMA tiles, the median ratios at 3 to 4, 5 to 8 and 9 to 16 were
  1.183, 1.533 and 1.560 on 3090 and 1.106, 1.249 and 1.238 on 4090. Every band passed.
  The warm 4090 at 3 columns gained only 1.7 % over the fastest control. With paired
  Down unchanged, 83 Down and Up pairs at distinct addresses gained 23.6 % and 9.4 %
  respectively. Repeating one address on 4090 at 3 columns lost 1.7 % for the pair.
  All candidate outputs matched stock MMA bytes. These are isolated projection timings.
- Boundary check with generated weights, H 512 to 4608. Of the 112 admitted width, cache
  and board combinations sampled, 110 cleared 5 % against stock and 102 against the best
  control. None lost to stock. The largest loss to any control was 4.35 % against SIMT on
  4090 at H 3584, 3 columns, rotating. Outside one wave keep the existing dispatch.

## D256 prompt QK, software E4M3 widening on sm_80 through sm_88

Gap-map regime of decision 375, FP8 and K8V4 under fast. Before sm_89
a warp widens eight query steps of four packed words plus eight pairs
of key words each, 320 half2 conversions even with all query reuse.
Each pair takes a zero-fill byte permute, a shift and two masks with
an OR. Sign-extend both bytes with selectors 0x9180 or 0xb3a2, then
shift by seven and AND 0xbf80bf80, dropping one integer instruction
per pair. This is the contiguous low/high pair of Q and K operands,
different from the even/odd V pairs of #2434. The same f16 MMA order,
codes, scale fold, masks, schedule and merge remain. Compare adjacent
x4 key matrix loads as a secondary control, 32 instead of 64.

Base 6a3f5211a. Compare A current and B #2434 applied to that base,
C signed QK, D both, E and F C and D with adjacent x4 loads too.
Expect 4–10% for signed QK in long prompts, another 0–3% for x4,
with pressure on registers the main risk. Prefer a simple common
change. Require exact raw-code expansion for all 65,536 low/high
pairs including sign combinations, identical BF16 results on direct
and padded calls, and ≥5% over the strongest relevant control on
multiple boards for the affected path. Include full launch and
merge. No CUDA execution on other families changes.

## Ampere D256 query preparation, round directly from binary32

The previous signed QK screen still used CUDA's software E4M3 conversion
of 128 values per thread per CTA, before the first tile. Before sm_89
the toolkit fallback goes through binary64, even for an in-range
normalized query. Round normals once with an integer bias of one less
than half an ULP plus the retained low bit, then rebase and saturate.
For magnitudes below 2^-6 add 2^14 in binary32, whose ULP is 2^-9,
giving the exact same tie-to-even result by construction. Preserve
signed zero, inverse-scale-zero, infinity and CUDA's canonical NaN.

Expect 5–20% over signed QK on one to four key tiles and 1–5% over
16 or more. Reject unless all 2^32 float bit patterns match CUDA and
direct output, scratch and guard comparisons hold. A current, B #2434
on this base, C signed QK alone, D compact query alone, E C+D, F
C+D plus #2434 as a separate overlapping control. Target ≥5% vs
the strongest existing route on multiple Ampere boards. No code change
for sm_89 or later.

## Ampere confirmation on production sources

Carry forward C+D from the compact screen (arm E), without the
overlapping #2434 value change. Test the production helper and direct
launcher against A at 6a3f5211a and B at #2434 applied to that base.
Keep all 2^32 float patterns and every low/high code pair, full scratch
and output checks. Expect 5–15% over current on long calls, 10–40%
on shorter calls. Require at least 5% over the faster control on
multiple boards for each storage type. Report all losses, including
any padded-column mismatch.

Measured on CUDA 12.8 with synthetic shuffled KV pages. Signed QK alone
in the first screen gave 1.0634× for FP8 and 1.0542× for K8V4, but a
K8V4 cell dropped to 0.8008×. Adjacent x4 reads were inconsistent.
In the next screen the two changes alone gave 1.0602× and 1.1954×
for FP8, 1.0560× and 1.1703× for K8V4. Together they gave 1.2755×
and 1.2370×. Also applying #2434 gave 1.3176× and 1.2378×.

The production launcher and merge on RTX 3060, 3070 and 3080 with
all four D256 head pairs across the set gave 555.28 → 428.09 µs
for FP8 (1.2963×) and 613.63 → 491.80 for K8V4 (1.2464×).
The empty-prefix cases exceeded the predicted gain at 1.6073×
and 1.4730×. At least 1,024 tokens after 12,288 or 24,576 keys
gave 1.1115× and 1.0951×. All 384 timed cases beat the faster
of current and #2434 applied to this base by over 5% (minimum
1.0574×). Per case, median of nine paired ratios averaging
random order and its reverse, then geometric mean. The reserved
NaN codes keep the existing QK bit layout. All float bit patterns,
code pairs, BF16 outputs and scratch matched. No serving claim.

**Kept, decision 408,** with the encoder in the FP8 row codec, so that
the rounds and the cache writers have it too.

### Split short grouped prompt rows by dimension

- Short turns with a populated cache give few independent CTAs.
  For 16 query heads, four KV heads, D256 and 17 queries, the
  grouped 64-row tile has just two CTAs per head and key block,
  of four warps each. At 2048 preceding keys, three blocks give
  only 24 CTAs. A warp works through both 128-dimensional FP16
  QK halves and all 256 PV dimensions for its sixteen rows.
- Before testing, pair warps for a 16-row group. Each computes
  one of the original FP16 sums, trades it in shared memory and
  adds upper plus lower in FP32. Both use the same lane ordering
  for max and normalization and keep different halves of the PV
  accumulator. Hold the query fragments in registers and reuse
  their shared memory as the mailbox. One warp writes the row
  statistics. Preserve cuts, block order, partial layout, FP16
  rounding, signed zero, masking and final merge exactly.
- The critical path saves half the MMAs and BF16 key conversions
  in each warp plus half the accumulators. It adds 16 words per
  thread through shared memory, a synchronization point, and
  duplicates softmax. Try overlapping the following key fetch
  with softmax after the exchange. Compare the original whole
  kernel and a smaller group of rows, including the full merge.
  A two-warp-per-row-group body with only two groups per CTA may
  fill more SMs at the cost of reading pages more often.
- Predict 10 to 30 percent more speed for BF16 cache T17 and T64
  at 2048 and 8192 preceding keys when all CTAs fit together.
  A gain for FP8 is less certain as conversion and staging differ.
  Reject any changed output bytes, changed key cuts, or consistent
  regressions over two percent in the admitted region. Use the
  current scheduling decision to pick the launch, avoid model and
  device names, and test the original grouping as a control.

### Let the existing BF16 codec compute one half for a warp

- The short BF16 pilot kept a query half in registers and used
  the query area to exchange scores. Two pairs per CTA with the
  next keys issued after the exchange barrier won by at least 28
  percent on four boards where the 32-row CTAs all fit at once.
  Additional waves can erase the benefit. The guard will count
  the actual grid against the number of SMs, leaving cuts and
  scheduler decisions alone. Keep the original route otherwise.
- Before a second screen. A 32-row CTA needs 16 KiB of queries
  and a whole 64 KiB tile. Add 8 KiB for 128 threads to trade
  their FP16 sums. Then the existing scores<0,1> can take the row
  at either 128-dimension offset and the original values<0,1>
  can take the corresponding half. Look for roughly the same
  speed, with less register pressure and much less new code.
  Try both 128-bit and 64-bit mailbox accesses, issuing the next
  keys at the barrier or at the existing turn. Time the original
  route, an ordinary 32-row route and the register-held pilot.

### Confirm paired BF16 where one wave holds all 32-row CTAs

- Before confirmation. In the first pilot at 16/4 heads, 17 tokens
  and a prefix of 2048, the paired 32-row tile improved speed by
  39 to 52 percent over the current route. Keeping 64 rows was
  slower on two boards. Splitting past a full wave was costly,
  e.g. 32 tokens after 8192 on a 3090. Require every CTA to fit
  at once. Keep the ordinary few-row gate, merge and schedule.
- Select the shared version with one uint2 per n8 fragment, which
  uses the existing codec for both halves, and the original next
  key issue order. Expect 20 to 50 percent at 17 and 64 tokens
  when admitted. Check against the original implementation, an
  ordinary 32-row variant and the paired code with register queries.
  Include all geometries, the partial workspace, paged reads,
  multiple launch chunks, valid-token tails and signed zeros.

### Give the four-stream Qwen4 MTP pack two scalar lanes per thread

The screen showed losses on the existing two-copy short grid. Preserve it. Pack two adjacent BF16 channels in the other aligned 1024..4096 even four-stream calls. This preserves the eight scalar sums and the original XOR tree. Sweep both sides of the short crossover, all resident buckets and falls back on odd widths. Expect 10 to 35% on the previous specialized path and 25% or more on the generic path. Require exact BF16 results and at least 5% on two architectures.

Measured against 81784a18b on generated inputs. All / 8.064 / 3.893 / 2.071× / 1533/1555 / 6 / 0.947× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). Baseline split. On the existing specialized H=2048/2560 rows up to 256 tokens, 142 changed cells give 1.243× geometric mean. The other 1413 changed cells use the generic four-block pack today and give 2.180×. The first screen lost on short grids that already split the embedding across two CTAs, so this version retains that exact path. Only the MTP pack is timed here. The harness also contains a separate GDN experiment, excluded in its entirety.

### Split short FP8 queries without changing the existing reduction

- Before testing. Keep schedule, key cuts, query conversion,
  scale arithmetic, PV and the final reduction. Where the codec
  accumulates two independent FP16 sums, give one to each warp,
  exactly as for BF16. Where the existing FP32 sum spans all
  dimensions, split the independent key columns instead. Each
  warp then keeps the original eight MMAs of four n8 tiles,
  and exchanges sixteen FP32 scores. The mailbox has the same
  size. Synchronize before issuing the next key scales. Keep
  one common order of softmax and two disjoint PV halves.
- At T=17 and T=64 over populated caches 32 logical rows and
  four physical warps should use spare SMs and reduce the latency
  of FP8 value decode enough to recover the score exchange.
  Expect 10 to 30 percent over the one-wave region, with no
  predicted gain on wider launches. Also compare 16 and 64 rows
  and a plain 32-row control. Require exact output and scratch
  equality to latest FP8 and retain the #2437 control.

### Confirm short FP8 prompts with the paired shape

- Before confirmation. In the first screen the 32-row paired
  shape with ordinary key turns won by at least 44 percent in
  the single-wave region. Retain the original key turn, cuts,
  schedule, partials and merge. Test the latest exact code and
  the overlay with faster E4M3 conversion on Ampere, PRMT on
  SM120 and the K8V4 workers branch. Expect 20 to 50 percent,
  and insist on zero mismatches of outputs and scratch.

### Observed paired short prompts

- On the final held-out seed, BF16 gained 46.6 percent and FP8
  58.8 percent over the strongest measured controls, by geometric
  mean across 255 and 255 admitted cases respectively. The FP8
  comparison includes the concurrent Ampere and SM120 conversion
  changes. All four head pairs used widths 17, 33, 64 and 96
  with visible capacity equal to prefix plus width. Widths 17
  and 64 used both metadata forms. The comparison includes the
  unmodified final merge.
- Larger grids keep the previous route. For 16/4 heads, 64 queries
  after 8192 keys need 288 CTAs and did not switch. The initial
  pilot lost over 30 percent outside a single wave. Tests include
  all output and scratch bytes, inactive positions, negative zero,
  incomplete final tiles and launches over subsets of the blocks.

**Kept, decision 409.**

### A complete final pass in an exact prompt

- Before measurement on #2457 at 09b0587115e3. A call of 64 tokens
  still launches one quantizer and one exact tile for each half.
  The second half is a complete pass. The same happens at any multiple
  of 32. For 512 tokens on 128 SMs a gate of 24576 by 4096 has
  groups of 8, 7 and 1. On a board with room for eight it could
  instead run 8 and 8. For one group of 2 the weight can come from
  DRAM once, as in decision 399. No extra width, extra partial plane
  or new kernel is required. With one SM share per pass the cut may
  change as on every longer prompt, so check the exact output bytes.
- Expect 5 to 18 percent on 64 or 96 tokens, less on many groups
  or warm weights. Compare to the existing sizing law on actual
  weights and all whole counts up to eight, plus an unaligned width
  and a long chunk. Include a separate control where the last pass
  joins the group, but the cost law is bypassed. For a maximum width
  of 65 a workspace must also hold the group of 64. Verify interval
  coverage and the one-pass boundary.
- Result against #2457, Q4_K_M on Qwen3.5 9B and Qwen3.6 27B.
  Layer 8, three projections each on RTX 3090, 4070 Ti, 4090, 5080
  and 5090. At 64 tokens all 30 improved, 19 by at least 5 percent.
  Median paired speedup 6.72 percent, at 96 tokens 3.99, at 128
  through 512 tokens 1.68. The prediction ran high. The gate and up
  of the 27B on the 4070 Ti at 64 went from 488.96 to 368.51 us
  and on a second board from 488.70 to 366.59. On the 4090 that
  gate gained 0.91 and 22.33 percent on two boards. On the 5090 it
  lost 1.90 and 1.49 percent at 128 and 160. For the 512-token
  example 8, 7 and 1 were upper bounds. The CTA cost rule actually
  gives 8, 4, 3 and 1 before, then 8 and 8.
- Fresh GDN weights with the converter's value heads in order at 64
  tokens. A separate Z gained 6.11 to 32.87 percent, QKV and Z
  together 1.51 to 13.53. All calls used generated BF16 inputs
  and real weights. This measures a projection including its quantizers
  and epilogue in a graph. Every output word matched, and all signals
  were reset. At K=4096 the second set of Q4_K activation planes needs
  296,960 more bytes, with the same cap on passes and signal bytes.

### Pair IQ3_S sub-blocks for a 64-slot grouped W4A8 job

- Reach before timing. The converter keeps IQ3_S in published order.
  Its fast prompt uses grouped W4A8 on boards with the 64-slot tile,
  including the 32 of 40 GateUp banks of Qwen4 35B UD-IQ3_XXS.
  Target this path alone. The R8 decoder and A16 kernels stay as-is.
- Count. Each CTA visits 64 rows of 128 values. W4a8Iq3SHeld
  issues 256 loads of five weight fields and decodes each group
  of 32 with eight reads of the 512-word grid. Pairing neighboring
  blocks takes 128 loads of six fields and halves the repeated
  fetches of scale and high bits. A pair still visits 16 grid words.
  The two 20 KiB stages reserve 4 KiB total for activation sums and
  weight minima. Neither is used by IQ3_S. Putting the scales side
  by side leaves a contiguous 4 KiB to stage the dense producer's
  magnitude and sign tables in the same 40 KiB. No new allocation.
- Prediction. Preserve the integer MMA, 32-value scale and ordered
  FP32 accumulation. Compare a paired codec with and without the
  grid, shared signs separately where useful, one or two loads in
  flight, and the current held decoder. A 15 to 25 percent cut in
  weight preparation costs over a third of a call would give 1.05
  to 1.10 times the speed. The extra barrier and bank conflicts
  might lose that on short jobs. Require at least 5 percent over
  the best comparable existing tile on multiple generations,
  identical bytes and no repeatable losses over two percent.

### IQ3_S Down in the grouped W4A8 prompt

- The Qwen4 35B UD-IQ3_XXS GGUF has sixteen Down banks in IQ3_S,
  K=512 and 2048 output rows, E=256 and top eight. The codec uses
  published order, so under fast the 64-slot grouped int8 stage is
  reachable for T above 1024 on SM86, SM89 and SM120a.
- A full 64-by-64 CTA does 4096 sums in four warps. Its 128 threads
  each hold 32 FP32 accumulators and at least ten raw weight words
  across two groups. Each 128-column visit brings 256 blocks of
  IQ3_S. Two occupancy experiments have different traffic. Eight
  warps halve the accumulator and scale footprint, with one weight
  group per thread. They reread one of the shared matrices twice
  in exchange. Four warps and paired weight groups instead cut
  load instructions and use 4 KiB of otherwise unused shared bytes
  for signs and magnitudes. Neither needs more than 40 KiB per CTA.
- Before timing. Try both orientations of the eight warps, single
  and double weight prefetch and individual scale loads. Compare
  the paired lookup against these, unmodified 64-wide and narrower
  32 and 16 controls. Expect 1.05 to 1.20 times the original speed
  from less register pressure and shorter codebook work on this
  four-visit K if the extra loads or initial barrier do not dominate.
  Require unchanged bytes across every slot, five percent over the
  strongest applicable existing schedule on multiple device families
  and no repeatable losses over two percent.

### Use the low bit of each IQ3_S magnitude and the actual job length

- Second probe, after the GateUp screen but before any results of
  this change. Staging just the grid and pairing blocks improved on
  the unmodified tile by 3 to 10 percent on the first three GPUs.
  For T=1280 on the spread route the 32-slot control still won.
- Each of the 2048 IQ3_S magnitudes is odd. Exclusive-or with 254
  exactly negates such a byte. Use four in parallel. Compare staged
  and inline signs and the held versus paired loads. With one or
  two neighboring scale words the 64-slot CTA still has 4 KiB
  free. The first screen's sign tables use two dependent integer
  instructions where an XOR suffices. Also try using the 32-slot
  body in the same 128 threads only when the actual job has 32
  slots or fewer, to save half the MMAs and activation traffic
  on those jobs. A second body can raise register pressure and
  instruction cache traffic. Expect an additional 3 to 8 percent
  on full jobs, and a larger improvement when many jobs are short.

#### Decision after the two screens and a new seed

- Keep the held loads, a staged magnitude grid, four sign changes
  per XOR and one choice per job. Use the 32-slot body for up to
  32 slots and the 64-slot body otherwise. The 512 words fit at
  byte 36864. Both sizes request the same 40960 bytes as before.
  Keep Down unchanged. The related adaptive Down probe lost
  7.1 percent vs the best control on the RTX 5070 Ti at T=2048
  with balanced routing.
- Confirmation used seven alternating ABBA and BAAB samples
  per control, CUDA events and a one-node graph. The 115 cells
  with published weights were 1.203x as fast as the current
  64-slot tile and 1.182x after charging for a faster same-job
  narrow control where available (geometric means). The lowest
  ratio was 1.092x. The five boards were RTX 3090, 4080 SUPER,
  4090, 5070 Ti and 5080. All 740 full-buffer comparisons to the
  current tile matched byte for byte, including controls and
  additional bias, interleaved, boundary and synthetic checks.
- Weight banks came from Qwen4 35B-A3B UD-IQ3_XXS layer 8 and
  Gemma 4 26B-A4B-it UD-IQ3_XXS layer 29, both with top eight.
  Routes and activations were generated. No model throughput
  was measured. Four of 50 other cells at synthetic K=512,
  T=640 missed five percent vs the narrower control, with
  the lowest at 1.001x. No architecture-specific cutoff.
- Measured in the engine: the call in 8K-token prompts of Qwen4 35B UD-IQ3_XXS on an RTX 5090,
  834 to 759 us.
- Decision: kept, [394](decisions/394.md).

- **Measured in the engine.** `exact`, a whole mix at 5 to 8 columns: 17 to 22 % less time on an RTX
  5090, 14 % on an RTX 5070 Ti. Served, Qwen4 35B UD-IQ3_XXS on the RTX 5090: +0.7 % at one chat,
  +1.4 % at two.
- **Decision.** Kept at 5 to 8 columns: [385](decisions/385.md).

### Count the warps of the Q8 Up launch instead of hypothetical CTAs

- **Regime.** Decision 367, 58d0d77c0, fast Q8 Combine, rank 256.
  No early launch. The active tile is 4 warps for T1, 8 for T2,
  16 for T3–4, then 4 for T5–8 where the reduction is separate.
- **Counted law.** Every warp projects four channels. At H=2048
  there are 512 warps, whether grouped as 128, 64 or 32 CTAs. A
  limit of two four-warp CTAs per SM rejects every width below
  64 SM. The observed 128, 128 and 125 registers per thread on
  sm_89 fit 16 warps per SM. A 16-warp budget gives four, two
  or one CTA per SM depending on the tile, moving the one-wave
  boundary to 32 SM. Shared and thread requirements also fit.
  This is a geometric bound, not a measured runtime calibration.
  Validate actual occupancy on each tested build.
- **Prediction before timing.** T1–2 and T5–8 gain 1.05–1.14×
  on eligible smaller boards in isolated Up, with a 1.01–1.07×
  gain in the chained mixes. T3–4 retain a 16-warp CTA and only
  save the scale round trip. Expect 1.02–1.06×. Lower-SM GPUs
  outside one wave can lose. As alternative controls test wider
  tiles, separating the reduction, and the published CTA test
  applied to the actual grid. No board names or model keys.
- **Acceptance.** Graph capture of stock and experimental dispatch
  including rejection and boundary cases, byte equality of all
  outputs and independent scalar checks. Compare each structural
  regime above with the fastest stock control. Require 1.05× on
  isolated Up and positive chained gain on multiple eligible small
  GPUs, and a fresh seed for any candidate. Report all losses,
  including forced variants outside their proposed region. Keep
  unverified regimes unchanged.

### Split paged and cyclic G64 prefix planes in a single SM wave

- **Regime.** DFlash D128 paged and cyclic INT8 prefix append up to 128 scheduled columns with at most one CTA per SM after splitting the code planes. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/kv_cache/append/kernel.cuh at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The unbounded split lost 6% after the grid had to run in four
  waves. Give each plane a CTA only when both can be resident
  across the board at once. Count the two-token tail separately
  for every batch row. Keep the existing packet count and
  quantization, including the represented FP16 group scale.
- **Prediction.** 0.72 to 0.94 of current time. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 677 target cases, median stage time moved from
  2.1058 to 1.8142 us. The geometric mean paired speedup was 1.154x.
  The confirmation ranged from 1.130x to 1.188x per GPU.
  677 cases cleared 1.05x, 0 lost and the weakest reached 1.076x.
  Both arms passed the independent reference and byte checks.

### Split the short mix only when the smaller Up can fit more of the grid

- **Regime.** Follow-up to the above screen. Keep every accepted
  #2394 route. The remaining calls face 32 16-warp CTAs at H=2048
  and SM counts under 64. Each folded CTA repeats a complete reduction
  of 4 streams × 4 slices × 256 values for every token.
- **Counted law.** One explicit reduction eliminates 31 of these
  repeats at T3–4 and allows 128 CTAs of 4 warps. In this build
  a standalone CTA uses 94 registers per thread, allocated as 96,
  and 13,536 B shared. Five such CTAs fit under 65,536 registers
  and 100 KiB, versus four for a 128-register folding kernel. The
  28-SM screen had five resident and recovered 12% of the chained
  time at T3–4 over the separate control. Use this five-CTA budget
  as a geometric limit, preserving folded reduction where it fits
  and wins. Exclude all dynamic short reductions.
- **Prediction before confirming.** At H=2048 outside the existing
  two-CTA limit, expect 1.15–1.28× in isolated Up on a partial second
  wave, 1.05–1.15× with a full-width grid already in one wave, with
  corresponding 1.04–1.12× in the mix. Include every explicit reduction
  in both timings. Wider repeated weights can limit gains.
- **Acceptance.** Same as the original entry. Keep unchanged regimes
  as controls and include positive and negative width cases, additional
  H=512…4096 shapes, and all larger H on which a board can change,
  at all 8 T. Wider and narrower shapes use synthetic repetitions or
  truncations of the per-stream tensors. A slowdown there rejects the
  broad extension.

**Outcome.** The four-CTA screen missed the largest gain. At 28 SMs
the five-CTA variant removes a second wave. At 60 SMs, moving the
reduction out at T3 cost 1.5% in isolated Up, so the one-wave extension
is specific to the four-warp projection. On the fresh seed the changed
H=2048 widths gave 1.038×–1.286× in Up against the best control
and 1.007×–1.218× in the mix against #2409. 21/28 met the 5% Up
target. The separate reduction for T2–4 was exercised on RTX 3060.
See decision 383 for the measured limits.

- **Measured in the engine.** RTX 3060, `fast`, a whole mix, us: 23.2 to 20.6 at one column, 26.1 to
  21.6 at four, 25.6 to 23.3 at eight. Served with offloaded experts: +1.2 % at one chat, +0.4 % at
  two.
- **Decision.** Kept, for this entry and the one before it: [383](decisions/383.md).

## One page per warp for short Qwen4 QSA scores

- **Regime and law.** Qwen4 decode and verification, BF16 tensor cores, 1–8 rows and
  more than 512 visible pools. See [QSA](qwen4-qsa.md) for the score traffic and #2222
  for the two-stage tile. One 64-pool step needs only one 16 KiB stage for keys.
  With 2 or 8 query rows the shared allocation falls from 34/40 to 18/24 KiB.
  With 100 KiB per SM and 1 KiB reserved per CTA on sm_86, sm_89 and sm_120
  (gpu_facts.json), the shared-memory limit goes from two CTAs to five or four.
  One warp stages all sixteen pools of a page from one table lookup.
- **Frozen before timing.** Expect 5–15% from one stage, a further 3–10% from page
  ownership. Test 16/32/64 pools and direct fragment loads (10–25% if latency hides).
  Require a 1.05× geometric mean of paired median speedups for each row class
  (1–2 and 3–8) on at least two GPUs and exact score and selection bytes.
  Leave the wide launch alone.
- **Screens.** Direct fragments lost at long contexts. Contiguous query loads (2–8%
  predicted), L2-only keys (up to 5%) and 128-pool tiles did not give a consistent
  gain. The 64-pool page owner gained 4.45% at 3–8 rows on 4080 SUPER but lost
  1.24% against the best existing tile. Compare to the fastest of R=2/8/16 per
  sample from here on. Four rows at R=4 should save 5–15% over a padded R=8.
  The screen favored splitting across rows up to two CTAs per SM.
- **Confirmation rule.** Expect 5–15% for the resulting split policy, less on Ada.
  Keep R=8's contraction for its new splits. On sm_120a the original R=2 and R=8
  themselves differ on some scores. Compare the candidate with the dispatched
  tile byte for byte including the scratch buffer at the dense boundary.
  Giving splits that tile's exact score footprint should move class means by <3%.
- **A/B.** 3489c3c43, CUDA 12.8.93, shuffled, mirrored CUDA Graph timings.
  Median paired speedups over 11 trials, geometric means across W=1–2 and 3–8,
  B=1/3/4, 13 key counts 2052–262144, synthetic queries and rotating paged keys.
  Results below use the fastest old tile per trial including unshipped R=4/6.
  Losses count both classes versus the old dispatched launch, out of 312.

| RTX | W=1–2 | W=3–8 | Losses |
| --- | ---: | ---: | ---: |
| 3090 | 0.9946× | 1.0090× | 47 |
| 5060 Ti | 1.0895× | 1.0810× | 0 |
| 5070 Ti | 1.0997× | 1.0717× | 0 |
| 5080 | 1.1083× | 1.0810× | 0 |
| 5090 | 1.1248× | 1.0794× | 0 |
| 3090 repeat | 1.0494× | 1.0518× | 13 |
| 4070 Ti | 1.0231× | 1.0051× | 40 |
| 4080 SUPER | 1.0251× | 1.0111× | 30 |
| 5060 Ti repeat | 1.1057× | 1.1048× | 0 |
| 5070 Ti repeat | 1.0944× | 1.0718× | 0 |

The primary Blackwell runs passed even with the two extra controls. The Ada and
Ampere runs missed the target in one or both classes. On the first 3090 the worst
ratio versus dispatch was 0.865, with the unchanged wide control as low as 0.950.
The repeat still lost 13 cases versus dispatch. No profiler trace to attribute
the outliers. The scratch check passed on every final run, as did 498 public
selection masks per run. The measured sm_120 build alone takes the
short path. It drops a barrier, 16 KiB of shared keys and 18/42 registers per
thread for R=2/8. Other builds keep their original code path. This performance
restriction follows those misses and is separate from the frozen threshold.

- **Measured in the engine.** Four rows, us a selection: at 64K keys 18.5 to 15.1 on an RTX 5070 Ti
  and 14.2 to 12.4 on an RTX 5090, at 8K keys within a step of the clock. Served, one chat behind 58K
  tokens on the RTX 5070 Ti: +0.4 %.
- **Decision.** Kept on sm_120: [389](decisions/389.md).

### Prepare the two steps of a short Q8 HC Down in separate banks

- **Regime.** Decision 367 companion, fast Combine, Q8 Down and Up,
  rank 256, one tile of 1–8 columns, four or eight warps taking a
  half or quarter band and one 512-value K slice per CTA. Start with
  the dependent T1 launcher and the smaller-CTA Up already enabled.
- **Counted law.** A staging thread owns 16 channels. The two threads
  which choose one scale are adjacent in a warp. Each of the two K
  steps waits at a CTA barrier for the neighbor and for the shared
  tile to retire, then waits again for codes. Use a register exchange
  and a distinct code, scale and square bank per step, reducing the
  four full-block barriers to two. Read the squares only after those
  barriers, in the original order. A single-slice CTA can also stage
  just 512 gamma values and four 512-value inject rows. Try reading
  gamma as vectors from global memory to remove a further barrier.
- **Ablations.** Test specializing the existing loop at two steps
  and reducing its shared footprint on its own, then add the
  register exchange and two banks, then direct gamma. Test both
  band counts independently. Keep the existing Up, inject order,
  accumulation, dependency waits and signals unchanged.
- **Prediction before timing.** Expect 1.06–1.14× in Down, 1.02–1.06×
  in the chained mix at one to four columns where two barriers on
  128–256 threads are exposed. A narrower CTA already holds the
  whole slice on dependent-launch GPUs. There the gain can narrow
  to 1.00–1.05×. At five to eight columns expect less than 1.05×
  if weight bandwidth dominates. A spill or a compiler-generated
  shuffle helper call risks losing on a whole family.
- **Acceptance.** Compare against current dispatch and independently
  launched four- and eight-warp controls. Test byte parity of Down
  partials and squares as well as the entire mix, graph edges, guards,
  alternate seed and production dispatch. Require 1.05× Down vs
  the fastest existing control with gains in the mix across boards.
  Report adverse widths and any unsupported paths.

### Widen a tall attention tile once and mask just its edges

**Prediction before timing on 77c8ee1c0.** In the 128-row prompt
of decision 376, a group of 16 one-byte keys or values is widened
to BF16 and then rounded to FP16. Try overlapping its loads (5 to
15%), skipping per-value overflow checks where the row scale
proves them redundant (5 to 12%), and skipping visibility tests
only when the whole warp sees the tile. Keep the existing FP16
sums, online softmax, FP32 accumulation order, masks and grid.
Require exact output bytes against this same fast launch.

After screening, test the packed correction (4 to 7%) and that
correction with the mask (5 to 9%) against stock and the mask
alone on fresh data. Check full and sliding calls, pages, pads,
sinks, both codecs, every BF16 input and nonfinite scale cases.

**Results.** Moving loads or changing the clip can also change
whether the compiler folds a rescale into the tile add. Reject
the versions that changed a byte. Keep those two operations
separate before Blackwell, fused there, as in the stock builds.
The combined change beat stock by 7.98% on RTX 3090, 9.80% on
RTX 4080 SUPER, 5.40% on RTX 5070 Ti and 5.56% on RTX 5080,
medians over 28, 35, 35 and 35 paired tall-tile cells. 113 of
133 reached 5%. The weakest was +0.05% on a short prompt.
Keep the 32-key narrow-window tile unchanged (0 to 3.36%
on RTX 50, with no D128 narrow measurement). These are kernel
times on generated tensors. The invariant routes, BF16 cache
and decode keep their arithmetic.

### Skip the head copy when a reading already needs every logit

- **Regime.** Bounded head in decode or verification. The first request asks for log
  probabilities, has a token mask or may raise a logit, and its visible domain already exceeds
  the full-projection cutoff.
- **Counted law.** One unbounded column contributes the entire visible domain to the union.
  Above the existing full-projection cutoff this determines both the row count and the choice to
  compute the entire head. Skip the copy, bar and marking work and publish the same count. Keep
  the pause and credit update as before.
- **Prediction.** The Q6 copy alone reads about 0.79 bytes per weight beside the 2-byte BF16
  head. Expect 20 to 35% less active-round time when all rows are mandatory. The rest schedule
  still limits how often that round occurs.
- **Check.** Compare all output logits and all persistent state after complete four-kernel
  calls. Include unaffected, resting, mixed and small-domain controls. Require exact results and
  at least 5% paired speedup on multiple GPUs in the stated regime. Report slower cells and
  controls separately.
- **Measured.** Confirmation on 5 GPUs gave 2841.041 to 1935.159 us, 1.468x paired and 1.467x
  against the faster stock repeat. 240/240 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.374x on RTX 5070 Ti at `248320_2048_1_2_0`. Other confirmation
  groups include common 0.983x (102/120 slower, minimum 0.856x), rest 0.999x (15/20 slower,
  minimum 0.998x).

### Reserve the bounded head's row list in smaller blocks

- **Regime.** The BF16 head marks a row when at least one upper
  bound reaches a column's threshold. A block covered 2,048 rows
  before its prefix scan. A short vocabulary has few such blocks.
- **Prediction.** One float4 of errors, a uint2 of logits and
  four warps cover 512 rows. Unroll the two column walks by four.
  Expect 5–15% at the mark kernel and little change to the full head.
  A warp reservation saved a barrier but needed more atomic operations.
- **Check.** Generated scores, masks and domain tails. The retained set
  and every overwritten logit agree. A separate four-kernel graph
  compared complete final logits on fresh bounds. The reservation
  order of blocks is unspecified and may change.
- **Result.** Across 1,024 large cases on RTX 3090, 4080S, 5070 Ti
  and 5080 the kernel gains 10.15% by geometric mean. 615 reached
  5%, 62 lost time, minimum 0.921×. The complete head was within
  noise, 1.00051× across 480 cases. No served improvement claimed.

### One warp prepares one complete activation slice for Q8 HC Down

- **Regime.** The same fast short-call Combine with one 512-channel
  slice per CTA and one tile of eight columns. Use the same partial
  layout and mix launchers as the register-exchange screen.
- **Counted law.** 32 lanes times 16 values cover a 512-value K slice.
  Four or eight warps therefore stage one to four or five to eight
  columns in one step. The current CTA prepares all eight slots twice
  in two K steps even for one live column. Give each warp one slot.
  Reduce its scales with a neighbor exchange. After a single CTA
  barrier, all warps can perform both halves of the MMA sequence.
  Assign squares to the first band only and add its 32 terms in the
  same order. Keep the two separate inject groups and their rounding.
- **Ablations.** Compare against the current launches at all three
  band counts and the short fixed-loop control. Hold the entire slice
  of Q8 codes before the wait or load in chunks. Test both direct
  and shared gamma. No change in Up, reduction, dependency attributes
  or trigger ordering.
- **Prediction before timing.** Expect 1.10–1.22× isolated Down at
  T1–4 with 4 warps and 1.05–1.12× at T5–8 with 8 warps. The widest
  input can lose to 4 warps when DRAM dominates. Expect a smaller
  1.02–1.08× gain in the whole mix. Use the same byte checks and
  acceptance as the two-step screen, including the independent
  best fixed control and a fresh seed.

**Outcome.** The one-warp-per-activation screen missed its prediction.
The two-step Down with direct gamma and eight warps won on SM8x.
At T3–4 the final ratios against the best Down control were 1.051×
to 1.115× on four boards and 1.015× to 1.016× on the RTX 4060 Ti.
Full mix ratios ranged from 1.008× to 1.058×. Wider calls also
improved through T8, with a smaller margin at seven and eight.
SM120 lost time loading gamma directly. Leave dependent calls
untouched. Decision 388 has the served results.

- **Measured in the engine**, the two-step Down: RTX 4090, `fast`, a whole mix, 1 to 3 % less time at
  one to eight columns. Served, Qwen4 35B UD-IQ3_XXS: +1.3 % at one chat, +1.0 % at two.
- **Decision.** The two-step Down is kept on RTX 30 and 40, the one-warp slice is not:
  [388](decisions/388.md).

## Let the tallest prompt CTA read one contiguous page per tile

Before the trial at 67c01e161. For the 256-row launches,
tall_same_bytes requires a full layer and a power-of-two group.
There are at most 64 queries per block. The binding requires
full layers to cover max_visible_keys, and forbids call_rows.
So a tile starts at 64 times its index. Either its key slots
equal their absolute positions, or all are on one page. Remove
the division and second backing-store logic from this hot loop.
Test separately that only the last tile of the CTA needs a
mask for live rows, since the absolute query block divides and
aligns within a tile. Expect 5 to 15 percent faster calls for
the 128 to 256 query reuse, especially on 512-thread CTAs near
the register limit, at D64 G8 with BF16 and one-byte caches.
Retain existing scheduling and require byte equality against
both stock widths. Include direct, paged, padded and block calls.

Results at D64, including attention sinks. The two initial attempts
to divide code expansion between more threads and to keep packed
half scores across the maximum both missed. Resolving each page and
addressing it directly helped for plain BF16. Eliminating the repeated
mask vote as well helped for plain byte KV and for chained BF16. Keep
the original code for chained byte KV, where both changes lost time.

Across RTX 2080 Ti, 3070, 3090, 4070 Ti, 4080 Super, 5070 Ti and
5080 the changed AUTO choices for G8 gained 9.78% at the median
over the fastest of 128, 256 and, where available, chained 256 rows.
77 of 84 cleared 5%. The other seven were BF16 on 2080 Ti, +2.88
to +4.02%. G4 and G16 gained 10.96 and 6.69% at the median.
Same output bytes, same schedule and workspace. This only changes
the FP16-sum prompt route. It does not change invariant routes.

## gpt-oss's prompt attention on 256 rows a CTA, and calls that fill every round of the board

- Gap-map regime and counted law. The full layers of gpt-oss take 43 % of a 24K prompt on an RTX 5070 Ti.
  A CTA reads each key row from L2 for 128 rows. A call takes ceil(CTAs / SMs) rounds: an RTX 5090 with
  170 SMs pays 4 rounds of 128 rows for the 3.01 that 1,024 tokens fill.
- Composition. The tile of decision 376 with twice the warp rows; on RTX 50 the chained launch of Gemma's
  512-wide layers (a CTA takes the next span of keys of any block of rows), at 256 rows for heads of 64 and
  at 128 for heads of 128; the launch picks by rounds.
- Predicted: -13 % by 256 rows where the rounds are whole; -25 to -34 % on the RTX 5090 with spans.
- **Measured,** gpt-oss after 24,576 tokens: -15 to -17 % on an RTX 2080 Ti, 4060 Ti, 4070 Ti SUPER and 4090,
  -7 to -12 % on a 5070 Ti; on the 5090 -12 to -21 % with spans at 768 to 2,048 tokens. Heads of 128 on 256
  rows: 2.1 to 4 times as slow (registers), refuted. Spans on the 5070 Ti: -3 to +7 %, not taken.
- **Decision.** Kept: [434](decisions/434.md).

## A prompt tile with FP16 sums that keeps the next tile beside it in shared memory

- Gap-map regime and counted law. gpt-oss's full layers, 4,096 tokens after 16,384 on an RTX 5070 Ti (`ncu`): the tensor
  cores work 52 % of the time, instructions issue in 44 % of the cycles, and a third of a warp's wait is for a unit
  that another warp has. Four barriers a tile of 64 keys, eight over one-byte rows, put all warps into the same
  phase: products, exponents, products.
- Composition. Two tiles of keys and values in shared memory. A thread asks for its chunks two tiles ahead into
  registers and writes them, widened, a tile ahead. One barrier a tile; the order of every sum as it was.
  Variants: a third tile with every second warp a step late; no mask over BF16 tiles that are seen whole.
- Predicted: 15 to 25 % less, for the time outside the products (48 %) falls to what does not hide behind them.
- **Measured,** a call: heads of 64 over FP8 -18 to -41 % on an RTX 2080 Ti, 3060, 3090, 4070 Ti, 4090 and 5070 Ti, over
  BF16 -12 to -34 %; heads of 128 with two tiles -3 to -13 % on an RTX 3060, 3090, 4070 Ti and 4090. A third tile: 3 % more for heads of 128 on the
  5070 Ti; 1.3 to 2.2 times as slow on the 3090, 4070 Ti and 4090 (shared memory), +1 % for heads of 64, refuted.
  The mask alone: -3 to -5 % for heads of 64, -1 to -2 % for those of 128.
- **Decision.** Kept: [440](decisions/440.md).

## FP16 state pairs at a DeltaNet prompt chunk boundary

- **Regime.** The chunked recurrence rounds a head of 128 by 128
  entries after each 16 tokens. At 4,096 tokens, 32 heads, that is
  134,217,728 element conversions per recurrent layer, each with a
  NaN check and two clamp instructions before rounding to FP16.
- **Change.** Use the SM80+ packed finite-saturating round-to-nearest
  conversion and widen immediately. Preserve the final store, tile
  selector and every chunk boundary.
- **Prediction before timing.** 5–20% over released dispatch on long
  FP16 prompts. Expect less where memory or MMA limits throughput.
  Compare against all six old tile schedules. A second design with
  packed state and transposed loads gave mixed incremental gains.
- **Independent prediction.** Keep the conversion alone. Expect 6–10%
  over the fastest old layout on Ampere for 1,024 to 4,096 tokens.
- **Result.** Generated inputs, production preparation, timing the
  recurrence only. Both 16/32 and 16/48 heads, cold and warm, four
  reversed pairs each, at 1,024, 2,048 and 4,096 tokens. Ratios to
  the fastest prior layout were RTX 3060 1.071×, RTX 3070 1.070×, RTX 3080 1.078×, RTX 3090
  1.078×, RTX 4080S 1.078×, RTX 5080 1.019×.
  60/72 reached 1.05×. On Ampere alone,
  48/48 reached 1.05×. Including short prompts and transfer cases,
  the lowest ratio to dispatch was 0.9400× on RTX 5080 8/56 heads T65 cold.
  Compared every FP32 encoding in both halves, complete output and
  state bytes, in-place calls and a two-chunk clipping oracle.

### Put the token last on the grid of tiled GDN gated RMSNorm

- **Regime.** Gated BF16 D128 output in tiled value-head order. Qwen3.6
  35B-A3B UD-IQ3_XXS has 30 Q6_K ssm_out tensors spanning value heads.
  BR13 tried cheaper division and slowed down ordinary output.
- **Law.** The warp divides the 64-bit row by heads, then finds a quotient
  and remainder within a group. Put the place in the group on grid x,
  bundles of four groups on y and the token on z. Multiplications and
  additions now form both offsets. At two BF16 pairs per lane,
  prefetch the weights and gate at every length. Keep the PDL cutoff.
- **Prediction.** 10–30 % on short calls and 5–15 % on warm mid sizes.
  Require byte agreement and at least 5 % on multiple boards. Only full
  bundles are eligible. The first grid crossed all tokens before coming
  back for the next place in a group and fell to 0.802×.
- **Measured.** RTX 3090, RTX 4060 Ti, RTX 4080S, RTX 5080. On the held-out
  42 shapes per board, geometric means over pair medians were 1.079×
  cold, 1.132× after writing the recurrent plane and 1.437× warm.
  Fresh T1–17 gave 1.074×. Of 504 cases 21 lost, with a low of 0.956×.
  Whole BF16 outputs and guards agree. These are isolated kernel timings.

## A complete value head in one CTA for GDN verification

- **Regime.** The short batched GDN verify after the projection. Every
  FP16 state occupies 32 KiB a head. For every token the eight readers
  of a head each fetch 512 bytes of BF16 query and key and 8 bytes of
  factors, then the head writes and reads 256 bytes of output to norm.
  That is 2.28 MiB of issued traffic at 32 heads, B4 T4, beside 4 MiB of
  state. The repeated vectors can hit L2. Each reader waits on a global
  counter, then contributes to a head counter.
- **Counted change.** A complete head in one CTA. Keep the 32 warps'
  four rows each and the same recurrence. Use three warps a token to
  stage the convolution, store the readout in shared memory and norm it
  a warp a token. One CTA writes each key record. Repeating the query
  and key convolution per value head trades some work for local reuse.
- **Prediction before timing.** 5–22% at B4–8 T3–4 where there are
  enough heads. Expect little or a loss at B1. Test the generic, packed
  and short kernels on the same inputs. Require identical bytes and
  1.05× over the fastest old entry at target geometries on two boards.
- **What failed.** At B8 on RTX 3090 four waves of complete heads lost
  about a fifth to the earlier route. A mostly empty wave also lost on
  RTX 4090 at 32 heads. Staging norm inputs earlier added about 0–3%
  cold on useful grids and lost some warm results. Retain the late loads.
- **Independent check.** Freeze FP16 state, no sides, SM80+, 2–8
  columns and at least half but at most one wave of complete heads.
  Predict 5–20% over production at T3–4 on these grids. Against the
  fastest old kernel 298/333 reached 1.05× on cold chains and
  294/333 on hot repeats. In 1 cold and 1 warm cases the new
  kernel trailed production, with a minimum of 0.980×.
  Each cell uses four reversed
  timing pairs over generated inputs. Kernel-only measurements.

## Keep the tie order in one integer when finding the pruned head's seeds

- **Regime.** The BF16 output head with the Q6 bound (2228), one
  block of 256 threads per column. On a head with 262144 rows each
  thread scans 64 turn winners and compares against 256 thread
  winners. A plain reading neither suppresses nor adjusts a token.
- **Hypothesis.** A plain scan can walk int4 vectors without the
  nested mask and history tests. A filtered scan can issue more
  independent loads while checking earlier turns. Put the reverse
  thread index below the place in the ranking key. This preserves
  the signed order and the lowest-thread tie break with one compare.
  The logit bounds and order of all products must stay unchanged.
- **Controls.** Compare rank unrolling alone, the key, direct
  scanning and deeper reads independently. Test equal logits and
  absent rows, softcaps, penalties, domain tails and suppression.
  Sixteen ahead hurt, and the dot-loop unroll lost to the simpler
  version in the second screen. Retain the original product loop.
- **Confirmation.** A fresh seed, 13 paired trials and five boards.
  2233 of 2250 median ratios reached 1.05x, none below 1.00x.
  Across 300 four-kernel graph cases with generated weights, all
  logits and bars agreed. Two on RTX 3070 lost time (worst 0.987x).
  The geometry and sampling options change the absolute saving.
  Measure the service separately, especially for greedy calls.

## Wide verification on a Q6 copy, fetch four K steps together

- **Regime.** A complete sixteen-row turn, one rank and four token tiles.
  The copy has a fixed grid. The exact BF16 rescore has a list of rows
  and may revisit the same shared storage, so it keeps the original loop.
- **Prediction.** Grouping loads and dropping the first scratch barrier
  should save at least 5% on Ada and newer with T17–32. Do not change
  K accumulation order. Leave shorter tiles and partial turns alone.
- **Checks.** Before and after with the same seed scan. Full CUDA files,
  generated BF16 matrices turned into actual Q6 planes. Compare all
  logits, seed words, round state and bounds. Nine reversed timing pairs.
- **Result.** Across twelve K values at all sixteen widths the copy gets
  1.249× on RTX 4060 Ti, 1.420× on 4080S, 1.020× on 5070 Ti and
  1.253× on 5080. 561/768 clear 5%. The 21 slower cases on 5070 Ti
  reach 0.980×. The complete head with four K warps and one rank gets
  1.094× across 320 cases, minimum 0.987×. No served claim.

### Pop the winning list when choosing a drafter's eight tokens

- **Regime.** Decision 359, BF16 draft_choices over 4,096-row tiles on SM80+.
  Each MTP step and each DFlash block without a selector reports eight IDs per
  column. Test both 90,112 mapped rows and 248,077 public rows at stride 248,320.
- **Law.** A merge of descending lists uses eight shuffles per tree level,
  five levels in a warp and three across warps. Repeat in the last CTA.
  At either level extract eight maxima with REDUX. Live keys are distinct by
  row or by tile and rank, so only one list advances. A zero winner ends the
  live entries. Keep the same order and the original floating point path.
- **Prediction.** 10–30 % on the kernel. Require at least 5 % on multiple boards
  and byte agreement on choices, probabilities, records, counters and guards.
- **Measured.** Four confirmation boards, six reversed pairs, direct and mapped
  heads, MTP at one to eight requests and DFlash at 3, 5, 7 and 11 steps.
  Freshly written logits gave 1.123×. All 48 fresh cases at eight requests
  reached 1.05× with a minimum of 1.080×. Including warm and cold replay,
  14 of 480 were slower, the lowest 0.959× on a cold single column. The pilot
  reached as low as 0.913×. These are isolated kernel timings.

### Exact activation quantization with one warp per superblock

- Prediction before measurement, base e3e744887b7e. The 16-bit ring's
  separate quantizer handles 32 BF16 per thread, then sends each pair
  of blocks through a warp exchange before writing the two planes.
  A warp per superblock gives one vector load per lane and a single
  integer reduction for the maximum absolute BF16 bit pattern. A
  non-finite value still sets the sentinel scale, and signed zeros
  and small finite values must keep the original code bytes.
- Compare the existing launch, the same launch with a tree for the
  maximum, and warp packets of 64, 128 and 256 threads per CTA on
  generated BF16 rows spanning the production codec layouts. Expect
  1.15 to 1.6 times the quantizer throughput at 17 to 64 tokens and
  K from 2048 to 5120, less at 128 to 256 tokens or wide K where
  memory limits throughput. A full ring projection may barely move.
  Require the same output bytes including signal writes and padding,
  at least 1.05 times median kernel throughput and no broad regressions
  on the production route before considering a change.
- Measurements after rebasing to e7ff9926d2dc. The selected 256 threads
  keep the existing grid and clear one missing word each. The 128-thread
  prototype had higher medians on Blackwell but larger losses elsewhere.
  For legal modeled layout, width and signal counts on RTX 3090, 4070 Ti,
  4090 and 5080 with CUDA 12.8, the median paired kernel speedup was
  17.15 % over stock, 16.12 % over the faster of stock and the tree per
  turn. Of 1,907 cells, 1,787 cleared 5 % over stock and 8 lost at most
  3.53 %. Native CUDA 13.4.59 on RTX 5080 and 5090 gave 14.28 % and
  12.25 % respectively on 980 cells. All 26 losses there were for
  33 to 48 tokens with signal clearing, at most 0.83 %.
- The prediction overstated the benefit at 17 to 64 tokens and K from
  2048 to 5120 (13.64 % and 5.04 %), and understated it at 128 or
  more tokens (27.66 % and 19.22 % at the same K). No model or board
  exceptions added. For the six Q4_K projections with layer 8 weights
  from Qwen3.5 9B and Qwen3.6 27B and generated inputs, median gains
  on the separate quantizer route were only 0.27 % and 0.05 % for the
  full projection. All retained tests matched the original bytes. An
  earlier screen without a transfer fence failed and was discarded.

## Inkling 2 prompt attention, bytes before products

- Gap-map regime and counted law. `inkling2_prompt_kernel`, 24 query heads over 8 of 128, 2,048 tokens
  over 24,576 keys. A CTA of 64 rows brings 512 bytes of K and V a key, 9.7 GB a call; an RTX 5070 Ti
  takes 8.7 ms, 1.1 TB/s from L2. The products, 320 G with FP32 sums, need about 6 ms at the full rate.
- Composition. 128 rows a CTA on eight warps halve the bytes; FP16 sums by halves of the head (375) halve
  the products' time; exponentials of base two, no mask on a tile that every row sees whole; the bias by
  distance in one product. Four warps and 64 rows where the launch would leave SMs empty.
- Predicted: -40 % at 2,048 tokens over a long cache, where both limits halve; nothing at 64 tokens.
- **Measured.** -24 to -29 % there on four boards, -1 to -13 % at 64 tokens; -77 to -80 % on an RTX 2080
  Ti, where every product had turned BF16 to FP16 anew. FP16 sums without the wider CTA gained nothing.
- **Decision.** Kept: [425](decisions/425.md).

### Share rotated append and score columns in grouped K8V4

- **Regime.** D256 fast grouped K8V4 append, one to eight tokens. In the
  same CTA the previous fused path encodes the planes in series, writes V
  with half a warp and then uses one score warp per 16 rows. Before native
  FP8 each score step widens six registers for two FP16 MMAs. Its work
  can dominate six warps widening values.
- **Counted change.** Give K and V a warp each and share the standalone
  row code. On SM8x before SM89, give one or two row tiles eight warps
  each, leave at least six to widen V and split the score columns into
  two or four whole stripes. Pass raw FP32 dots to the original owner.
  Keep every dot, score scale, statistics fold, PV order and merge.
- **Before timing.** Expect 1.05–1.18× on SM86 at 129–2048 keys for
  append alone, and 1.08–1.23× for paired scores at T3–4 over 8–64K.
  Hold out other keys, head counts and batches. Require at least 1.05×
  on T3–4 at 8K+ over stock on two SM86 devices and matching outputs,
  cache and partial bytes. All forecasts are in the replay sources.
- **Measured.** The new E2M1 read table alone missed the gate. The
  score trial lost at T3–4 on Ada. Native FP8 keeps the prior schedule.
  On SM86 calls using score stripes, 260/262 reached 1.05×, 0 were slower, minimum 1.046×.
  Other shapes receive just the append change.
  The lowest median was 0.965× on RTX 4090 H16/KV2 T4 B8 at 421 keys (9.472→9.813 µs).
  These are grouped kernel measurements on generated operands.

### The wide tile prepares both tokens at once

- Prediction before timing, 8d9426ed3. A wide prefill's preparation
  reads two BF16 tokens serially, each with a barrier of the CTA,
  then each thread writes four 16-byte chunks of their FP16 at a
  position a unit step apart from the next thread. Adjacent columns
  are in separate instructions. Reduce both peaks together and have
  four adjacent lanes fill one aligned 64-byte run. Permute the
  16-byte chunks of the kept inputs and the steps so neither the
  writes to shared memory nor the transposed reads alias the banks.
  Keep both tokens' powers, the layout and the four spare steps,
  zero all the unit's padding (228), keep the L1 split and PDL
  contract of 176. The six orders and the re-read of long K all count.
- Expect 8 to 25 % at 2K to 8K hidden dimensions. Compare the
  one-barrier change and the paired warp groups independently of
  the new stores. Require whole output, scale, guard and flag checks
  including special-value inputs, independent host conversion of
  bounded values and a complete projection comparison on real
  weights before asking to change the engine. A high isolated gain
  with slower wide projections is insufficient.
- After screening, test the stores alone with both peak reductions
  left untouched. Grouping the stores gave most of the gain. Expect
  10 to 30 % in activation preparation across all six orders.
  Compare stock, the stores alone, pairing them with the one-barrier
  reduction, and the shared memory permutation. Check whether real
  projections with rotating weights retain any of the benefit.
- **Observed on the final source.** Median paired gains against the sole
  preparation in `WideMma`, 114 shapes and orders per GPU. The projections
  include preparation, the real wide tile and its collector where needed,
  36 cells per GPU on nine Q4_K or Q5_K GGUF banks.

| GPU | Prep gain | ≥5% | Worst prep | Projection gain | Faster | Worst projection |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 | +31.75% | 113/114 | +2.35% | +1.62% | 36/36 | +0.52% |
| RTX 4060 Ti | +98.75% | 108/114 | -2.58% | +2.09% | 36/36 | +0.40% |
| RTX 4090 | +74.48% | 97/114 | -2.74% | +2.90% | 36/36 | +0.76% |
| RTX 5090 | +32.41% | 60/114 | +0.00% | +2.01% | 36/36 | +0.17% |

The two tokens now take one barrier. The original sums, unit padding,
workspace and L1 split stand. Retain the grouped stores without the
shared-memory permutation, whose worst preparation cell was -15.97%.
At K17408 T1024 isolated preparation lost 2.05 to 2.58% across all
six orders on RTX 4060 Ti. The Q4_K Down projection of that size still
gained 0.89% on that board. The other three losses were on RTX 4090,
at most 0.086 us in the median. All six orders agreed bytewise on each
board. The ordinary prefill profile reaches this tile. The
invariant profile bypasses it. No model throughput was measured.

## IQ4_XS Down, paired superblock on the single 8-slot 4 × 1 warp tile

- Regime. Fast short MoE rounds on BF16 tensor builds. Even with R8 GateUp the
  heuristic leaves Down on register MMA. At K=512 the IQ4_XS tile has four steps.
  Sixteen of 40 trunk Down tensors qualify by format and shape in Qwen4 35B-A3B
  UD-IQ3_XXS at revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda.
- Law. Two adjacent steps read halves of the same block. Pairing them saves four
  explicit metadata reads per lane per block. A double-word load per lane and
  exchange within lane pairs supply the old word order. One packed selector feeds
  both nibbles. No change to MMA order, storage, scale or activation. The sm_89
  unlinked production TU with CUDA 13.4.59 has 64 to 40 static LDG, 294 to 260
  PRMT, and 16 HMMA in both. The sm_120a compiler unrolls the paired loop further.
- Frozen predictions in the kits. Initially 1.05–1.18× stock, with 20 % of time
  in code conversion and 40 % of that removable. The two shared tables hurt warm
  jobs. The geometry screen found Ada losses with the paired reads. The selector
  screen led to a new hypothesis, frozen before the holdout. Reuse the existing
  4.5 DRAM bytes per SM cycle latency boundary for simultaneous loads. Expect
  1.08–1.25× in T3–4 and rotating cells on admitted devices. Require identical
  bytes, at least 1.05× for T3–4 on two devices and no overall loss on an admitted
  device. This is a transfer of an empirical threshold. It is not a new physical limit.
- A/B. The pinned layer 8 tensor, generated activations and routing, 11 alternating
  graph trials per cell, Linux nvcc 12.8.93. Geometric mean of paired T3–4 ratios
  on RTX 3060, 3080, 3090, 5060 Ti and 5070 Ti was 1.273, 1.122, 1.207, 1.071,
  1.125×. Rotating spread and uniform gave 1.300, 1.170, 1.240, 1.060, 1.106×.
  Across those rotating cases X divided by the best of original A and the two
  exploratory ablations R and U was 1.018, 1.014, 1.023, 1.000, 0.992×. The
  3060 exceeded the prediction and the 5060 Ti fell short. Forcing the launch on
  nominally refused 4090 and 5080 gave 0.963 and 1.077× at T3–4. This leaves an
  opportunity on the 5080. Clocks and stall attribution are unmeasured.
- Decision. Keep the paired direct variant only on complete tiles of one to three
  blocks, with the original 32-bit loads for relocated banks. Four-byte-offset
  relocation and aligned replay passed with the shipped header. In the follow-up
  T3–4 gained 26.2, 20.5, 10.9 % on 3060, 3090 and 5070 Ti respectively. Across
  the two confirmations 239 of 260 nominally admitted cells reached five percent
  over stock and none lost. These are isolated Down measurements. The bandwidth
  input was forced to the threshold during timings and both sides of the guard
  were checked. Production reads cached device facts at submission time.
- On our boards (decision 380): in the bench an RTX 3090 and 5070 Ti take 1 to 9 % less for
  the whole expert call with it, an RTX 4090 keeps the old kernel by the rule. Kept.

### Short R8 GateUp with two-scale IQ2 banks

- **Regime.** The Qwen4 35B-A3B UD-IQ2_XS tensor table has
  24 IQ2_XS and 16 IQ2_S pairs, H=2048 F=512 E=256 top eight.
  Only eight IQ2_XS pairs remain in UD-IQ2_XXS. Mixed half banks
  stay separate. This first test left the NT=8 cases alone.
- **Counted law and prediction.** Two sets and four slots cost
  40 butterfly shuffles per warp. BU's fold uses ten for a full
  job and six for an occupied singleton. Each CTA reuses 512
  or 1024 packed level words over 2048 lookups. A larger table
  can reduce occupancy. Expect 1.04 to 1.18 times on spread jobs.
  Compare fixed geometry, staging, the old AZ fixed butterfly,
  pairing without a staged table, and the original and paired
  production entries. Require exact bytes and at least 1.05
  against the better of the original and AZ on two devices at
  T=3,4, without a repeated-job regression.
- **Confirmation.** After the first screen predicted 1.08 to
  1.22 times the throughput on the two Ampere devices. Alternate
  11 ABBA or BAAB graph timing samples on layer 0 and 24 weights
  and generated activation codes and assignments. At T=3,4
  the IQ2_XS, IQ2_S and fragment IQ2_S geometric mean ratios
  against the shipped entry were 1.208, 1.199, 1.195 on 3060
  and 1.188, 1.147, 1.144 on 3090. The weakest against AZ or
  stock was 1.080 on these boards. On 5090 the same layouts
  gave 1.059, 1.148, 1.117 against the shipped entry. The
  5090 IQ2_XS gain fell to 1.014 against the stronger control.
  Rows can gain little or regress in neighboring configurations.
  This test kept T=1, non-GateUp stages and longer jobs
  unchanged. The two-scale dot products and plans do not change.
- **Native build follow-up.** With whole-program compilation on
  SM120, the held two-scale specialization lost to the original
  in 17/54 T3-4 cases across three devices. Changing the seed and
  adding a smaller device gave 18/54 losses at T3-4 and two at
  T2. Repeated experts can hide these losses on spread routes.
  Keep the original short launches outside SM8x. This intentionally
  gives up some gains on the larger SM120 device.

### Eight-slot extension for IQ2_S fragments

- **Regime.** The Qwen3.6 35B MTP UD-IQ3_XXS upload has IQ2_S
  GateUp on 39 of 41 banks. A trace on 3090 attributed 15.5% of
  a single chat round and 31% with four chats to the eight-slot
  kernel. The four-slot result above does not cover it.
- **Prediction.** Fold the four staged slots and the four tail slots
  separately and reuse the table across the four row warps. At K=2048
  this costs 13,312 bytes of shared memory instead of 9,216. Expect
  1.10–1.23× on Ampere and 5080 with scattered experts through T32,
  1.00–1.05× on Ada and 1.05–1.25× at T48–80. Compare against the
  original, pairing with no shared grid and two register tails.
- **Confirmation.** Qwen3.6 MTP block 16 and Qwen4 UD-IQ2_XS
  block 24, generated activations, 13 alternating ABBA or BAAB
  samples per cell. All 396 median comparisons against the original
  on six GPUs improved and 352 gained at least 5%. Geometric means
  were 1.138× on scattered experts, 1.248× on a 48-expert pool and
  1.436× on repeated experts. Against the fastest of all four
  controls the ratios fell to 1.030×, 1.007× and 0.935×. The
  register tails can win with concentrated routing. This extension
  reuses existing device code without a runtime choice of tail.
  The host keeps the original lane and table bounds. Published
  order, mixed banks and the short-job rule remain as before.
- On our boards (decision 393): kept on RTX 30 and 40 at two to four rows and with eight slots;
  the whole expert call takes 8 to 17 % less on an RTX 3090 and 3 to 8 % less on an RTX 4090,
  with decisions 401 and 404 in it. Not on RTX 50 at two to four rows.

### IQ2_XS Down, complete 256-value blocks at the eight-slot register tile

- Scope. At K=512 a native BF16 tensor build takes four 128-value steps. The streaming schedule uses four M warps and one K warp. An R8 GateUp can still feed A16 Down. Qwen4 35B-A3B UD-IQ2_XXS revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda has 24 matching Down tensors in its 40 trunk layers.
- Mechanism. A 64-row CTA at K=512 reads 9,472 weight bytes. Issue both halves of a 256-value codebook block before decoding either. Extract the existing IQ3 short body to share the load and MMA order, retaining the IQ2_XS signed selector. Form (n + 0.5)/4 as (4 + n/4) − 3.875 with exact FP32 arithmetic for all 16 nibbles. Multiplying by a finite half is exact in FP32. The static sm_89 direct stream goes from 56 to 46 LDG and 100 to 92 PRMT with 16 HMMA in both. The compiler allocates 127–128 registers with zero spills under a four-CTA minimum on the measured boards.
- Forecast. The pilot estimated 1.05–1.14× direct and 1.10–1.35× relocated at T3–4, targeting a third to half of 15–25% setup and parity cost. Compact selectors and extra lookahead had inconsistent gains. The layer-0 follow-up favored a common four-CTA bound W over asymmetric X on four boards. The fresh layer-12 forecast was 1.07–1.14× over the best of deployed A, generic O and a signed relocation transfer B. Require exact bytes, at least 1.05× on two boards, no overall board loss, W/X above one pooled, and W/X at least 0.97 on pooled T3–4 spread and relocation.
- Outcome. Eleven alternating quartets per held-out cell, six boards from SM86 through SM120a. Real layer-12 geomeans vs current and vs the strongest A/O/B were 1.194/1.135 on 3060, 1.157/1.102 on 3090, 1.155/1.107 on 4080 SUPER, 1.128/1.093 on 4090, 1.147/1.107 on 5070 Ti and 1.143/1.099 on 5080. W/X pooled 1.0218 and rotating T3–4 pooled 1.0038. Relocated T3–4 alone favored X by about 3%. All 168 real W/A medians exceeded one, 149 exceeded 1.05 and 138 exceeded 1.05 over A/O/B. All 9,792 held-out byte comparisons passed. Generated K256 and K768 data is separate.
- Decision. Use W only on native BF16, one subtile, one tile per warp, row step one, complete 64-row tiles, complete blocks at K=256/512/768 and consistent groups per row. Keep every other launch. The timing covers one device kernel with real weights and synthetic routing, excluding staging and host submission. No throughput projection from the static layer count.
- On our boards (decision 401): the whole expert call takes 3 to 5 % less on an RTX 5070 Ti and
  5090. Kept on every board with BF16 tensor cores.

### Whole-row BF16 producer in the fused SIMT router

**Regime and cost.** A generic short MoE call outside the invariant profile, with a BF16 router, up to 256 experts, top-k at most eight, T1–4, K2048 or K2304. Four warps compute expert rows while a separate CTA consumes the logits. At these K the producer prefetches up to twelve groups of 256 BF16 values, then walks two or three turns of four groups with a refill after each. It stages T × K × 2 bytes of x per producer CTA and waits at one barrier. The sum order is fixed by the 32 lanes and the K order.

**Prediction and controls.** Frozen locally in the source archives before each launch and transcribed here after measurement. Consumer changes predicted 1.03–1.14× and missed. On three devices, removing reverse comparisons, using single-job publication and combining the two gave 0.985×, 1.005× and 0.990× respectively. Reading x directly with the old loop gave 0.871×. The second screen predicted 1.04–1.14× for a single complete turn with staging. A known eight or nine groups remove the register-window shifts and refill tests. Compiling one turn with independent weight and x loads also permits a direct read without a CTA barrier. Over 24 cells, staged, staged with asynchronous copies, and direct were 1.112×, 1.118× and 1.145× relative to stock. The direct path won overall, while the other two were stronger in some cells. The selection, probability reductions, job order, quantization and PDL rules stay as before.

**Acceptance.** Hold out two new router matrices per model and another seed. Require identical output bytes, at least 1.05× on two devices and no repeated regression over 2%. Forecast 1.06–1.19× on the rotating native T3–4 calls. CUDA 12.8.93 captured graphs, 24 paired ABBA/BAAB samples per cell, median paired ratios, real Qwen4 35B-A3B and Inkling 2 Mini UD-IQ3_XXS matrices converted to BF16, generated inputs. RTX 3090, 4070 Ti, 4090, 5080, 5090. Native T3–4 rotating 1.140× geometric mean over 20 cells, range 1.071–1.203×. Native T1–4 rotating 1.125×, all 40 above 1.05×. Hot 39 of 40 above 1.05×, minimum 1.044×. In synthetic crossed expert counts four of 80 cells fell below one, minimum 0.996×. All five devices passed 1,280 bitwise comparisons each. The scoped standalone selector and planner and FP64 tests passed 7,296 cases apiece on 3090 and 5080.

**Tradeoff.** The 16 new bodies add 741,888 B on sm89 and 826,496 B on sm120a to router instruction text, about 38% on the local CUDA 13.4.59 builds. The 48 fallback bodies retained identical encodings. Each new body fits within 61,056 B. The four-launch routed slice with real block-zero router, paired IQ3_XXS R8 GateUp, IQ3_S R8 Down and combine gained 2.0–3.0% on rotating T3–4 on 3090 and 4090. On 5090 the slice was nearly flat (1.0024× and 0.9999×). Shared branch values were supplied separately. No end-to-end speedup was measured.
- **Measured in the engine.** `exact`, a whole mix at 5 to 8 columns: 17 to 22 % less time on an RTX
  5090, 14 % on an RTX 5070 Ti. Served, Qwen4 35B UD-IQ3_XXS on the RTX 5090: +0.7 % at one chat,
  +1.4 % at two.
- **Decision.** Kept at 5 to 8 columns: [385](decisions/385.md).
- On our boards (decision 404): 1 to 2 us less a call on an RTX 3090 and 4090. On an RTX 5090 one
  to three tokens gain nothing, four lose, and two served chats lost 0.6 %. Kept on RTX 30 and 40.

### QSA pooled-score selection by monotone radix spacing

- Before measurements on 7764028b4. The Qwen4 index selector votes positive
  scores into a 4096-bin shared histogram using the twelve most significant
  non-sign bits. Scores from four rectified heads often land in a few
  binades. On long rows many threads can update the same counter.
- Test an integer remapping of the entire nonnegative, finite FP32 domain.
  Reserve more of a 32-bit key for the normal half-precision binades and their
  neighbors. For x the unsigned float bits, add seven times the distance
  beyond the lower boundary, limited to the size of that range. Outer tails
  retain unit spacing. The key stays in range and strictly increasing. Use
  12/12/8 digits. No score, including a subnormal, is rounded to half.
- Separately use warp integer reductions to skip two dependent shuffle scans
  on warps away from a digit boundary. Test ranking the small boundary sets
  directly and compare with the current 1, 2 and 16-register dispatch.
- Predict 5 to 18 percent from shorter scans on short rows, 10 to 30 percent
  for the redistributed votes on smooth scores from 8K pools up, and no
  gain on a row of exact ties unless a separate tie shortcut is added.
  Require all bitmap words to match both stock and a sorted CPU reference,
  including zero scores, pending pools, equal boundary keys and padding.
  Inspect slow cases separately. All launches compile without RDC as in
  src/ops/qwen4_qsa/sources.cmake.

### Second QSA selection screen

- The stretched integer key was slower. Across 432 timings the hardware
  reduction alone gained about 6 percent, especially on register
  rows. Rows over 16384 pools sometimes lost two percent. Using only
  the required four or eight register stripes saved 13 to 26 percent
  on the newly covered sizes, and the 32-key compact cutoff was less
  consistent. Do not select different variants by board.
- Next combine the smaller register holding bound with hardware sums.
  Test a register-only dispatch for rows which cannot stream, a boundary
  from already loaded counts and shortened bitmap scans. Expect 10 to
  25 percent over the current route up to 8192 pools. Check against
  reducing registers alone. On larger rows try publishing the strict
  winners of the first digit while gathering up to 1024 boundary items
  in place of a third global read. Expect 10 percent on smooth streams.
  Retain ordinary selection on any regime with repeatable losses.

### Confirm register-sized QSA selection

- The second screen favored two hardware reductions for warp totals and
  resolving the winning bin from the same int2 or int4 already in registers.
  The three boards gave 485 of 486 cells at least 5 percent over stock and
  over the stronger of stock and register sizing alone through 16384 pools.
  The compact streaming prototype lost on several tie patterns. Leave the
  streaming kernel and pre-SM80 selection in place.
- Expect 10 to 25 percent over the stronger of stock and the smaller held
  sizes alone, with 5 to 15 percent when the score launch is included on
  short rows. Require byte comparisons of every bitmap word against a CPU
  rank oracle, and unchanged score storage. Include the score change of
  #2422 on both sides and use generated paged keys and index queries.

### Results for register-sized QSA selection

- Five GPUs on #2422, nine paired rounds per case. For 350 generated
  paged-score cases up to 16384 pools, selection gained 30.89 percent
  over stock and 20.06 percent over the stronger of stock and stripe
  sizing alone by geometric mean. All 350 cleared five percent against
  that control. Scoring plus selection gained 13.91 percent over stock,
  with 332 of 350 clearing five percent.
- Adding the intermediate hardware sums to the controls left 8.71 percent
  for the scored selector, with five losses up to 1.51 percent. Synthetic
  cases had 21 losses out of 1260 against this stronger control, up to
  3.29 percent. Keep the unmodified streaming route. The final runs passed
  20400 bitmap comparisons. These are operator tests on generated data.
- On our boards (decision 405): up to 2 us less a call from 8K to 64K keys on an RTX 3090, 4090,
  5070 Ti and 5090; +1.2 % served behind 24K tokens on an RTX 5070 Ti with the other short
  rounds. Kept.

### Qwen4 HC Up K-quant code expansion

- Before any measurements, parent #2449 at 20db25429. On the exact
  fused path for up to 16 columns the K formats expand every code to
  FP32 then pack BF16 pairs. Instead form four codes at once with masks
  on whole bytes. Interleave them with 0x43 and subtract 128 for Q4_K
  and Q5_K, or 160 for Q6_K. All operands and results are exact BF16
  integers. Preserve each MMA, scale, minimum and accumulator order.
- This includes the Q4_K Up calls in decision 281. In the public
  unsloth/Qwen4-35B-A3B-GGUF revision e1bd2361, the UD-IQ2_XXS and
  UD-IQ2_XS trunks actually have Q8_0 Up, with Q4_K in the draft layer.
  UD-IQ2_S and UD-IQ2_M have Q6_K Up for all 80 trunk calls. The fast
  int8 form uses another kernel when it takes the weights.
- Predict 5 to 18 percent on Q4_K and 10 to 30 percent on Q6_K at
  H=2048, T=4 through 16. Test Q5_K too. Compare to the deployed tile
  as well as a reduced residency floor that may spare register spills.
  No model names in the dispatch. Require matching BF16 words, guards,
  and separate checks of the expanded operands. Measure both rotating
  and resident weights. If PDL is enabled, verify the whole mix before
  adopting a different placement of work around the dependency wait.

### Confirm the exact Q6_K HC Up tile

- First screen at H=2048, T=1,2,4,6,8. A 64-register limit on SM8x
  spilled Q6_K weights. Removing the eight-CTA launch bound and expanding
  the packed Q6_K codes together gained 22 to 54 percent over the current
  rotating bank on RTX 3090 and 4090, and at least 5 percent over the
  better of the original and the uncapped tiles. Q4_K gained little
  over changing the limit alone. Q5_K has no confirmed trunk in the
  headers read here. Wider tiles had regressions. The initial 5080 screen
  used RDC and is exploratory only. Use the full non-RDC build next.
- Limit the proposal to Q6_K Up through eight tokens. Compare to the
  parent kernel and uncapped four- and eight-warp alternatives. Predict
  at least 12 percent over the parent and 5 over the best control on
  SM8x for the single kernel. Check for 5 percent over the parent on
  SM120a, where the bound is already relaxed. Include both real
  projections, their Q8_0 down matrices and norms, and a dependent
  Down plus Up benchmark with the deployment's launch attributes.

### Keep the Q6_K change on the serial launch

- Pinned UD-IQ2_S block 20, both real HC matrices and their norms,
  generated input, T=1 through 8. On rotating weights the Q6_K Up
  kernel gained 31.6, 22.0 and 28.1 percent on RTX 3090, 4070 Ti and
  4090, by geometric mean. The two-kernel mix gained 13.2, 9.2 and
  11.3 percent. Against the best unmodified expansion across launch
  bounds and warp counts, Up gained 10.7, 9.5 and 6.8 percent. One
  loss of 5.1 percent against eight warps on RTX 3090 at T=5.
- On RTX 5080 the full non-RDC build lost 5.6 percent for Up and
  2.6 percent for the pair. Keep the early PDL decode unchanged. A
  second seed on RTX 3060, 3080 and 4070 Ti checks the serial choice.
  Compare complete code sections on the parent and proposed builds.
- On our boards (decision 407): +3.5 % with one chat and +3.1 % with two, `exact`, Qwen4 35B
  UD-IQ2_M on an RTX 3090. Kept on RTX 30 and 40.

## Decode a pair of E2M1 residuals at a time in the two-row expert quantizer

- **Regime.** The activation stage of decision 421, both projections of an NVFP4
  expert on the four-bit tensor cores. The pilot covers K2304 and K1152 of Inkling 2
  and K2688 of Nemotron.
- **Law.** Six trials of sixteen subtractions apiece. Each scalar lookup costs a
  permute, a conversion and a sign adjustment. Decode a byte with the existing paired
  conversion and widen to two floats for the same two residual FMAs. The scale,
  error accumulation and earlier winner on a tie stay in FP32 or their original format.
- **Prediction.** 12 to 30 % higher throughput on RTX 5070 Ti and 5080. Register
  pressure and the conversion pipe could limit it. Separately share the maximum
  between either scale of a trial.
- **Measured.** 168/168 calls at least 5 % faster across RTX 5060 Ti, 5070 Ti and
  5080, 1.261 times the throughput by geometric mean. At K2304 and 4096 rows,
  46.57 to 34.43 us on the 5080. Sharing just the maximum was flat. These times
  are for the quantizer alone. The code, scale and row factor buffers match by byte.

## NVFP4 experts of a prompt on the FP4 cores, the activation in two rows

- Gap-map regime and counted law. Experts that the publisher marked W4A16 (Inkling 2 Mini, Nemotron 3.5
  Lightning NVFP4) run a prompt on the register MMA: one CTA of 64 slots by 8 rows, every weight read from
  L2 for 64 products. RTX 5070 Ti, 128 experts of 2,304 by 1,152, 2,048 tokens: 3.8 ms.
- Composition. f^-1 (q1 s1 + q2 s2): E2M1 codes with an E4M3 scale per 16 values, a power of two for the
  row; the FP4 block-scaled MMA twice a weight. 128 slots by 256 rows a CTA, K steps of 128, two staged.
- Predicted: -40 % at 2,048 tokens, by the bytes from L2 (2.95 GB to 1.9 for Gate and Up).
- **Measured.** -42 % at 2,048 tokens, -38 % at 1,024, -29 % at 64; against int8 on the same bank -51,
  -47 and +2 %, so few slots keep int8. Half a tile's rows and slots: 27 % slower. Weights asked into L2
  ahead of the loop, short K steps and split sectors all lose.
- **Decision.** Kept, by the measured accuracy of a family: [421](decisions/421.md).

## Two lanes to encode an MXFP4 expert's 32 activation values

- **Regime.** The E4M3 activation plane of decision 433 on the wide prompt route.
  K2880 in gpt-oss, 1536 input tokens or more with four choices among 32 experts.
- **Law.** One thread currently holds all 32 floats, issues four separated loads and
  permutes eight packed words. Two lanes can reduce one block maximum by a single
  exchange. Each holds sixteen values and writes two words on either side of the
  existing interleave. Four lanes would narrow the stores again.
- **Prediction.** 10 to 30 % higher throughput for K2880 when inputs stay in L2.
  The scale stores and DRAM traffic may erase it for larger work sets.
- **Measured.** 12.03 to 8.28 us on RTX 5060 Ti, 17.41 to 11.22 on RTX 5070 Ti
  and 7.17 to 4.61 on RTX 5080 for 2048 rows of K2880. Across 135 quantizer calls,
  101 at least 5 % faster, eight below parity with a minimum of 0.980 times the
  original throughput. At 16384 rows of K2880 the change is within 2 % on each.
  Four lanes and a paired BF16 maximum gave no consistent additional benefit.

## MXFP4 experts of a long prompt on the tile of 128 slots by 256 rows

- Gap-map regime and counted law. gpt-oss's experts read a prompt on tiles of 64 slots by 64 rows with
  E4M3 activations: 39 % of a 32K prompt on an RTX 5070 Ti. 4,096 tokens: 5.7 ms a layer.
- Composition. The frame of the entry above with one term an activation: weights packed in shared memory,
  one `ldmatrix.x1` and two byte permutations for a B operand, activations permuted in blocks of 32.
- Predicted: -20 % at 2,048 tokens, by the bytes from L2.
- **Measured,** the same bytes out. RTX 5090: -10 % at 1,536 tokens, -12 at 2,048, -17 at 4,096; level at
  1,024, +21 at 256. RTX 5070 Ti: -5, -6, -9; level at 1,024, +18 at 256.
- **Decision.** Kept from 192 slots an expert: [433](decisions/433.md).

## The wide prompt tile on rows that end inside a superblock

- Gap-map regime and counted law. Q8_0 and Q4_0 matrices with a K of 2,880 (gpt-oss) or 2,688 (Nemotron)
  stay on the int8 tile of 64 by 64: each weight is read from L2 for 64 tokens and not 96 or 256 rows' worth
  of activation at once.
- Composition. The wide tile as it is, a superblock's number in quarters, the quarters past a row's end with
  scales of zero and their codes read from a quarter the row has.
- Predicted: the time of a neighbour of the same size with whole superblocks (2,880 by 4,096).
- **Measured,** RTX 5070 Ti, 5,120 by 2,880: -27 % at 128 tokens, -19 at 1,024, -14 at 2,048.
- **Decision.** Kept: [436](decisions/436.md).

### Mixed IQ2 experts on the eight-slot exact tile

**Regime.** Decision 313 splits mixed experts into two A16 launches. At K2048, T1–32,
schedule 0, each half still uses the generic path after decision 377. Pinned Qwen4 35B-A3B
UD-IQ2_XXS has 24/40 trunk banks with IQ2_XXS Gate and IQ2_XS Up. Use complete 16-row
tiles with eight K warps and two 128-value steps per warp. Keep the rounded BF16 gate.

**Law.** A full CTA reads 16 × 8 × 66 = 8448 Gate bytes or 16 × 8 × 74 = 9472 Up bytes.
Each lane joins 2 × 2 × 8 = 32 indices and signs. Stage 512 magnitude words and 256 sign
masks (3072 bytes) for Gate and reuse the IQ2_XS selector for Up. The existing step tile
removes tail and role checks and distributes the ordered sums without changing their order.

**Prediction and test.** Before the first screen, expect 1.12–1.30× on both projections
together over the generic halves, and require byte equality at the intermediate and output.
The layer-0 screen gave 1.367× from the tile, 1.074× from selectors and 1.480× combined.
Predict 1.30–1.55× on held-out layer 23. Measured 1.464× direct and 1.487×
relocated in 260 T1–64 cases on 3070/3090/4090/5080. Wider T stress the same schedule.
Pairing the two Up loads helped the RTX 5080 and lost on the RTX 3090. A separate
single-CTA two-codec experiment reached 1.772× on layer 0 and needs joint dispatch.

### IQ2_S paired index bytes for exact expert steps

- **Regime.** The BF16 step tile from decision 377, IQ2_S in either layout. One GateUp warp at a 128-value step decodes four runs of eight IQ2_S groups. Up and Down decode two. A pair of successive groups shares a byte of high index bits.
- **Count.** Pair groups j and j+2 with one fixed byte permute, interleaving their two low bytes and their corresponding high bytes. A GateUp warp trades 32 per-group index joins for 16 permutes and masks. Shift each four-group sign word once, fold the final five-bit shift into the multiplier. Scales, MMA, K order and the plan stay fixed. A local sm_89 GateUp pilot counted 1240 → 1088 static instructions, 304 → 227 LOP3 and 74 → 90 PRMT, with zero spill stores.
- **Forecast.** The pre-run kit forecast for the combined arm was 1.05–1.11× if address arithmetic dominated, parity if bandwidth dominated. The separate confirmation expected 1.04–1.11× on Qwen4, widest on Ampere. Require identical bytes, a paired geomean ≥1.05× on multiple boards and no repeatable regression in an admitted regime.
- **A/B.** Thirteen alternating ABBA/BAAB quartets per cell against abe9a94c9. Public tensors from Qwen4 35B-A3B UD-IQ2_XS, Qwen3.6 35B-A3B MTP UD-IQ3_XXS and Gemma 4 26B-A4B-it UD-IQ3_XXS, generated BF16 inputs and top-8 assignments. Up uses gate rows as a stand-in. All 810 cells gave 1.06688× pooled, 802 faster and 522 ≥1.05×. The sign-only and index-only controls came close. Against the fastest per-cell experimental control the Qwen4 pilot gave 1.005/0.992/1.006× on RTX 3090/4090/5080.
- **Decision.** Leave incomplete eight-warp GateUp rounds on their previous decoder. In the K2816 repeat case at T8–64, H lost all quartets on RTX 5080. Fresh 5080/5090 runs gave 0.987/0.990×. For the 610 remaining cells, 609 improved, 387 reached 1.05×, and geomeans were 1.096/1.085/1.056/1.045/1.051× on RTX 3070/3090/4070 Ti/4090/5080. One published MTP T1 lost 0.53% on the 4090. These are isolated projection timings. No end-to-end gain or measured traffic weights are inferred. There is no new price table or tuned schedule.
- **Recheck.** On CUDA 13.4.59 with fresh routes, eight of ten losses came from forcing the eight-warp Down at K512 on Ada. Keep that schedule on its old decoder. There is no new tile. With Down limited to four warps and GateUp limited as above, CUDA 12.8.93 gives 1.06914× over 540 cases (539 faster, 362 at least 1.05×). CUDA 13.4.59 gives 1.06424× (538 faster, 352 at least 1.05×). Its two losses are 0.22 and 0.44 percent at T3 in the plain layout on RTX 4090.
- On our boards (decision 415): kept on RTX 30 and later. Served with decisions 414, 416, 418 and
  419: +1.2 % with one chat and +2.1 % with two, `exact`, Qwen3.6 35B UD-IQ3_XXS on an RTX 3090.

### Check each sparse draft with a dedicated warp

- **Regime.** Sparse DFlash2 acceptance at 5 through 15 draft steps, target support through 32
  and 16 proposal ids.
- **Counted law.** One lane per step currently serializes up to 32 target reads and 16 proposal
  reads from different columns. The finishing CTA contains at least 16 warps. One warp per step
  can look up both probabilities in parallel. The earliest failed acceptance still determines
  the first rejected position and the final warp keeps its existing correction calculation.
- **Prediction.** Expect 10 to 30% off the grouping and acceptance kernel for sparse
  verification with target support 20 or 32. Report shorter supports and extents separately.
- **Check.** Compare all distribution and token bits, states and counters. Check the accepted
  prefix and terminal membership independently, poison unused columns and check deterministic
  rejection cases. Require exact results and at least 5% paired speedup on multiple GPUs in the
  stated regime. Report slower cells and controls separately.
- **Measured.** Confirmation on 8 GPUs gave 27.502 to 25.308 us, 1.086x paired and 1.074x
  against the faster stock repeat. 235/336 primary cells reached 1.05x, 0 were slower. The
  lowest primary ratio was 1.003x on RTX 5080 at `131072_1_7_0_32`. Other confirmation groups
  include accept 0.971x (84/96 slower, minimum 0.891x), filter-support 1.011x (24/96 slower,
  minimum 0.909x), narrow 1.026x (15/256 slower, minimum 0.982x), reject 1.020x (31/96 slower,
  minimum 0.923x), short-control 1.056x (2/176 slower, minimum 0.994x), singleton 1.014x
  (37/256 slower, minimum 0.947x).

### IQ2_S fragment Down at four row warps, one K warp

- **Regime.** Eight-slot A16 jobs, native BF16, K512, full 64-row CTAs. Four 128-value steps select schedule 3 in narrow decode, including R8 GateUp followed by A16 Down. Decision 415 handles the separate split-K tile. Decision 401 supplied the shared short loop for IQ2_XS.
- **Count.** The CTA reads 64 × 2 × 82 = 10,496 weight bytes and stages a 4 KiB grid expanded to 8 KiB. It issues 128 × 4 × 2 × 8 = 8,192 table lookups. Pair two consecutive K steps before arithmetic and join high-index bits for groups j and j+2 together. Preserve both FP32 accumulation order and the full grid.
- **Forecast.** The pre-run kit predicted 1.10–1.25× over the deployed decoder and a possible further 0–8% from compact staging. Require ≥1.10× on at least two GPUs, identical output and independent weights before promotion. Compact staging and the extra overlap variants did not reliably justify their extra code. Freeze B before holdout.
- **A/B.** The screens use Qwen4 35B-A3B UD-IQ2_XS blk.12. Holdout uses UD-IQ2_XXS blk.28, generated BF16 inputs and top-8 assignments. Run *bash run.sh 86 13 59713* with the native target. Thirteen alternating ABBA/BAAB quartets per cell. Direct T1–64 gives 1.155/1.136/1.122/1.238× on RTX 3090/4070 Ti/4090/5080, 208/208 above 1.05×. The 52 relocated-device cells give 1.306×. B reaches 0.968× of the fastest experimental arm in each cell. U (paired high words plus explicit activations) gives a further 2.0% pooled direct, losing on 5080 and requiring a separate loop. No real router or end-to-end rate is measured.
- **Cost.** CUDA 13.4.59 adds 35,072/34,176 instruction bytes for direct and relocated SM86/120a, retaining 83/83 existing kernels on each and 81/81 on SM75. No new plan or weight representation.
- On our boards (decision 414): kept. Served together with decisions 415, 416, 418 and 419.

### Join the IQ3_S A16 gate index at the gather

- **Regime.** Decision 377, exact streaming GateUp with native BF16 on Ampere. One eight-warp K split, one subtile, two or three full 1,024-value rounds. This covers the 32 IQ3_S trunk GateUp pairs of the pinned Qwen4 35B-A3B UD-IQ3_XXS. It leaves short R8 decode, the wide prefill tiles and Down alone.
- **Count.** At K2048, 256 threads × 2 steps × 2 sets × 2 rows give 2,048 runs. Each uses eight indices. U gathers the low bytes of 0/2, 1/3, 4/6, 5/7 directly into pairs with their high bits. Eight byte permutes per run instead of six followed by four in the simpler paired-index control P. Relative to the shipping scalar bit joins, the SM86 MSVC build counted 1,096 → 1,040 static instructions per direct kernel and 120 → 108 registers.
- **Forecast.** Pre-expanding the table was expected to return 1.05–1.14× and failed, 0.933× on RTX 3090. The direct gather forecast was 1.05–1.10× on Ampere. The pilot ran 1.048/1.066× on RTX 3070/3090. A new seed returned 1.076/1.081/1.075× on RTX 3070/3080/3090 but 1.008/1.011× on RTX 4090/5080. Freeze U before the separate layer 23 holdout. Require exact bytes and ≥1.05× on at least two boards both over the model-like spread and over all direct patterns.
- **A/B.** The review kit command is *bash run.sh 86 13 59473*. Real layer 23 weights, synthetic top-8 assignments and BF16 inputs, 13 alternating quartets per cell. The direct T1–64 holdout gave 1.079/1.078/1.071× on RTX 3070/3080/3090, 108/108 cells faster and 88 at least 1.05×. The model pattern gave 1.087/1.084/1.078×. Relative to the fastest per-cell experimental alternative, U gave 0.991/0.987/0.990×. The X control also changes scale arithmetic. The RTX 3070 T3 absolute timings drifted. Restricting the diagnostic to within-quartet pairs with ≤2% spread gives 1.07616× pooled, versus 1.07612× unfiltered. The RTX 3080 K4096 T4 synthetic control lost 13/13 quartets (0.98845×). Narrow the original eligibility to two or three full rounds. No model throughput estimate.
- **Cost.** Two SM86 kernel bodies add 33,920 instruction bytes. All 82 previous bodies remained identical and SM89 added none. No new plan, weight layout, device fact, reduction order or route-table entry. A test extends the existing FP64 and relocated-byte fixtures to a third complete round.
- On our boards (decision 416): kept on RTX 30. Served together with decisions 414, 415, 418 and
  419.

### Share the Q8 Down norms inside the output warp

- **Regime.** Qwen4 HC Down on the serial tensor path, 1–8 columns, sixteen 512-value K slices,
  a 32-row block. UD-IQ2_S has Q8 Down paired with Q6_K Up. Also used with Q8 Up. This is separate
  from the two-output ticket at sixteen columns (363). The int8, wide and PDL paths do not change.
- **Law.** The last CTA in each row group used a block-wide exchange of four inverse norms per
  column before its loop over sixteen dots. One warp holds all four streams for up to eight
  columns. Issue the sixteen reads before normalization. Let each active warp compute the norms,
  broadcast them by column, and fold the same FP32 FMAs. Each CTA writes its dots to the scratch
  buffer directly, saving one barrier and a shared round trip. Target three resident CTAs.
- **Prediction and refutation.** The initial forecast was 6–14% if the ticket serialized the
  loads. Require identical bytes and a geometric mean of at least 1.05× vs the shipping kernel.
  The two-CTA attempt lost up to 7.1% on RTX 3060. The final confirmation requires 1.05× over
  the faster of stock and register-only controls and a positive mean on each tested board.
- **A/B.** New seed 82327, CUDA 12.8.93, thirteen shuffled forward/reverse pairs, 32 rotating
  copies of Qwen4 35B-A3B UD-IQ2_S layer 20 with generated input. RTX 3060/3070/3080/3090,
  4060 Ti/4070 Ti/4080 SUPER/4090. Down 1.09734× vs stock, 58/64 at least 1.05×, and
  1.05518× vs the best of stock and two alternative register limits per turn. The same calls
  including Q6_K Up from #2454 gave 1.06236× vs stock Down with that same Up. Repeated Down
  gave 1.10598×. All output and intermediate buffer checks passed. No served claim.
- **Cost.** Four additional kernels and the shuffle helper add 80,640 device text bytes per
  SM86/89 build, unchanged workspace. All existing device text matched on SM75/86/89/120a.
  [Source, raw timings and exclusions](https://github.com/Brontir/NInferno/tree/55fbda573f301ca1187e642969f738d861224e83/review/cuda-b50-hc-early-slices).

**On our boards** (decision 417): served in `exact`, +6 % with one chat and +8 % with two on an RTX 3060,
4070 Ti SUPER and 5070 Ti, texts the same to the byte. Kept.

- On our boards (decision 419): kept on RTX 30 and 40. Served with decisions 414 and 415: +0.7 %
  with one chat and +0.9 % with two, `exact`, Qwen4 35B UD-IQ3_XXS on an RTX 4090.

### A prompt's router with x staged once a CTA

- Regime. The BF16 router of a wide call whose sums go through K in one order (the prefill
  schedule): 256 or 128 experts, 9 to 512 tokens, every board with BF16 tensor cores. The next
  turn of a chat is such a call in each of 40 layers.
- Law. A step of this router is 32 values, so a K of 2,048 is 64 steps. Its weights were asked for
  sixteen steps ahead, x in the step that used it. Each step waited a round trip to memory of
  about 0.5 us: 33 to 40 us a call however narrow it was.
- Prediction, written before the bench. Copy the 8 or 16 columns of a CTA over the whole K into
  shared memory first and ask for weights eight steps ahead: 6 us at 32 tokens on an RTX 4090 and
  4070 Ti SUPER, and 40 percent less on a full chunk. Required: the register MMA's bytes at every
  width.
- Result. The bytes are the same. At 32 tokens 14 to 16 us, so the prediction was too good by a
  factor of two and a half. On a full chunk it loses, since a narrower tile reads every weight more
  often. Kept while the grid is one wave of the board's SMs (8 columns) or two (16 columns), which
  holds for both shapes on three boards (decision 411).

### Walk two transition columns per warp instruction

- **Regime.** Selector lattice path reconstruction at five to fifteen steps, up to eight
  independent sequences.
- **Counted law.** A transition table row holds sixteen ranks. One warp can fetch adjacent rows,
  write both probability vectors together and assign one lane per final draft id. This removes a
  dependent id shuffle per step and replaces sixteen scalar stores with one coalesced store.
- **Prediction.** Expect 15 to 30% off the existing path kernel on the routed suffix. Compare a
  staged and a streamed version to guard against longer register lifetimes.
- **Check.** Time only the final path stage. Test the serial path and the exact selected
  transition probabilities for all lengths 1 to 15. Use poisoned unused ranks and keep short
  controls separate. Reject the staged version if the streamed one wins. Require exact results
  and at least 5% paired speedup on multiple GPUs in the stated regime. Report slower cells and
  controls separately.
- **Measured.** Confirmation on 7 GPUs gave 2.850 to 1.884 us, 1.513x paired and 1.506x
  against the faster stock repeat. 296/308 primary cells reached 1.05x, 5 were slower. The
  lowest primary ratio was 0.986x on RTX 5090 at `16_256_5_2_0`. Other confirmation groups
  include small 0.954x (57/112 slower, minimum 0.705x).

### Stage two activations for a paired IQ2_S fragment gate

- **Regime.** Fast R8 GateUp on SM120, direct complete row tiles, three
  to eight planned slots, K and activation leading dimension 2048. Keep
  the two four-slot folds. Issue two complete K rounds in order, one
  32-value packet per lane per round. Two rows of 64 packets need a
  single wave of 128 copies. They use 8704 shared bytes with the grid
  instead of 13312 on the paired eight-slot entry. At 54 registers per
  thread nine CTAs fit per SM instead of seven.
- **Before timing.** The forecast in the replay for the fixed-width
  candidate was 1.07–1.19× at three and four tokens and 1.04–1.12× at
  five through eighty, against the faster of ordinary and paired.
  At two tokens the earlier pilot missed. Keep the prior entry there.
- **Measured.** Whole-program CUDA 13.4.59, generated top-eight assignments,
  Qwen4 35B UD-IQ2_XS layer 24 and Qwen3.6 35B MTP UD-IQ3_XXS layer 16.
  Geometric means for uniform picks across 256 experts, T3–4 / T5–80,
  are 5070 Ti 1.204× / 1.125×, 5080 1.087× / 1.036×, 5090 1.084× / 1.074×.
  With pools of 256, 48 and 8, 195/234 reached 1.05× against the faster of ordinary and
  paired. No aggregate loss. Minimum 1.011×. All 6,162 full-output device comparisons
  matched.
  A register limit alone gained just 2.3–2.6% on uniform IQ2_S jobs.
  The earlier RDC gains did not carry over. The IQ3_XXS pilot had
  small losses, so it stays on its current kernel. These data cover
  GateUp alone with generated inputs.
- On our boards (decision 418): kept on RTX 50. Served with decision 414: +1.4 % with one chat and
  +1.2 % with two, `fast`, Qwen4 35B UD-IQ2_XXS on an RTX 5070 Ti.

### Compact parity on eight-slot IQ2_XXS Down

- **Regime.** Exact register MMA, native BF16. K512, single eight-slot subtile,
  unit row step and complete rows. W4×1 keeps the ordinary K order and W1×4
  the invariant split. At T1–32 the first screen used Qwen4 35B-A3B UD-IQ1_S
  blk.8. Of the 40 trunk banks, 32 use this Down encoding.
- **Count.** 8,448 unique weight bytes per W4×1 CTA. Four steps, two
  rows per lane, eight groups and 128 threads give 8,192 signed lookups.
  W1×4 has 2,048 lookups. Each CTA precomputes the 128 parity patterns
  once and reads a single 256-word level table. Expand one half on use.
  Apply the sign with the two byte permutations that produce BF16.
- **Frozen estimate.** 1.15–1.40× over the existing decoder, 1.04–1.09× over
  simple transfers from #2445 and #2471. Require byte equality and 1.05×
  on multiple devices. Confirmation predicted at least 1.20× and 1.08×
  on rotating direct W4×1 and W1×4 after the screen. Keep the planner.
- **A/B.** Against d95532225, alternating ABBA/BAAB graph replay. Screen
  on RTX 3070, 3090, 4090, 5080 with seven quartets gave 1.419×
  and 1.130×. The first route exceeded the forecast and the
  second missed it. The split CTA amortizes its table over fewer groups.
  No Nsight Compute counter attribution. Held-out UD-IQ1_M blk.6,
  eleven quartets per case, 3090, 4060 Ti, 4090, 5080
  at T1–64. Rotating direct gave 1.396× and 1.127×.
  Including hot and relocated jobs gave 1.366× and 1.114×. Against the
  strongest transferred control per case the ratios were 1.033×
  and 1.047×. Against the faster of both old reduction orders
  W4×1 gave 1.302×. No output mismatches in 14,512
  comparisons. These are isolated kernel timings with real weights and
  generated BF16 inputs and top-8 assignments.
- **Decision.** Proposed for both existing eight-slot orders. R8, prefill,
  other codecs and uncovered shapes keep their implementation.

On our boards (decision 427): kept. Qwen3.6 35B UD-IQ1_M in `fast` on an RTX 3060 gains 6.4 % with one
chat and 8.8 % with two.

### Pair IQ4_NL code loads in the unsplit MoE Down schedule

- **Regime.** The short MoE gap next to the split-K entry below. Gemma 4
  26B UD-IQ3_XXS uses IQ4_NL Down in 29/30 banks. The speed profile
  chooses four warps over rows at K704, six K visits in the stock decoder.
  One job of up to eight slots, direct aligned experts, native BF16.
- **Count.** 64 × 22 × 18 = 25,344 unique weight bytes per active CTA.
  The generic loader sees the half-step tail on every visit. Issue eleven
  complete pairs instead. An aligned 64-bit load per lane covers a whole
  32-byte sector per quad. Two 32-bit instructions touch that sector
  twice. Exchange one word with the XOR-1 partner per row and pair. Keep
  two m16n8k16 instructions per scale and the original 22 FP32 FMAs per
  element. This changes load requests and issue cost, no DRAM byte claim.
- **Frozen forecasts.** 1.10–1.35× against the generic schedule, 1.05×
  against the faster of both existing schedules. The paired preload
  screen expected 5–12% on Ada over its two-visit predecessor. That
  prediction failed. Its full register unroll Q measured
  0.944× against current on a 4090. A shared table Z gave
  1.226× on a 3090. Require identical bytes and at least 5% over
  the stronger production timing on multiple boards. Preserve the split
  schedule's different order. No schedule choice by timing.
- **Test.** Real UD-IQ3_S layer 22, H2816, 128 experts, synthetic top-8
  jobs and activations, T1–64, eleven alternating ABBA/BAAB samples per
  cell. Four SM86 boards (3060/70/80/90). The Z confirmation expected
  1.10–1.22×. It gave 1.206× across direct cases. Q instead gave
  1.304×, with 1.281× over current for rotating spread and uniform,
  1.161× over the faster stock median, 98/104 at least 1.05×.
  Recheck Q's integrated guard on 3070/90, repeat on 3090 and add a 3060. Forecast
  1.10–1.30× rotating. Actual 1.281×, 1.131× against
  the faster order. No byte mismatches. No end-to-end speed claim.
- **Scope.** The existing native BF16 paired-step architecture range
  only. The 5080 lacked a 5% lead over faster stock in its screen.
  Other widths, stages and geometries retain their implementations.

On our boards (decision 430): kept on RTX 30. Gemma 4 26B UD-IQ3_XXS in `fast` on an RTX 3090 gains
1.7 % with one chat and 4.8 % with four.

## The Mamba2 scan by chunks on the tensor cores (443)

- **Seen.** The scan walks a prompt token by token in FP32: 10 to 11 % of a prompt of Nemotron 3.5 30B
  on an RTX 5090. By count 4,096 tokens are 80 us of products and 660 us of shared-memory reads.
- **Idea.** Unrolled over 32 tokens the recurrence is four matrix products of BF16 operands; the state
  and the factors that decays scale enter as two BF16 terms each.
- **Prediction.** 1,058 us to 250 or 300 for 4,096 tokens on the RTX 5090.
- **Measured.** 1,032 to 333 us there, and a quarter of the time on RTX 3090, 4060 Ti, 4070 Ti SUPER and
  5070 Ti. Decision 443.

### One tile for a prompt's i-quant gate and up, joined or a half at a time

Files: `src/ops/moe/moe_iq_prompt_up.cuh`, launched by `moe_gemm_ggml_iq2s_frag.cu`, `moe_gemm_ggml_iq3xxs_frag.cu` and `moe_gemm_ggml_iq3s.cu`.

Problem: a job of 64 slots on the general tile holds two steps of a row for eight column tiles, more registers than a thread has. Decision 384 replaced it for the joined gate and up of IQ2_S. IQ3_XXS, IQ3_S and every pair of banks in two formats still ran it.

Change: the tile of 384 is a template over the decoder and the number of banks (`Sets` 2 for both, 1 for `Stage::Half`). It keeps the planner's jobs, splits one of 64 slots over two CTAs and has one step in flight.

Bytes: every sum adds the same products in the same order; `test_moe_frag` compares them at both edges of a half job and of a whole one.

On our boards (decision 444): kept. Prompts of Inkling 2 Mini UD-IQ3_XXS gain 6 to 8 % on an RTX 3090,
an RTX 4070 Ti SUPER and an RTX 5070 Ti.

## Retain short BF16 rows through the reduction for two FP8 terms

- **Regime.** The quantizer of decision 441 before row-scaled FP8 projections on
  the two-term route. In particular K2688 and K4096 of Nemotron 3.5.
- **Law.** The second read of a row after the block barrier costs one more 64-bit
  load for every four elements. Four such values per thread cover up to 4096 inputs.
  Keep them in registers. Larger rows still stream. Use the existing warp reduction
  for nonnegative magnitudes at both levels.
- **Prediction.** 10 to 30 % more quantizer throughput at 256 tokens and above,
  little for short calls. Compare each change alone and an eight-load bound.
- **Measured.** On RTX 5060 Ti, 5070 Ti and 5080, 1.425 times at K2688 and 1.143
  at K4096 across two runs, with 25/25 and 20/25 cases over 5 %. The short calls
  also improved. The low point was 0.952 times at K4096 and 4096 tokens. With
  the Store projection included those two widths saw under 1 % on average.
  The larger bound cost more at K2688. Keep the four-load limit.

## Two E4M3 terms for a 16-bit activation (441)

- **Seen.** A prompt's row-scaled FP8 matrices of Nemotron 3.5 30B NVFP4 run on the register MMA
  with BF16 activations: 19 % of a prompt on an RTX 5090.
- **Idea.** A BF16 value has eight significant bits and an E4M3 code four. Under a token scale that
  is a power of two, a code and the code of what it leaves, sixteen times as large, are the value
  itself. The products run at twice the BF16 rate.
- **Prediction.** Half the time a call, 9 to 10 % of Nemotron's prompt.
- **Measured.** 43 to 54 % less a call on an RTX 5070 Ti; the outputs differ from the BF16 ones by a
  rounding here and there. Decision 441.

## One run of activations for IQ2 on the 32-column prompt tile

- **Seen.** The wide tile keeps eight steps at 32 columns. Each IQ2 grid index yields eight
  magnitudes. Its lookups can cover a shorter lookahead.
- **Idea.** Hold four steps on IQ2_XXS, IQ2_XS and IQ2_S at 32 columns. Load the next three after
  consuming the current products and the fourth as the run starts. Keep IQ3, 64 and 96 unchanged.
- **Prediction.** 1.04–1.08x on IQ2_XXS and 1.06–1.18x on IQ2_XS and IQ2_S against the selected
  32-column schedule on Qwen3.8 27B's SSM output with residual addition.
- **Measured.** Isolated Qwen3.8 27B ordinary passes on 4 GPU types with pinned weights and
  generated activations. 1.136x geometric mean against the selected width (0/51 slower). 27/51
  cleared 1.05x against all three stock widths and the stock repeat on 4 boards. The strict
  comparison lost 19/51. Byte checks passed.

## IQ2 formats on the wide prompt tile (445)

- **Seen.** Dense IQ2_S, IQ2_XS and IQ2_XXS matrices of a prompt run on ggml's int8 kernel; decision 135
  left them there. They are 10 % of a prompt of Glimmer 1.5 30B on an RTX 4070 Ti SUPER.
- **Idea.** IQ3_S's codec with a table of half entries of the grids as FP16 pairs, 4 to 16 KiB a CTA.
- **Prediction.** 20 to 25 % less a call.
- **Measured.** At 1,024 tokens 26 to 43 % less for IQ2_S and IQ2_XS and 14 to 25 % for IQ2_XXS on RTX
  4060 Ti, 4070 Ti SUPER and 5070 Ti. Decision 445.

## Adjacent NVFP4 runs on the 32- and 64-column prompt tile

- **Seen.** Each lane reads two adjacent eight-byte code runs separately. The shared projections of
  Nemotron 3.5 Lightning 30B NVFP4 both end on a half superblock.
- **Idea.** Issue an aligned 16-byte load per pair. Widen scales in pairs, decode E2M1 bytes with
  the native conversion where available and a 1 KiB table otherwise. Preserve the FP16 products.
  The extra live codes did not pay at 96 columns.
- **Prediction.** 1.05–1.10x on many 32- or 64-column shared Up and Down projections against the
  selected schedule. Other stock widths may still win.
- **Measured.** Isolated Nemotron 3.5 Lightning 30B real shared projections on 6 GPU types with
  pinned weights and generated activations. 1.081x geometric mean against the selected width (0/110
  slower). 56/110 cleared 1.05x against all three stock widths and the stock repeat on 6 boards. The
  strict comparison lost 15/110. Byte checks passed.

## NVFP4 on the wide prompt tile (446)

- **Seen.** Where W4A4 does not run, a prompt's dense NVFP4 matrices took the int8 tile of 64 by 64 or
  the register MMA on 16 bits: 18 % of a prompt of Nemotron 3.5 30B NVFP4 on an RTX 5090.
- **Idea.** An E2M1 code is an FP16 value whose low byte is zero: three byte permutes decode four, and
  the wide tile multiplies them on 16-bit activations.
- **Prediction.** As fast a call as Q4_K's on the same tile.
- **Measured.** 1,024 tokens of `[4096,4096]` in 487 us for 865 on int8 on an RTX 4060 Ti and 111 for
  246 on an RTX 5090. Gemma 4 12B NVFP4 reads a prompt 58 to 83 % faster on RTX 3090 and 4090. Int8 for
  Nemotron's shared experts was dropped: past what `fast` may lose. Decision 446.

## A prompt's experts in FP16 (447)

- **Seen.** The experts are 63 % of a prompt of Inkling 2 Mini UD-Q4_K_M on an RTX 3090 and 59 % on a
  4090. Its NVFP4 banks run on the 16-bit register MMA, those of Q4_K and Q5_K on int8.
- **Idea.** The dense wide tile's arithmetic on the grouped jobs: FP16 products and sums of weights
  below a power of two a row and activations below one a token, 256 values of K summed apart. The
  activation is prepared once a token, and a job gathers its tokens from that copy.
- **Prediction.** 30 to 45 % less a call than today's kernels, 11 to 15 % more prompt tokens a second.
- **Traps.** The file compiles without RDC: with it ptxas spills around every warp barrier. The
  activation loops over its outputs: spelt out, they overflowed the instruction cache and cost 15 %.
  An NVFP4 row's factor is found once: its division saves every register of the loop around it.
  A wide call pays 5 % for a load that helps a short one.
- **Measured.** At 2,048 and 4,096 tokens 25 to 41 % less a call in NVFP4, 31 % in Q4_K's gate and up
  and 8 to 14 % in its Down. Prompts of Inkling 2 Mini and Qwen3.6 11 to 21 % faster. Decision 447.

## The same tile for experts of one to three bits, and int4 on RTX 50 (470)

- **Seen.** In the files for 12 and 16 GB the gate and up in IQ2_S takes 24 to 33 % of a long prompt,
  the Down in IQ3_S 11 % (RTX 4070 Ti SUPER). They run the 16-bit register MMA with FP32 sums, or int8.
- **Idea.** The grouped tile of 447 reads the dense tile's codecs as they are, a codebook in the CTA's
  shared memory. Banks in fragment order get a reader of their own, with the same values of K a step
  for the published order.
- **Prediction.** 20 % less for IQ2_S at 4,096 tokens, 10 % more at 32.
- **Traps.** The codebook of IQ2_S and the sums take 62 KB, over the 48 a kernel has unasked. Q6_K and
  Q8_0 win at 4,096 tokens or are level, and lose up to 70 % at 32. An early load of the next
  superblock helps IQ3_S of 104 bytes on sm_89 and hurts the smaller ones.
- **Measured.** IQ2_S 43 to 46 % less at 4,096 tokens and 8 to 25 % less at 32. Prompts of Gemma 4,
  Qwen3.6 and Inkling 2 from 1,000 tokens on 11 to 30 % faster. Decision 470.

## Three columns of the vector kernel bounded to 72 registers on Volta (454)

- **Seen.** `ggml_vec`, the runtime-K plain instance, sm_70: 35.6 us a kernel at three columns and 30.0
  at four, in a trace of Qwen4 35B UD-IQ3_XXS on a Quadro GV100. nvcc 12.8 gives three columns 80 to 128
  registers, three to six CTAs an SM, so the larger matrices fill the board twice.
- **Idea.** The twin that four columns have: bounded to seven CTAs, 66 to 72 registers, no stack, the same
  bytes.
- **Prediction.** About 30 us a kernel, 2 % of a step of Qwen4.
- **Measured.** Qwen4 gains 0.2 to 0.5 %, a quarter of that at most. The dense models gain more, for the
  vector kernel is most of their step: Qwen3.5 9B 3.7 %, Gemma 4 12B 1.1 %. Qwen3.5 4B loses 0.8 %.
  Decision 454.

## Read the Mamba2 prompt scan's B in both directions from one plane

- **Regime.** Decision 443, BF16 tensor-core scan, N128 P64. The
  23 Mamba layers of Nemotron 3.5 Lightning 30B use H64 G8.
- **Law.** The state update needs B transposed. Writing an 8 KiB
  transposed copy takes 16 shared stores per thread. For a fixed token
  the even rows have a stride of 32 bank words. The swizzle selects
  just four banks for 32 addresses. The odd rows have the same cost.
  Read the original B with ldmatrix.x2.trans instead.
- **Prediction.** 12–30 % faster at 256–4096 tokens. Require 5 % on
  two cards and exact Y and state bytes. A separate X layout may add
  0–10 %.
- **Measured.** RTX 3090, RTX 4070 Ti, RTX 4080S, RTX 5070 Ti, RTX 5080, long rows at H64 G8 B1,
  geometric means of paired speedups 1.185× cold,
  1.207× warm. Across 180 cases including other shapes,
  1 fell below parity with a 0.974× minimum. Reserving the old
  shared allocation in the pilot gave 1.201× against 1.201×
  with the smaller one. The gain is from the removed stores. These
  are kernel measurements.

## Stage the scaled X and mix planes separately in the Mamba2 scan

- **Regime.** On top of #2523, chunked BF16 MMA with P64 N128,
  T≥32 and ordinary prompt routes. Nemotron 3.5 Lightning 30B
  runs H64 G8 with FP32 state.
- **Counted law.** Spend 8 KiB to separate H from scaled inputs
  and another 128 bytes for warp zero's 32 decay factors. This
  cuts a block barrier. Pair the two BF16 stores to each mix and
  scaled X plane, transposing mix on read. Expect 5–10 % for the
  barrier alone, then 3–6 % more for the X pairs if store issue
  limits throughput. Keep the 44 MMA instructions and rounding.
- **Measured.** The barrier alone gave at most 3.1 % in the
  first long screen. Pairing scaled X added about 1.5–3.4 % to
  separation with shared decay and paired mix. Against #2523 the
  combined T4096 cold gains were 11.0 %, 8.0 %, 5.6 % and 5.2 %
  on RTX 3090, 4070 Ti, 5070 Ti and 5080. Of 160 cold and warm
  comparisons, 85 reached 1.05× and 7 fell below parity, all at
  T33 or T64. Minimum 0.960×. Byte comparisons included all
  three state types. Times are for the scan alone.

## Read four state entries per shared load in the token-ordered Mamba2 scan

- **Regime.** Decision 443 leaves invariant prompts on the token-order
  scan. N128, e.g. the 23 Mamba layers of Nemotron 3.5 Lightning 30B.
  Include General after checking the partial tiles.
- **Law.** In eight tokens each warp issues 256 shared B and C loads
  for 384 FP32 arithmetic instructions. Lay out four successive
  per-lane entries contiguously. This is a permutation of the 32
  producer banks. Each consumer needs 64 vector loads. The FMA and
  reduction order and shared allocation stay the same.
- **Prediction.** 8–20 % faster at 256–4096 tokens if shared issue
  limits the loop. Compare packed BF16, paired FP32 and two-wide
  vectors. Require byte agreement and 5 % on two cards.
- **Measured.** RTX 3090, RTX 4070 Ti, RTX 4080S, H64 G8 B1, 256 tokens or more,
  geometric means of paired speedups 1.515× cold,
  1.526× warm. Of 174 timed cases 0 fell below
  parity. The minimum was 1.000×. These are isolated scan calls.
  The default tensor-core prompt path keeps its existing code.

### Read short static Inkling 2 filters as a single group

- **Regime and cost.** WFI03 left T1–7 on one iteration per token.
  In-place stores separate the next token's reads from the preceding
  loads. With one group of four or seven columns there are no such
  intervening stores. At C=1024 for each of K and V or C=2304 for a
  single filter, 128 threads expose 16 or 18 CTAs per sequence (8 or
  9 before). No new reduction or alignment assumption.
- **Prediction before timing.** Expect 5–20% over the paired and
  residual paths at T3–4, 0–10% for T1. Require byte-exact results,
  ≥1.05× on multiple boards and investigate repeated losses over 3%.
- **Revision after screening.** Four-column read-ahead hurt dynamic
  K/V, especially on Blackwell. One static group with no continuation
  was faster at T5–7 than extending the normal eight-column loop.
  A separate T1 body lost at B8 on a second 4080 S run. Keep dynamic,
  T1 and T≥8 on their old launchers.
- **Measured.** Production dispatch against 67c01e161, CUDA graph
  ABBA/BAAB, nine paired samples per cell, FP32 filters from Inkling
  2 Mini UD-IQ3_XXS blocks 12 and 17 and generated BF16 inputs.
  Geometric means of cell medians for B=1,4,8 and five static calls.
  On RTX 3090, 4060 Ti, 4080 S and 5080, T3–4 gained 26.6%, 16.3%,
  19.0% and 26.7%. T2–7 ranged from 1.029× to above 1.4×, with
  356/360 cells above 1.05×. Unchanged T1 averaged 0.998–1.001×,
  minimum 0.956×. All final 996 byte checks passed, including complete
  BF16 state and untouched regions. Isolated kernels only.

## Keep the private DeltaNet residual and Delta in warp registers

- **Regime.** Existing private DV32 and DV64 prompt recurrence
  after #2486. Qwen4 and Qwen3.6 35B-A3B have 16/32 heads,
  the 27B geometry has 16/48. Keep all six schedules.
- **Counted law.** Each warp owns a complete 16 by 8 solve. Its
  four FP32 values per lane can become TF32 B columns with two
  shuffles per pair. Repeat for Delta and use transpose_values
  for the state update. Removes eight shared stores and twelve
  shared reads per lane per tile, plus warp waits. Expect 5–12 %
  if the extra dependencies cost less than the round trip. Test
  both transformations separately and reserve the old bytes too.
- **Measured.** Across Q16 H32 T≥256 FP16 prompts, the geometric
  means against the fastest equivalent launch were 1.067×, 1.048×,
  1.060×, 1.048× and 1.054× on RTX 3090, 4060 Ti, 4080S, 5070 Ti
  and 5080. H48 was nearly flat on Blackwell. Of both geometries'
  100 comparisons 56 reached 1.05× and one fell below parity.
  The minimum over 374 selected private launches of all state
  types was 0.961×. Changing the shared reservation alone explains
  little. These measurements cover the recurrence only.

### Keep short inverse attention folds in the rotating warp

- **Regime.** K8V4 and NVFP4 D256 inverse row merge up to four split slots, with at least three query rows per SM. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  common/causal_merge.cuh at 4f786813b. This is a kernel claim only. No mix weight is assumed.
- **Law.** The single warp can keep all eight columns per lane through the
  Hadamard transform. At least three such CTAs per SM are needed to
  mask the longer individual load dependency. An initial sweep under
  one row per SM lost up to 9%. Keep that grid on the staged CTA.
- **Prediction.** 0.60 to 0.85 of the old stage time on filled grids. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 4642 target cases, median stage time moved from
  5.2480 to 2.6880 us. The geometric mean paired speedup was 1.975x.
  The confirmation ranged from 1.517x to 2.391x per GPU.
  4567 cases cleared 1.05x, 10 lost and the weakest reached 0.760x.
  Both arms passed the independent reference and byte checks.

### Combine the short static K/V filter and Inkling 2 attention preparation

- **Regime and cost.** For T1–7 at D128 and relative width 16, avoid
  a launch and 8192 logical bytes per column with eight K/V heads.
  Keep the intermediate BF16 rounding and original warp sums. Store
  one filtered head in shared memory (at most 3584 bytes). Q and
  relative stripes run independently. Keep dynamic and long calls.
- **Prediction before timing.** Expect 1.15–1.65× over the two
  kernels at T1–4 B1 and 0.95–1.35× at T7 B8. Require exact output
  and state, gains above 5% on multiple boards and follow up on
  repeated losses above 3%.
- **Revision.** Grouping the filter CTAs by sequence reached only
  0.785× and 0.787× on RTX 4060 Ti at T7 B4. Listing all long CTAs
  first across sequences reached 1.258× and 1.256× on the same pair.
- **Measured.** Against db7fdd607 including the short filter, nine
  paired ABBA/BAAB samples per cell, FP32 tensors from Inkling 2 Mini
  UD-IQ3_XXS blocks 15 and 20, generated BF16 inputs, T1–7 and
  B1/2/3/4/6/8/12/16. Geometric means of paired speedups on 3090,
  4060 Ti, 4080 S, 5070 Ti and 5080 are 1.309×, 1.308×, 1.321×,
  1.386× and 1.383×. T3–4 reaches 1.352–1.402×. All 560 cells
  clear 1.05× and 740 full comparisons pass. Isolated operations.

### Group Inkling 2 controller Down projections without changing the selected split

- **Regime.** On passes 2 and 3 of 12 core layers, each Q/K/V message pair feeds an independent
  N64 K4608 BF16 projection. Four CTAs per Store leave most SMs idle. Issue their twelve CTAs on
  one grid. Keep the chosen reduction order, rounded vectors and the three gain/forget pairs.
- **Prediction.** More than 1.4× for the three projections with one grid. A one-tile variant
  should retain that gain without changing the generic kernel. Require at least 1.05× and no
  regression with the expansions included.
- **Limits.** Three matching unclustered RegisterMma answers only, 1×8 or 1×16 warps with one
  M and N tile, native BF16, T1–8. Other schedules and the later FFN controller stay separate.
  The Q8 fixture that sets the product launch census is unchanged.
- **Measured.** Layer 16 of Inkling 2 Mini UD-IQ3_XXS, fresh BF16 inputs, 24 visits per graph.
  RTX 3090, 4060 Ti, 4080 Super, 5070 Ti and 5080, T1–8. At eight K warps 3.62–4.46× for the
  projections, 1.92–2.56× including paired expansions. At sixteen, 2.66–3.74× and 1.50–2.11×.
  The unclustered settings were exercised explicitly. This is no measurement of serving speed.

## A single final CTA for 33 to 64 DFlash2 candidate lists

- **Use.** Qwen DFlash2, full or reduced proposal head. Merge the sixteen best scores
  per producer list, ordered by score then local ID. Translate IDs only after reduction.
- **Prediction.** A full head with 1,940 lists needs three launches, of 61, two and
  one blocks per column. A final CTA with 512 threads can merge all 61 lists without
  the two-block launch or its global loads and stores. Estimate 8 to 23 % on the warm
  merge at 8 to 32 columns. Avoid doubling the earlier CTAs and losing occupancy.
- **Measured.** Across eight boards, a median 11.47 % on the warm 1,940-list chain
  and 5.28 % after clearing L2. At 2,048 lists and 24 to 128 columns, 4.98 % and
  1.87 %. On the 61-list final stage alone, 41.85 % warm. Doubling the width of
  every level slowed 22 of 40 long pilot cases. Keep 256 threads up to 32 lists and
  at every intermediate level, 512 only for the final 33 to 64. No projection timing.

## A register transpose for projected top-16 candidates

- **Use.** Form one list per 1,024 projected BF16 logits for DFlash2.
- **Prediction.** Moving the lowest two bitonic levels into registers and exchanging
  two lane bits with two register bits saves 24 of 52 shuffle comparisons or moves.
  Budget 5 to 20 % on wide vocabularies after extra selects, less on tiny grids.
- **Measured.** Across seven boards, 18.74 % at 32,768 rows and up in 420 cells
  including cold calls, 4.13 % at 4,096 rows. Seven of the full 728 cells fell below
  parity. The worst was a cold 1,023 by 8 on Turing, a ratio of 0.956 with a median
  absolute deviation of 0.130. Keep the strided loads and the existing shared
  reduction. Adjacent loads and a warp reduction had no consistent extra benefit.
  Timings cover only the producer, before the merge and after the projection.

## A single winner for a greedy bounded head

- **Use.** The Q6-bounded BF16 head needs just one seed per greedy column.
  Each of 256 threads used to count all the thread winners above it.
- **Prediction.** Reduce eight warp maxima with the existing signed order.
  Publish them at the barrier for the norm. Expect 6 to 18 % for a single
  seed, near parity for multiple seeds. A second pilot reduces groups of four
  during the initial scan, independently of the seed count.
- **Measured.** Five BF16 boards, 450 of 450 warm single-seed cells over 5 %.
  Median 25.43 % plain, 14.17 % with suppression and a softcap. After a cache
  scrub, 15 % and 8.82 %. Multiple seeds stayed at parity in the median.
  Reordering the initial scan lost on Blackwell. Keep the existing scan.
  On the complete four-kernel graph the greedy median changed by only 0.12 %.
  Comparing the bars, norms, seed ids and final logits found no changed bits.

## Scalar trigram windows for the Qwen4 PLE gather

- **Use.** Qwen4 and Flash-Next gather 16 rows per column from three-token
  contexts or histories, dimensions 128 and 160. Explicit row gathers, staged
  files and FP32 output stay separate.
- **Prediction.** Avoid two dynamic loop bounds and replace an unsigned 64-bit
  remainder per warp by the high product and one correction. Expect 5 to 18 %
  for device tables at 256 to 4096 columns and less through mapped host memory.
  Passing reciprocals adds 16 divisions at graph construction, outside CUDA events.
- **Measured.** Mutating kernel arguments slowed the first trial. A fixed template
  with the three token products in registers gave a 39.1 % median gain on device
  across six boards, 742 of 792 cells above 5 %. Mapped IQ4_NL reached 4.34 %
  median, with a noisy 0.875× tree case on a 5080. All measured BF16 bytes agreed.
  The address probe covered 98,304 indices per device including a unit divisor.

## Elide the split GDN convolution tail checks for complete strips

**Forecast.** In Qwen prefill, a four-token stripe already reuses the
three history taps. A full-stripe specialization should remove four
guarded addresses and stores per lane. I expected 5–15 % on long
tiles. Sweeping channel packing, tile width and CTA order did not
find a reliable long-prompt winner. The control after a synthetic
projection was predeclared separately to distinguish producer cache
residency from repeated warm output.

**Result.** Keep the four-position BF16 pair kernel. For even split
channels, T > 32 and T divisible by 4, every tap and store is valid
inside the existing stripe grid. Hoist this fact into its template.
Leave all other routes unchanged. In a second run with freshly
written QKV and Z, T256–1024 gave 1.033, 1.042, 1.099, 1.173 and
1.116× over 1bf0bcb3b on RTX 3090, 4060 Ti, 4080 SUPER, 5070 Ti
and 5080 across the two Qwen geometries. Long calls near the DRAM
limit were often flat. The worst written-input comparison across
both runs was 0.984×. No end-to-end speed is inferred.

## Visit both halves of an IQ2_S prompt superblock together

**Forecast.** In decisions 384 and 444, four warps share the lookup
tables of a 32-column tile. For the joined IQ2_S fragment case, use
the existing paired-index decoder. Once the job is nonempty, use its
last token as a valid source for unstored columns. Unroll the two
K128 visits of a K256 superblock while preserving all scale groups
and their FP32 order. Removing the null predicate and giving the
compiler both halves should save 5–9 % on 64-slot GateUp jobs.
Check against the same scheduler, previous decoder, scale-conversion
variants and ordinary nullable activations. Watch for spills.

**Result.** With block 16 of Qwen3.6 35B-A3B UD-IQ3_XXS, the 64-slot
geometric means were 1.073× on RTX 3090, 1.076× on RTX 4080 SUPER
and 1.053× on RTX 5080. Mixed-format half launches and IQ3 stay
unchanged. The paired scale conversion was faster on some 30- and
40-series shapes but gave back more on the 5080. The proposed
version still spills on all three builds. For the Qwen, Gemma and
Inkling weights across job widths combined, 92/108 ≥1.05×, 0 below parity, minimum 1.0317×.
Revisit if served prompts lose speed or future compiler versions
increase the spills.

### Fold the Inkling 2 single-split sigmoid into the context write

- **Regime.** D128 Inkling 2 Mini attention with one split and a contiguous BF16 gate. The gap map has no isolated row for this attention-side
  operation. Count the issue and latency terms of the production kernel in
  src/ops/inkling2/inkling2.cu at 81784a18b. This is a kernel claim only. No mix weight is assumed.
- **Law.** In the one-split case each warp already has the normalized output
  and knows where to read its own gate. Keep the BF16 conversion and
  fuse only the subsequent multiply. Eliminate the separate read, write
  and full-grid launch, including its dependent trigger.
- **Prediction.** 0.70 to 0.94 on short contexts. Use the unchanged invocation time as the unit in each
  cell. Extra live registers and the graph node floor may erase the saving.
- **Acceptance.** Compare against master at the same shapes in ABBA or BAAB
  order on at least two of Ampere, Ada and Blackwell. Require a paired geometric
  mean speedup of 1.05x or better in the named band on two GPUs, identical
  output bits and an independent oracle. Reject any repeatable regression
  over 3% outside the band. Record outliers and test boundaries.
- **Result.** Across 900 target cases, median stage time moved from
  17.1080 to 16.0853 us. The geometric mean paired speedup was 1.070x.
  The confirmation ranged from 1.058x to 1.085x per GPU.
  521 cases cleared 1.05x, 58 lost and the weakest reached 0.990x.
  Both arms passed the independent reference and byte checks.

### Apply the Inkling 2 sigmoid gate in the split attention join

- **Regime and cost.** With D128 and multiple key splits, a lane
  already owns four final channels. Keep the rounded BF16 context
  in registers and gate it before writing. Save one grid and 12,288
  logical bytes per column at 24 query heads. The observer retains
  the raw context. Keep the separate gate for narrow heads, a single
  split and the prompt tiles.
- **Prediction before timing.** Expect 1.15–1.60× for the pair
  at T3–4 and 1.02–1.15× including attention. Require byte equality.
  Test a smaller gate block and early sigmoid factors independently.
- **Measured.** The late gate beat both alternatives on aggregate
  on three boards. Against 1bf0bcb3b, new bias tensors from Inkling 2
  Mini UD-IQ3_XXS blocks 18 and 23, generated BF16 activations, nine
  paired ABBA/BAAB samples. Geometric means for RTX 3090, 4060 Ti,
  4080 S, 5070 Ti and 5080 are 1.203×, 1.232×, 1.228×, 1.207× and
  1.206×. Of 104 eligible cells, 102 clear 1.05×. At T4 B8 S16 the
  3090 and 4060 Ti reach only 1.046× and 1.036×. Including attention,
  gains are 1.7–3.0%. The observer's isolated ungated join slows
  by 1.5–2.2% on aggregate. All 1060 final byte comparisons pass.

## Read the Mamba2 prompt scan's B in both directions from one plane

- **Regime.** Decision 443, BF16 tensor-core scan, N128 P64. The
  23 Mamba layers of Nemotron 3.5 Lightning 30B use H64 G8.
- **Law.** The state update needs B transposed. Writing an 8 KiB
  transposed copy takes 16 shared stores per thread. For a fixed token
  the even rows have a stride of 32 bank words. The swizzle selects
  just four banks for 32 addresses. The odd rows have the same cost.
  Read the original B with ldmatrix.x2.trans instead.
- **Prediction.** 12–30 % faster at 256–4096 tokens. Require 5 % on
  two cards and exact Y and state bytes. A separate X layout may add
  0–10 %.
- **Measured.** RTX 3090, RTX 4070 Ti, RTX 4080S, RTX 5070 Ti, RTX 5080, long rows at H64 G8 B1,
  geometric means of paired speedups 1.185× cold,
  1.207× warm. Across 180 cases including other shapes,
  1 fell below parity with a 0.974× minimum. Reserving the old
  shared allocation in the pilot gave 1.201× against 1.201×
  with the smaller one. The gain is from the removed stores. These
  are kernel measurements.

## Stage the scaled X and mix planes separately in the Mamba2 scan

- **Regime.** On top of #2523, chunked BF16 MMA with P64 N128,
  T≥32 and ordinary prompt routes. Nemotron 3.5 Lightning 30B
  runs H64 G8 with FP32 state.
- **Counted law.** Spend 8 KiB to separate H from scaled inputs
  and another 128 bytes for warp zero's 32 decay factors. This
  cuts a block barrier. Pair the two BF16 stores to each mix and
  scaled X plane, transposing mix on read. Expect 5–10 % for the
  barrier alone, then 3–6 % more for the X pairs if store issue
  limits throughput. Keep the 44 MMA instructions and rounding.
- **Measured.** The barrier alone gave at most 3.1 % in the
  first long screen. Pairing scaled X added about 1.5–3.4 % to
  separation with shared decay and paired mix. Against #2523 the
  combined T4096 cold gains were 11.0 %, 8.0 %, 5.6 % and 5.2 %
  on RTX 3090, 4070 Ti, 5070 Ti and 5080. Of 160 cold and warm
  comparisons, 85 reached 1.05× and 7 fell below parity, all at
  T33 or T64. Minimum 0.960×. Byte comparisons included all
  three state types. Times are for the scan alone.

## Read four state entries per shared load in the token-ordered Mamba2 scan

- **Regime.** Decision 443 leaves invariant prompts on the token-order
  scan. N128, e.g. the 23 Mamba layers of Nemotron 3.5 Lightning 30B.
  Include General after checking the partial tiles.
- **Law.** In eight tokens each warp issues 256 shared B and C loads
  for 384 FP32 arithmetic instructions. Lay out four successive
  per-lane entries contiguously. This is a permutation of the 32
  producer banks. Each consumer needs 64 vector loads. The FMA and
  reduction order and shared allocation stay the same.
- **Prediction.** 8–20 % faster at 256–4096 tokens if shared issue
  limits the loop. Compare packed BF16, paired FP32 and two-wide
  vectors. Require byte agreement and 5 % on two cards.
- **Measured.** RTX 3090, RTX 4070 Ti, RTX 4080S, H64 G8 B1, 256 tokens or more,
  geometric means of paired speedups 1.515× cold,
  1.526× warm. Of 174 timed cases 0 fell below
  parity. The minimum was 1.000×. These are isolated scan calls.
  The default tensor-core prompt path keeps its existing code.

### Read short static Inkling 2 filters as a single group

- **Regime and cost.** WFI03 left T1–7 on one iteration per token.
  In-place stores separate the next token's reads from the preceding
  loads. With one group of four or seven columns there are no such
  intervening stores. At C=1024 for each of K and V or C=2304 for a
  single filter, 128 threads expose 16 or 18 CTAs per sequence (8 or
  9 before). No new reduction or alignment assumption.
- **Prediction before timing.** Expect 5–20% over the paired and
  residual paths at T3–4, 0–10% for T1. Require byte-exact results,
  ≥1.05× on multiple boards and investigate repeated losses over 3%.
- **Revision after screening.** Four-column read-ahead hurt dynamic
  K/V, especially on Blackwell. One static group with no continuation
  was faster at T5–7 than extending the normal eight-column loop.
  A separate T1 body lost at B8 on a second 4080 S run. Keep dynamic,
  T1 and T≥8 on their old launchers.
- **Measured.** Production dispatch against 67c01e161, CUDA graph
  ABBA/BAAB, nine paired samples per cell, FP32 filters from Inkling
  2 Mini UD-IQ3_XXS blocks 12 and 17 and generated BF16 inputs.
  Geometric means of cell medians for B=1,4,8 and five static calls.
  On RTX 3090, 4060 Ti, 4080 S and 5080, T3–4 gained 26.6%, 16.3%,
  19.0% and 26.7%. T2–7 ranged from 1.029× to above 1.4×, with
  356/360 cells above 1.05×. Unchanged T1 averaged 0.998–1.001×,
  minimum 0.956×. All final 996 byte checks passed, including complete
  BF16 state and untouched regions. Isolated kernels only.

## Keep the private DeltaNet residual and Delta in warp registers

- **Regime.** Existing private DV32 and DV64 prompt recurrence
  after #2486. Qwen4 and Qwen3.6 35B-A3B have 16/32 heads,
  the 27B geometry has 16/48. Keep all six schedules.
- **Counted law.** Each warp owns a complete 16 by 8 solve. Its
  four FP32 values per lane can become TF32 B columns with two
  shuffles per pair. Repeat for Delta and use transpose_values
  for the state update. Removes eight shared stores and twelve
  shared reads per lane per tile, plus warp waits. Expect 5–12 %
  if the extra dependencies cost less than the round trip. Test
  both transformations separately and reserve the old bytes too.
- **Measured.** Across Q16 H32 T≥256 FP16 prompts, the geometric
  means against the fastest equivalent launch were 1.067×, 1.048×,
  1.060×, 1.048× and 1.054× on RTX 3090, 4060 Ti, 4080S, 5070 Ti
  and 5080. H48 was nearly flat on Blackwell. Of both geometries'
  100 comparisons 56 reached 1.05× and one fell below parity.
  The minimum over 374 selected private launches of all state
  types was 0.961×. Changing the shared reservation alone explains
  little. These measurements cover the recurrence only.

### Combine the short static K/V filter and Inkling 2 attention preparation

- **Regime and cost.** For T1–7 at D128 and relative width 16, avoid
  a launch and 8192 logical bytes per column with eight K/V heads.
  Keep the intermediate BF16 rounding and original warp sums. Store
  one filtered head in shared memory (at most 3584 bytes). Q and
  relative stripes run independently. Keep dynamic and long calls.
- **Prediction before timing.** Expect 1.15–1.65× over the two
  kernels at T1–4 B1 and 0.95–1.35× at T7 B8. Require exact output
  and state, gains above 5% on multiple boards and follow up on
  repeated losses above 3%.
- **Revision.** Grouping the filter CTAs by sequence reached only
  0.785× and 0.787× on RTX 4060 Ti at T7 B4. Listing all long CTAs
  first across sequences reached 1.258× and 1.256× on the same pair.
- **Measured.** Against db7fdd607 including the short filter, nine
  paired ABBA/BAAB samples per cell, FP32 tensors from Inkling 2 Mini
  UD-IQ3_XXS blocks 15 and 20, generated BF16 inputs, T1–7 and
  B1/2/3/4/6/8/12/16. Geometric means of paired speedups on 3090,
  4060 Ti, 4080 S, 5070 Ti and 5080 are 1.309×, 1.308×, 1.321×,
  1.386× and 1.383×. T3–4 reaches 1.352–1.402×. All 560 cells
  clear 1.05× and 740 full comparisons pass. Isolated operations.

### Group Inkling 2 controller Down projections without changing the selected split

- **Regime.** On passes 2 and 3 of 12 core layers, each Q/K/V message pair feeds an independent
  N64 K4608 BF16 projection. Four CTAs per Store leave most SMs idle. Issue their twelve CTAs on
  one grid. Keep the chosen reduction order, rounded vectors and the three gain/forget pairs.
- **Prediction.** More than 1.4× for the three projections with one grid. A one-tile variant
  should retain that gain without changing the generic kernel. Require at least 1.05× and no
  regression with the expansions included.
- **Limits.** Three matching unclustered RegisterMma answers only, 1×8 or 1×16 warps with one
  M and N tile, native BF16, T1–8. Other schedules and the later FFN controller stay separate.
  The Q8 fixture that sets the product launch census is unchanged.
- **Measured.** Layer 16 of Inkling 2 Mini UD-IQ3_XXS, fresh BF16 inputs, 24 visits per graph.
  RTX 3090, 4060 Ti, 4080 Super, 5070 Ti and 5080, T1–8. At eight K warps 3.62–4.46× for the
  projections, 1.92–2.56× including paired expansions. At sixteen, 2.66–3.74× and 1.50–2.11×.
  The unclustered settings were exercised explicitly. This is no measurement of serving speed.

## A single final CTA for 33 to 64 DFlash2 candidate lists

- **Use.** Qwen DFlash2, full or reduced proposal head. Merge the sixteen best scores
  per producer list, ordered by score then local ID. Translate IDs only after reduction.
- **Prediction.** A full head with 1,940 lists needs three launches, of 61, two and
  one blocks per column. A final CTA with 512 threads can merge all 61 lists without
  the two-block launch or its global loads and stores. Estimate 8 to 23 % on the warm
  merge at 8 to 32 columns. Avoid doubling the earlier CTAs and losing occupancy.
- **Measured.** Across eight boards, a median 11.47 % on the warm 1,940-list chain
  and 5.28 % after clearing L2. At 2,048 lists and 24 to 128 columns, 4.98 % and
  1.87 %. On the 61-list final stage alone, 41.85 % warm. Doubling the width of
  every level slowed 22 of 40 long pilot cases. Keep 256 threads up to 32 lists and
  at every intermediate level, 512 only for the final 33 to 64. No projection timing.

## A register transpose for projected top-16 candidates

- **Use.** Form one list per 1,024 projected BF16 logits for DFlash2.
- **Prediction.** Moving the lowest two bitonic levels into registers and exchanging
  two lane bits with two register bits saves 24 of 52 shuffle comparisons or moves.
  Budget 5 to 20 % on wide vocabularies after extra selects, less on tiny grids.
- **Measured.** Across seven boards, 18.74 % at 32,768 rows and up in 420 cells
  including cold calls, 4.13 % at 4,096 rows. Seven of the full 728 cells fell below
  parity. The worst was a cold 1,023 by 8 on Turing, a ratio of 0.956 with a median
  absolute deviation of 0.130. Keep the strided loads and the existing shared
  reduction. Adjacent loads and a warp reduction had no consistent extra benefit.
  Timings cover only the producer, before the merge and after the projection.

## A single winner for a greedy bounded head

- **Use.** The Q6-bounded BF16 head needs just one seed per greedy column.
  Each of 256 threads used to count all the thread winners above it.
- **Prediction.** Reduce eight warp maxima with the existing signed order.
  Publish them at the barrier for the norm. Expect 6 to 18 % for a single
  seed, near parity for multiple seeds. A second pilot reduces groups of four
  during the initial scan, independently of the seed count.
- **Measured.** Five BF16 boards, 450 of 450 warm single-seed cells over 5 %.
  Median 25.43 % plain, 14.17 % with suppression and a softcap. After a cache
  scrub, 15 % and 8.82 %. Multiple seeds stayed at parity in the median.
  Reordering the initial scan lost on Blackwell. Keep the existing scan.
  On the complete four-kernel graph the greedy median changed by only 0.12 %.
  Comparing the bars, norms, seed ids and final logits found no changed bits.

## Scalar trigram windows for the Qwen4 PLE gather

- **Use.** Qwen4 and Flash-Next gather 16 rows per column from three-token
  contexts or histories, dimensions 128 and 160. Explicit row gathers, staged
  files and FP32 output stay separate.
- **Prediction.** Avoid two dynamic loop bounds and replace an unsigned 64-bit
  remainder per warp by the high product and one correction. Expect 5 to 18 %
  for device tables at 256 to 4096 columns and less through mapped host memory.
  Passing reciprocals adds 16 divisions at graph construction, outside CUDA events.
- **Measured.** Mutating kernel arguments slowed the first trial. A fixed template
  with the three token products in registers gave a 39.1 % median gain on device
  across six boards, 742 of 792 cells above 5 %. Mapped IQ4_NL reached 4.34 %
  median, with a noisy 0.875× tree case on a 5080. All measured BF16 bytes agreed.
  The address probe covered 98,304 indices per device including a unit divisor.

## Elide the split GDN convolution tail checks for complete strips

**Forecast.** In Qwen prefill, a four-token stripe already reuses the
three history taps. A full-stripe specialization should remove four
guarded addresses and stores per lane. I expected 5–15 % on long
tiles. Sweeping channel packing, tile width and CTA order did not
find a reliable long-prompt winner. The control after a synthetic
projection was predeclared separately to distinguish producer cache
residency from repeated warm output.

**Result.** Keep the four-position BF16 pair kernel. For even split
channels, T > 32 and T divisible by 4, every tap and store is valid
inside the existing stripe grid. Hoist this fact into its template.
Leave all other routes unchanged. In a second run with freshly
written QKV and Z, T256–1024 gave 1.033, 1.042, 1.099, 1.173 and
1.116× over 1bf0bcb3b on RTX 3090, 4060 Ti, 4080 SUPER, 5070 Ti
and 5080 across the two Qwen geometries. Long calls near the DRAM
limit were often flat. The worst written-input comparison across
both runs was 0.984×. No end-to-end speed is inferred.

## Visit both halves of an IQ2_S prompt superblock together

**Forecast.** In decisions 384 and 444, four warps share the lookup
tables of a 32-column tile. For the joined IQ2_S fragment case, use
the existing paired-index decoder. Once the job is nonempty, use its
last token as a valid source for unstored columns. Unroll the two
K128 visits of a K256 superblock while preserving all scale groups
and their FP32 order. Removing the null predicate and giving the
compiler both halves should save 5–9 % on 64-slot GateUp jobs.
Check against the same scheduler, previous decoder, scale-conversion
variants and ordinary nullable activations. Watch for spills.

**Result.** With block 16 of Qwen3.6 35B-A3B UD-IQ3_XXS, the 64-slot
geometric means were 1.073× on RTX 3090, 1.076× on RTX 4080 SUPER
and 1.053× on RTX 5080. Mixed-format half launches and IQ3 stay
unchanged. The paired scale conversion was faster on some 30- and
40-series shapes but gave back more on the 5080. The proposed
version still spills on all three builds. For the Qwen, Gemma and
Inkling weights across job widths combined, 92/108 ≥1.05×, 0 below parity, minimum 1.0317×.
Revisit if served prompts lose speed or future compiler versions
increase the spills.

### Apply the Inkling 2 sigmoid gate in the split attention join

- **Regime and cost.** With D128 and multiple key splits, a lane
  already owns four final channels. Keep the rounded BF16 context
  in registers and gate it before writing. Save one grid and 12,288
  logical bytes per column at 24 query heads. The observer retains
  the raw context. Keep the separate gate for narrow heads, a single
  split and the prompt tiles.
- **Prediction before timing.** Expect 1.15–1.60× for the pair
  at T3–4 and 1.02–1.15× including attention. Require byte equality.
  Test a smaller gate block and early sigmoid factors independently.
- **Measured.** The late gate beat both alternatives on aggregate
  on three boards. Against 1bf0bcb3b, new bias tensors from Inkling 2
  Mini UD-IQ3_XXS blocks 18 and 23, generated BF16 activations, nine
  paired ABBA/BAAB samples. Geometric means for RTX 3090, 4060 Ti,
  4080 S, 5070 Ti and 5080 are 1.203×, 1.232×, 1.228×, 1.207× and
  1.206×. Of 104 eligible cells, 102 clear 1.05×. At T4 B8 S16 the
  3090 and 4060 Ti reach only 1.046× and 1.036×. Including attention,
  gains are 1.7–3.0%. The observer's isolated ungated join slows
  by 1.5–2.2% on aggregate. All 1060 final byte comparisons pass.

## Read the Mamba2 prompt scan's B in both directions from one plane

- **Regime.** Decision 443, BF16 tensor-core scan, N128 P64. The
  23 Mamba layers of Nemotron 3.5 Lightning 30B use H64 G8.
- **Law.** The state update needs B transposed. Writing an 8 KiB
  transposed copy takes 16 shared stores per thread. For a fixed token
  the even rows have a stride of 32 bank words. The swizzle selects
  just four banks for 32 addresses. The odd rows have the same cost.
  Read the original B with ldmatrix.x2.trans instead.
- **Prediction.** 12–30 % faster at 256–4096 tokens. Require 5 % on
  two cards and exact Y and state bytes. A separate X layout may add
  0–10 %.
- **Measured.** RTX 3090, RTX 4070 Ti, RTX 4080S, RTX 5070 Ti, RTX 5080, long rows at H64 G8 B1,
  geometric means of paired speedups 1.185× cold,
  1.207× warm. Across 180 cases including other shapes,
  1 fell below parity with a 0.974× minimum. Reserving the old
  shared allocation in the pilot gave 1.201× against 1.201×
  with the smaller one. The gain is from the removed stores. These
  are kernel measurements.

## Stage the scaled X and mix planes separately in the Mamba2 scan

- **Regime.** On top of #2523, chunked BF16 MMA with P64 N128,
  T≥32 and ordinary prompt routes. Nemotron 3.5 Lightning 30B
  runs H64 G8 with FP32 state.
- **Counted law.** Spend 8 KiB to separate H from scaled inputs
  and another 128 bytes for warp zero's 32 decay factors. This
  cuts a block barrier. Pair the two BF16 stores to each mix and
  scaled X plane, transposing mix on read. Expect 5–10 % for the
  barrier alone, then 3–6 % more for the X pairs if store issue
  limits throughput. Keep the 44 MMA instructions and rounding.
- **Measured.** The barrier alone gave at most 3.1 % in the
  first long screen. Pairing scaled X added about 1.5–3.4 % to
  separation with shared decay and paired mix. Against #2523 the
  combined T4096 cold gains were 11.0 %, 8.0 %, 5.6 % and 5.2 %
  on RTX 3090, 4070 Ti, 5070 Ti and 5080. Of 160 cold and warm
  comparisons, 85 reached 1.05× and 7 fell below parity, all at
  T33 or T64. Minimum 0.960×. Byte comparisons included all
  three state types. Times are for the scan alone.

## Read four state entries per shared load in the token-ordered Mamba2 scan

- **Regime.** Decision 443 leaves invariant prompts on the token-order
  scan. N128, e.g. the 23 Mamba layers of Nemotron 3.5 Lightning 30B.
  Include General after checking the partial tiles.
- **Law.** In eight tokens each warp issues 256 shared B and C loads
  for 384 FP32 arithmetic instructions. Lay out four successive
  per-lane entries contiguously. This is a permutation of the 32
  producer banks. Each consumer needs 64 vector loads. The FMA and
  reduction order and shared allocation stay the same.
- **Prediction.** 8–20 % faster at 256–4096 tokens if shared issue
  limits the loop. Compare packed BF16, paired FP32 and two-wide
  vectors. Require byte agreement and 5 % on two cards.
- **Measured.** RTX 3090, RTX 4070 Ti, RTX 4080S, H64 G8 B1, 256 tokens or more,
  geometric means of paired speedups 1.515× cold,
  1.526× warm. Of 174 timed cases 0 fell below
  parity. The minimum was 1.000×. These are isolated scan calls.
  The default tensor-core prompt path keeps its existing code.

### Read short static Inkling 2 filters as a single group

- **Regime and cost.** WFI03 left T1–7 on one iteration per token.
  In-place stores separate the next token's reads from the preceding
  loads. With one group of four or seven columns there are no such
  intervening stores. At C=1024 for each of K and V or C=2304 for a
  single filter, 128 threads expose 16 or 18 CTAs per sequence (8 or
  9 before). No new reduction or alignment assumption.
- **Prediction before timing.** Expect 5–20% over the paired and
  residual paths at T3–4, 0–10% for T1. Require byte-exact results,
  ≥1.05× on multiple boards and investigate repeated losses over 3%.
- **Revision after screening.** Four-column read-ahead hurt dynamic
  K/V, especially on Blackwell. One static group with no continuation
  was faster at T5–7 than extending the normal eight-column loop.
  A separate T1 body lost at B8 on a second 4080 S run. Keep dynamic,
  T1 and T≥8 on their old launchers.
- **Measured.** Production dispatch against 67c01e161, CUDA graph
  ABBA/BAAB, nine paired samples per cell, FP32 filters from Inkling
  2 Mini UD-IQ3_XXS blocks 12 and 17 and generated BF16 inputs.
  Geometric means of cell medians for B=1,4,8 and five static calls.
  On RTX 3090, 4060 Ti, 4080 S and 5080, T3–4 gained 26.6%, 16.3%,
  19.0% and 26.7%. T2–7 ranged from 1.029× to above 1.4×, with
  356/360 cells above 1.05×. Unchanged T1 averaged 0.998–1.001×,
  minimum 0.956×. All final 996 byte checks passed, including complete
  BF16 state and untouched regions. Isolated kernels only.

## Keep the private DeltaNet residual and Delta in warp registers

- **Regime.** Existing private DV32 and DV64 prompt recurrence
  after #2486. Qwen4 and Qwen3.6 35B-A3B have 16/32 heads,
  the 27B geometry has 16/48. Keep all six schedules.
- **Counted law.** Each warp owns a complete 16 by 8 solve. Its
  four FP32 values per lane can become TF32 B columns with two
  shuffles per pair. Repeat for Delta and use transpose_values
  for the state update. Removes eight shared stores and twelve
  shared reads per lane per tile, plus warp waits. Expect 5–12 %
  if the extra dependencies cost less than the round trip. Test
  both transformations separately and reserve the old bytes too.
- **Measured.** Across Q16 H32 T≥256 FP16 prompts, the geometric
  means against the fastest equivalent launch were 1.067×, 1.048×,
  1.060×, 1.048× and 1.054× on RTX 3090, 4060 Ti, 4080S, 5070 Ti
  and 5080. H48 was nearly flat on Blackwell. Of both geometries'
  100 comparisons 56 reached 1.05× and one fell below parity.
  The minimum over 374 selected private launches of all state
  types was 0.961×. Changing the shared reservation alone explains
  little. These measurements cover the recurrence only.

## BF16 on the wide prompt tile (448)

- **Seen.** A prompt's BF16 matrices add their products to FP32, half the FP16 rate: 23 % of a prompt of
  the published gpt-oss 20B on an RTX 5090, and nearly all of an unquantized model's.
- **Idea.** The matrix in a power of two of its largest value fits FP16; the wide tile multiplies it.
- **Prediction.** 640 to 270-300 us for 4,096 tokens of `[4096,2880]` on the RTX 5090, if L2 gives the
  weights fast enough.
- **Measured.** 602 to 687 us at first: 1.5 TB/s of weights from L2. With four lanes to one line of the
  cache 384 us, and half the time on RTX 3090 and 4060 Ti. Decision 448.

## FP8 on the wide prompt tile (449)

- **Seen.** With BF16 on the tile, FP8 is the last format of a prompt whose products add to FP32 on RTX
  30 and 40: 4.2 ms for `[4096,4096]` at 4,096 tokens on an RTX 4060 Ti, 1.9 in Q8_0.
- **Idea.** An E4M3 code is an FP16 one place down, over 256; one product brings in its multiplier.
- **Prediction.** The time of Q8_0 on the same tile, 1.9 ms.
- **Measured.** 1.96 ms; RTX 3090 2.24 to 1.25. With block multipliers 2 to 30 % faster on an RTX 4060
  Ti than the E4M3 tile and with 16-bit activations; on an RTX 5070 Ti the E4M3 tile stays ahead by 15
  to 47 % from 1,024 tokens on, and keeps its calls. Decision 449.

## Pair adjacent BF16 groups in DFlash mask packing

- **Use.** Normalize and pack the mask rows of a 2,048-wide DFlash draft.
- **Prediction.** Preserve the 512-way arithmetic with two pairs per lane,
  halve the block and duplicate the last partial reduction to save a CTA
  barrier. Expect 5 to 15 % on short masks. Watch register pressure at 5,120.
- **Measured.** The 256-thread version with a folded final reduction reached
  5 % most often at 2,048 in the pilot. At 5,120 it lost 6.3 %, so keep the
  existing code there. Confirmation over all 120 legal shapes on six boards
  gave a median 8.42 % in repeated graphs, four slight losses, and parity
  at the median after a cache scrub. Wider loads did not help.

## Pack a short grouped activation block per warp

- **Use.** Grouped MoE activation packing into G32 W4A8 and MXFP8 blocks,
  including padded and strided rows. Keep the existing wide and flat paths
  beyond two eight-warp blocks per SM, and all existing paths below SM80.
- **Prediction.** Split a serial block across four lanes to shorten the max
  chain and coalesce codes. Estimate 12 to 40 % on small grids. The pilot
  favored eight lanes, so also try integer warp reductions over 8 to 32.
- **Measured.** A full warp per G32 block gave 24.75 % at the median of
  396 active cases with at least 17 rows on eight boards in repeated graphs.
  One was slower by 1.6 %. The cold single-call median was flat. Avoid
  spreading large grids across more warps. This is packing time alone.

## Apply the logit soft cap to four adjacent values

- **Use.** BF16 logits with a soft cap, including the Gemma 4 vocabulary
  and batches of speculative columns. Keep the FP32 tanh and BF16 rounding.
- **Prediction.** One straight pass over aligned groups removes the grid
  stride and exposes independent multiplies and tanh calls. Budget 5 to
  20 % on a vocabulary, less on cold data. Keep the pair and scalar tails.
- **Measured.** Four elements by 128 threads preserves the existing CTA
  span. Eight elements and two vector loads lost on some smaller shapes.
  Across six GPUs and 21 lengths the four-element version reached 7.41 %
  at the median of warm graphs and 0.84 % on cold single calls. At 65,536
  elements and up the same medians were 17.29 and 6.25 %. Six cold cases
  were slower, all below this size. No added cutoff for small inputs.

### Schedule all nine Qwen4 PLE planes together for cache-sized batched chains

The full parent walk runs even on wide chains above 32768 channel-sequences. Move tokens alongside a nine-warp commit in that regime only if the active read and write windows plus padding fit L2. Reserve ten planes each way. Expect 10 to 25% against current dispatch. Check against the existing short-chain kernel forced on these shapes to separate scheduling from overlap. Include mixed rejected tips, null history and two entries. Keep the existing small path and any non-chain launch. Require exact agreement and at least 5% on two architectures.

Measured against 4f786813b on generated inputs. All / 4.488 / 3.768 / 1.191× / 1641/1656 / 0 / 1.000× (group, stock µs, new µs, paired ratio, at least 5%, regressions, minimum). A new schedule with early token loads was also evaluated. It helps on some Ampere and Ada cases and loses to the existing chain kernel on both Blackwell boards. The simpler dispatch won the engineering tradeoff. The extra arm remains in the raw logs. The L2 bound protects streaming cases where the unrestricted screen lost on the RTX 3060. These measurements cover the commit operation only.

### Commit short Inkling 2 BF16 cache rows during preparation

- **Count.** Each K/V stripe already holds four BF16 values per lane.
  At D128 and eight K/V heads the separate column grid reads 4096
  bytes per column to store them again. Passing the cache binding
  removes that read and one dispatch on each of 48 unobserved visits.
  Keep both intermediate planes and the observer boundary.
- **Prediction.** More than 1.15× at T1–4, diminishing at wider grids.
  Guard at the end of the existing short BF16 column regime. Require
  exact Q/R, history, K/V, complete cache and CPU destination checks.
- **Revision.** Avoid a stack copy in the sliding filter by keeping
  its arguments grid-constant. Preserve the original argument list for
  ordinary striped preparation when the destination is absent. A null
  destination in the wider entry cost up to 7.7% of the speed at T129–2048.
- **Measured.** Compare against 13a59c9ce with nine paired rounds and
  public Inkling 2 Mini UD-IQ3_XXS clip and filter weights from blocks
  16 and 17, generated BF16 activations and B1/2/4/8. Short active
  kernels reach 1.373× across 420 cells on 3090, 4070 Ti, 4080 S, 5060 Ti
  and 5080. Their object hashes match the final active kernels on
  SM86/89/120a. An independent seed on 216 cells reaches 1.384×,
  1.484× at T3–4 B1. The split path at T129–2048 reaches 0.999×.
  Isolated preparation and cache write, including the sliding short
  filter where the parent already combines it.

### Pair Inkling 2 message and attention depth mixes in the repeated core

- **Count.** Both independent inputs are available before the controller.
  At H2304 each mix uses nine 256-channel chunks. Pairing their grids
  removes two launches at each of 24 repeated visits. Keep both sets of
  60 FP32 totals, the existing reduction order and all BF16 outputs.
- **Prediction.** At least 1.20× at T1, 3 and 4, diminishing at T8 and
  wider. Require 1.05× over the shipping and competitive alternatives
  on several devices. Retain the single-query token shortcut.
- **Measured.** Compare with 897e956df on public Inkling 2 Mini
  UD-IQ3_XXS queries and generated BF16 states. Moving two sums ahead
  of both writes gave 1.000× in the pilot. With the paired grids and a
  new seed across five layer shapes at every T1–16, nine ABBA or BAAB
  rounds on RTX 3090, 4060 Ti, 4080 S, 5060 Ti and 5080 gave
  1.739× at T1/3/4 and 1.559× overall. All 400 cells exceed
  1.05× vs shipping. The lowest margin against the best separate
  control was 1.036×. All partials and output bytes match. These
  are isolated pairs. The new route covers one to nine full chunks.

## Keep the MTP residual through the offset norm

- **Use.** The Qwen MTP post-attention residual and unit-offset norm
  must return two distinct BF16 matrices. One block per row keeps the
  rounded sum, the existing reduction tree and the gain order.
- **Prediction.** Save one launch and the read of the rounded matrix.
  Expect 18 to 45 % on short rows. Register pressure can reverse it
  at 5,120. Separate operations may win when the grid spans many waves.
- **Measurements.** The first immediate-store version lost at 5,120.
  Deferring both writes until after the reduction turned it around.
  With up to one block per SM the seven-board rerun gave a median
  +58.6 % warm and +25 % cold, including a cold -6.9 % at T1, D5120.
  Keep the original launches above this limit. No change to Qwen4 HC.

### Keep short K64 gain and forget controller products in registers

- **Count.** Inkling 2 Mini already packs each gain and forget pair.
  Each K64 output needs two K32 steps, even on a four-way split.
  Keep both fragments and the selected accumulator order in one warp.
  Issue all six planes at once after grouped Down. Three paired grids
  become one, with no new scratch or output layout.
- **Prediction.** On BF16 controller expansions at T1–8, beat the best
  existing pair by 1.15× with four K warps and 1.05× on a serial K loop.
  Check both a hot address and rotating physical copies, then measure
  an independent layer and include the shared Down producer.
- **Measured.** Block 16 of Inkling 2 Mini UD-IQ3_XXS gave 2.089×
  over the fastest generic control at 24 addresses. On block 9 with
  generated activations, RTX 3060, 4060 Ti, 4080 S, 5060 Ti and 5080,
  H2304 and T1–8 at 12 addresses, expansion gained 2.175× and the
  Down plus expansion segment gained 1.336×. Each of 240 cells
  cleared 1.05× against the best control. The outputs, low-rank
  vectors and guards agreed byte for byte. The observations concern
  forced schedules in isolated graph segments.

## Pair adjacent BF16 groups in DFlash mask packing

- **Use.** Normalize and pack the mask rows of a 2,048-wide DFlash draft.
- **Prediction.** Preserve the 512-way arithmetic with two pairs per lane,
  halve the block and duplicate the last partial reduction to save a CTA
  barrier. Expect 5 to 15 % on short masks. Watch register pressure at 5,120.
- **Measured.** The 256-thread version with a folded final reduction reached
  5 % most often at 2,048 in the pilot. At 5,120 it lost 6.3 %, so keep the
  existing code there. Confirmation over all 120 legal shapes on six boards
  gave a median 8.42 % in repeated graphs, four slight losses, and parity
  at the median after a cache scrub. Wider loads did not help.

## Pack a short grouped activation block per warp

- **Use.** Grouped MoE activation packing into G32 W4A8 and MXFP8 blocks,
  including padded and strided rows. Keep the existing wide and flat paths
  beyond two eight-warp blocks per SM, and all existing paths below SM80.
- **Prediction.** Split a serial block across four lanes to shorten the max
  chain and coalesce codes. Estimate 12 to 40 % on small grids. The pilot
  favored eight lanes, so also try integer warp reductions over 8 to 32.
- **Measured.** A full warp per G32 block gave 24.75 % at the median of
  396 active cases with at least 17 rows on eight boards in repeated graphs.
  One was slower by 1.6 %. The cold single-call median was flat. Avoid
  spreading large grids across more warps. This is packing time alone.

## Apply the logit soft cap to four adjacent values

- **Use.** BF16 logits with a soft cap, including the Gemma 4 vocabulary
  and batches of speculative columns. Keep the FP32 tanh and BF16 rounding.
- **Prediction.** One straight pass over aligned groups removes the grid
  stride and exposes independent multiplies and tanh calls. Budget 5 to
  20 % on a vocabulary, less on cold data. Keep the pair and scalar tails.
- **Measured.** Four elements by 128 threads preserves the existing CTA
  span. Eight elements and two vector loads lost on some smaller shapes.
  Across six GPUs and 21 lengths the four-element version reached 7.41 %
  at the median of warm graphs and 0.84 % on cold single calls. At 65,536
  elements and up the same medians were 17.29 and 6.25 %. Six cold cases
  were slower, all below this size. No added cutoff for small inputs.

### Commit short Inkling 2 BF16 cache rows during preparation

- **Count.** Each K/V stripe already holds four BF16 values per lane.
  At D128 and eight K/V heads the separate column grid reads 4096
  bytes per column to store them again. Passing the cache binding
  removes that read and one dispatch on each of 48 unobserved visits.
  Keep both intermediate planes and the observer boundary.
- **Prediction.** More than 1.15× at T1–4, diminishing at wider grids.
  Guard at the end of the existing short BF16 column regime. Require
  exact Q/R, history, K/V, complete cache and CPU destination checks.
- **Revision.** Avoid a stack copy in the sliding filter by keeping
  its arguments grid-constant. Preserve the original argument list for
  ordinary striped preparation when the destination is absent. A null
  destination in the wider entry cost up to 7.7% of the speed at T129–2048.
- **Measured.** Compare against 13a59c9ce with nine paired rounds and
  public Inkling 2 Mini UD-IQ3_XXS clip and filter weights from blocks
  16 and 17, generated BF16 activations and B1/2/4/8. Short active
  kernels reach 1.373× across 420 cells on 3090, 4070 Ti, 4080 S, 5060 Ti
  and 5080. Their object hashes match the final active kernels on
  SM86/89/120a. An independent seed on 216 cells reaches 1.384×,
  1.484× at T3–4 B1. The split path at T129–2048 reaches 0.999×.
  Isolated preparation and cache write, including the sliding short
  filter where the parent already combines it.

### Pair Inkling 2 message and attention depth mixes in the repeated core

- **Count.** Both independent inputs are available before the controller.
  At H2304 each mix uses nine 256-channel chunks. Pairing their grids
  removes two launches at each of 24 repeated visits. Keep both sets of
  60 FP32 totals, the existing reduction order and all BF16 outputs.
- **Prediction.** At least 1.20× at T1, 3 and 4, diminishing at T8 and
  wider. Require 1.05× over the shipping and competitive alternatives
  on several devices. Retain the single-query token shortcut.
- **Measured.** Compare with 897e956df on public Inkling 2 Mini
  UD-IQ3_XXS queries and generated BF16 states. Moving two sums ahead
  of both writes gave 1.000× in the pilot. With the paired grids and a
  new seed across five layer shapes at every T1–16, nine ABBA or BAAB
  rounds on RTX 3090, 4060 Ti, 4080 S, 5060 Ti and 5080 gave
  1.739× at T1/3/4 and 1.559× overall. All 400 cells exceed
  1.05× vs shipping. The lowest margin against the best separate
  control was 1.036×. All partials and output bytes match. These
  are isolated pairs. The new route covers one to nine full chunks.

## Dense NVFP4 matrices of 16-bit activations as two FP4 rows (455)

- **Seen.** 30 % of a 32,000-token prompt of Glimmer 1.5 NVFP4 on an RTX 5090 is the wide FP16 tile, over
  NVFP4 matrices that their family reads with more than four bits.
- **Idea.** Decision 421's activation of two NVFP4 rows on the dense W4A4 tile, at twice the tokens.
- **Prediction.** From the W4A4 tile at double the width: 40 to 48 % less a call from 1,024 tokens on, and 15 %
  more tokens a second of a Glimmer prompt.
- **Measured.** 40 to 48 % at 1,024 and 4,096 tokens on an RTX 5070 Ti, +15 to +16 % of Glimmer's prompts
  on an RTX 5090 at the same divergence. 256 rows are slower, so matrices below 1,024 keep the FP16 tile.
  Decision 455.

## The stored INT8 values in the prompt attention's product

- **Seen.** 36 % of a 37,000-token prompt of Qwen3.5 9B NVFP4 on an RTX 5070 Ti is the prompt attention, and
  its value product widens every INT8 code to FP16.
- **Idea.** The value scale belongs to the key: put it in the weight, and multiply u8 weights, in steps of the
  row's largest in a tile, by the s8 codes.
- **Prediction.** Half the tensor time of the value product and no decoding: 10 to 20 % of a call.
- **Measured.** A call after 8,192 keys and more +7 to +11 % on an RTX 5070 Ti and +12 to +20 % on RTX 40.
- **Dropped.** Eight bits of a weight are too few. On 391,536 tokens of Qwen3.5 9B NVFP4 the divergence from
  `exact` rises from 0.00147 to 0.00176 and its median by 22 %, where `fast` may lose a tenth. Carrying each
  key's rounding to the next would cost about half of the gain. And a prompt of up to 24,000 tokens on an RTX
  4060 Ti read no faster: there the attention is a small part of it.
- **Dropped beside it.** Skipping tiles whose keys weigh nothing: 0.02 % of a warp's tiles are below 2^-12 of
  the row's largest. Two warps of a scheduler half a tile apart: 3 to 4 % slower.

## Read the Mamba2 prompt scan's B in both directions from one plane

- **Regime.** Decision 443, BF16 tensor-core scan, N128 P64. The
  23 Mamba layers of Nemotron 3.5 Lightning 30B use H64 G8.
- **Law.** The state update needs B transposed. Writing an 8 KiB
  transposed copy takes 16 shared stores per thread. For a fixed token
  the even rows have a stride of 32 bank words. The swizzle selects
  just four banks for 32 addresses. The odd rows have the same cost.
  Read the original B with ldmatrix.x2.trans instead.
- **Prediction.** 12–30 % faster at 256–4096 tokens. Require 5 % on
  two cards and exact Y and state bytes. A separate X layout may add
  0–10 %.
- **Measured.** RTX 3090, RTX 4070 Ti, RTX 4080S, RTX 5070 Ti, RTX 5080, long rows at H64 G8 B1,
  geometric means of paired speedups 1.185× cold,
  1.207× warm. Across 180 cases including other shapes,
  1 fell below parity with a 0.974× minimum. Reserving the old
  shared allocation in the pilot gave 1.201× against 1.201×
  with the smaller one. The gain is from the removed stores. These
  are kernel measurements.

## Stage the scaled X and mix planes separately in the Mamba2 scan

- **Regime.** On top of #2523, chunked BF16 MMA with P64 N128,
  T≥32 and ordinary prompt routes. Nemotron 3.5 Lightning 30B
  runs H64 G8 with FP32 state.
- **Counted law.** Spend 8 KiB to separate H from scaled inputs
  and another 128 bytes for warp zero's 32 decay factors. This
  cuts a block barrier. Pair the two BF16 stores to each mix and
  scaled X plane, transposing mix on read. Expect 5–10 % for the
  barrier alone, then 3–6 % more for the X pairs if store issue
  limits throughput. Keep the 44 MMA instructions and rounding.
- **Measured.** The barrier alone gave at most 3.1 % in the
  first long screen. Pairing scaled X added about 1.5–3.4 % to
  separation with shared decay and paired mix. Against #2523 the
  combined T4096 cold gains were 11.0 %, 8.0 %, 5.6 % and 5.2 %
  on RTX 3090, 4070 Ti, 5070 Ti and 5080. Of 160 cold and warm
  comparisons, 85 reached 1.05× and 7 fell below parity, all at
  T33 or T64. Minimum 0.960×. Byte comparisons included all
  three state types. Times are for the scan alone.

## Read four state entries per shared load in the token-ordered Mamba2 scan

- **Regime.** Decision 443 leaves invariant prompts on the token-order
  scan. N128, e.g. the 23 Mamba layers of Nemotron 3.5 Lightning 30B.
  Include General after checking the partial tiles.
- **Law.** In eight tokens each warp issues 256 shared B and C loads
  for 384 FP32 arithmetic instructions. Lay out four successive
  per-lane entries contiguously. This is a permutation of the 32
  producer banks. Each consumer needs 64 vector loads. The FMA and
  reduction order and shared allocation stay the same.
- **Prediction.** 8–20 % faster at 256–4096 tokens if shared issue
  limits the loop. Compare packed BF16, paired FP32 and two-wide
  vectors. Require byte agreement and 5 % on two cards.
- **Measured.** RTX 3090, RTX 4070 Ti, RTX 4080S, H64 G8 B1, 256 tokens or more,
  geometric means of paired speedups 1.515× cold,
  1.526× warm. Of 174 timed cases 0 fell below
  parity. The minimum was 1.000×. These are isolated scan calls.
  The default tensor-core prompt path keeps its existing code.

### Read short static Inkling 2 filters as a single group

- **Regime and cost.** WFI03 left T1–7 on one iteration per token.
  In-place stores separate the next token's reads from the preceding
  loads. With one group of four or seven columns there are no such
  intervening stores. At C=1024 for each of K and V or C=2304 for a
  single filter, 128 threads expose 16 or 18 CTAs per sequence (8 or
  9 before). No new reduction or alignment assumption.
- **Prediction before timing.** Expect 5–20% over the paired and
  residual paths at T3–4, 0–10% for T1. Require byte-exact results,
  ≥1.05× on multiple boards and investigate repeated losses over 3%.
- **Revision after screening.** Four-column read-ahead hurt dynamic
  K/V, especially on Blackwell. One static group with no continuation
  was faster at T5–7 than extending the normal eight-column loop.
  A separate T1 body lost at B8 on a second 4080 S run. Keep dynamic,
  T1 and T≥8 on their old launchers.
- **Measured.** Production dispatch against 67c01e161, CUDA graph
  ABBA/BAAB, nine paired samples per cell, FP32 filters from Inkling
  2 Mini UD-IQ3_XXS blocks 12 and 17 and generated BF16 inputs.
  Geometric means of cell medians for B=1,4,8 and five static calls.
  On RTX 3090, 4060 Ti, 4080 S and 5080, T3–4 gained 26.6%, 16.3%,
  19.0% and 26.7%. T2–7 ranged from 1.029× to above 1.4×, with
  356/360 cells above 1.05×. Unchanged T1 averaged 0.998–1.001×,
  minimum 0.956×. All final 996 byte checks passed, including complete
  BF16 state and untouched regions. Isolated kernels only.

## Keep the private DeltaNet residual and Delta in warp registers

- **Regime.** Existing private DV32 and DV64 prompt recurrence
  after #2486. Qwen4 and Qwen3.6 35B-A3B have 16/32 heads,
  the 27B geometry has 16/48. Keep all six schedules.
- **Counted law.** Each warp owns a complete 16 by 8 solve. Its
  four FP32 values per lane can become TF32 B columns with two
  shuffles per pair. Repeat for Delta and use transpose_values
  for the state update. Removes eight shared stores and twelve
  shared reads per lane per tile, plus warp waits. Expect 5–12 %
  if the extra dependencies cost less than the round trip. Test
  both transformations separately and reserve the old bytes too.
- **Measured.** Across Q16 H32 T≥256 FP16 prompts, the geometric
  means against the fastest equivalent launch were 1.067×, 1.048×,
  1.060×, 1.048× and 1.054× on RTX 3090, 4060 Ti, 4080S, 5070 Ti
  and 5080. H48 was nearly flat on Blackwell. Of both geometries'
  100 comparisons 56 reached 1.05× and one fell below parity.
  The minimum over 374 selected private launches of all state
  types was 0.961×. Changing the shared reservation alone explains
  little. These measurements cover the recurrence only.

## BF16 on the wide prompt tile (448)

- **Seen.** A prompt's BF16 matrices add their products to FP32, half the FP16 rate: 23 % of a prompt of
  the published gpt-oss 20B on an RTX 5090, and nearly all of an unquantized model's.
- **Idea.** The matrix in a power of two of its largest value fits FP16; the wide tile multiplies it.
- **Prediction.** 640 to 270-300 us for 4,096 tokens of `[4096,2880]` on the RTX 5090, if L2 gives the
  weights fast enough.
- **Measured.** 602 to 687 us at first: 1.5 TB/s of weights from L2. With four lanes to one line of the
  cache 384 us, and half the time on RTX 3090 and 4060 Ti. Decision 448.

## Keep the leading logprob bucket when it fits in shared memory

The first coarse digit identifies a short suffix of the ordered histogram
that covers every requested key. Its population is known before the second
vocabulary read. When at most 128 keys qualify, collect those keys and rank
them directly, bypassing one whole gather, one bounded scan and two block
scans. Keep radix narrowing when the leading buckets are dense. Expect 10 to
30% on dispersed logits at 128K to 262K. Require exact rows and 5% on
several boards. Inspect constant rows and the capacity boundary separately.

## Return the single requested logprob winner during normalization

On token_logprobs with one alternative, each row currently builds a 4096-bin
histogram during online log-sum-exp, narrows a 36-bit key twice and reads the
whole vocabulary again for the unique key. The normalization already visits
every element in id order within each thread. Keep the first maximum id and
reduce it once, retaining the original FP32 operations. Two full row reads and
three block scans should disappear. Predict 15 to 45% on 128K to 262K rows.
Require a 5% gain on multiple boards and bitwise agreement on all supplied
rows, including mixed requests, ties, NaN and signed zero. Check wider requests
for collateral cost.

## Finalize an ordinary one-candidate sample with a direct maximum

Both partial paths already publish one winner per tile when top_k is
one. The ordinary finalizer still merges up to 32 lists twice and draws
from a one-item distribution. Take the same maximum as the greedy row.
A positive temperature does not change the result, the draw is stateless
and the winning count still increments once. Compare to the original
finalizer before changing the partial layout. Require matching tied,
masked and mixed rows and measure both kernels together as a control.

## Pack sampler singleton keys at unit stride

Ordinary greedy sampling currently leaves one eight-byte key at the front
of each 512-byte partial slot. The finishing CTA issues up to 1024 separate
sector reads. Keep one contiguous row per column for the singleton keys and
keep the current workspace reservation. Positive-temperature top_k=1 also
has only one possible token. Its random draw has no state. Reduce that case
with the greedy path and check against that shortcut by itself. Predict
10 to 30% on 128K to 262K finalizers and at least 5% on multiple boards.
Require matching ids and count increments on mixed, tied and adjusted rows.

## Finish the ordinary sample distribution in one warp

One warp already owns the last two sorted half lists. Instead of making
the entire CTA participate in normalization, keep its two logits per lane,
compute ranks 0 through 31 first and start the second half at that same
ordered mass. Count the retained lanes by ballot. Require identical picks
with top-k on both sides of 32, penalties, masks and near ties. Expect
5 to 15% for short supports, without losing the wider ones.

Also test 16 warps, one for each pair of input lists, against the 32-warp
launch with and without the ordered prefixes. At most two loads per lane
cover even the widest allowed row in the singleton path. Keep the two
changes together if the combined finalizer wins across support sizes.

## Prove the logprob shortlist is complete before rereading the row

Keep one or two local winners per increasing stripe. After the first
histogram the count of all values above the selected bucket, including
the bucket, is known. When the number of local winners meeting the
threshold equals this count, there cannot be a third matching item in
any stripe. Otherwise do the same second pass without reusing the slots.
Measure this against the exact coarse-bucket path and try packing a local
rank or a global token id. Test deliberate collisions, broad ties and the
existing one-token and no-alternative contracts. Expect 5 to 25% on rows
that used the coarse shortcut.

## Keep the leading logprob bucket when it fits in shared memory

The first coarse digit identifies a short suffix of the ordered histogram
that covers every requested key. Its population is known before the second
vocabulary read. When at most 128 keys qualify, collect those keys and rank
them directly, bypassing one whole gather, one bounded scan and two block
scans. Keep radix narrowing when the leading buckets are dense. Expect 10 to
30% on dispersed logits at 128K to 262K. Require exact rows and 5% on
several boards. Inspect constant rows and the capacity boundary separately.

## Return the single requested logprob winner during normalization

On token_logprobs with one alternative, each row currently builds a 4096-bin
histogram during online log-sum-exp, narrows a 36-bit key twice and reads the
whole vocabulary again for the unique key. The normalization already visits
every element in id order within each thread. Keep the first maximum id and
reduce it once, retaining the original FP32 operations. Two full row reads and
three block scans should disappear. Predict 15 to 45% on 128K to 262K rows.
Require a 5% gain on multiple boards and bitwise agreement on all supplied
rows, including mixed requests, ties, NaN and signed zero. Check wider requests
for collateral cost.

## Finalize an ordinary one-candidate sample with a direct maximum

Both partial paths already publish one winner per tile when top_k is
one. The ordinary finalizer still merges up to 32 lists twice and draws
from a one-item distribution. Take the same maximum as the greedy row.
A positive temperature does not change the result, the draw is stateless
and the winning count still increments once. Compare to the original
finalizer before changing the partial layout. Require matching tied,
masked and mixed rows and measure both kernels together as a control.

## Pack sampler singleton keys at unit stride

Ordinary greedy sampling currently leaves one eight-byte key at the front
of each 512-byte partial slot. The finishing CTA issues up to 1024 separate
sector reads. Keep one contiguous row per column for the singleton keys and
keep the current workspace reservation. Positive-temperature top_k=1 also
has only one possible token. Its random draw has no state. Reduce that case
with the greedy path and check against that shortcut by itself. Predict
10 to 30% on 128K to 262K finalizers and at least 5% on multiple boards.
Require matching ids and count increments on mixed, tied and adjusted rows.

## Merge BF16 shortlists using their rank within the group

Both levels of the ordinary sampler merge up to 32 ordered lists of 64
candidates. Their disjoint token intervals are in increasing order.
Break score ties by list index and then rank, using a local slot number
instead of the complete id. Unadjusted BF16 scores fit in the other half
of a 32-bit key. Restore the original key from the winning slot in shared memory.
Keep the FP32 network for adjusted logits. Check both group boundaries
and ties involving ids above 65535.

A 32-bit comparator replaces two 64-bit shuffles per score comparison
with one 32-bit shuffle. A slot array keeps the inverted ids on chip and
adds 512 bytes to the existing merge scratch. Expect 5 to 15% for
multi-candidate finalization. Compare the gather alternative too, with
2 to 7% extra expected if the reload stalls the winning warp.

## FP8 on the wide prompt tile (449)

- **Seen.** With BF16 on the tile, FP8 is the last format of a prompt whose products add to FP32 on RTX
  30 and 40: 4.2 ms for `[4096,4096]` at 4,096 tokens on an RTX 4060 Ti, 1.9 in Q8_0.
- **Idea.** An E4M3 code is an FP16 one place down, over 256; one product brings in its multiplier.
- **Prediction.** The time of Q8_0 on the same tile, 1.9 ms.
- **Measured.** 1.96 ms; RTX 3090 2.24 to 1.25. With block multipliers 2 to 30 % faster on an RTX 4060
  Ti than the E4M3 tile and with 16-bit activations; on an RTX 5070 Ti the E4M3 tile stays ahead by 15
  to 47 % from 1,024 tokens on, and keeps its calls. Decision 449.

## Sixteen warps for the wide int8 ring tile on RTX 30: refuted

- **Seen.** Rounds of 24 columns on an RTX 3090 (Qwen3.8 27B UD-IQ3_XXS, eight requests, nsys): the tiles
  of its ten codebook and low K-quant formats take 20.3 ms of a round's 29.4, and their weights need 10.4
  from DRAM. Q4_K's run at the DRAM's rate.
- **Law.** One call of 17408x5120, 24 tokens, ncu at 1.97 to 1.99 GHz. An SM has room for one CTA of eight
  warps, two a scheduler:

  | | IQ3_XXS | IQ3_S | Q4_K |
  |---|---:|---:|---:|
  | time, us | 61 | 66 | 71 |
  | read at 894 GB/s, us | 41 | 43 | 56 |
  | instructions at one a clock, us | 32 | 33 | 23 |
  | cycles in which a scheduler issues | 56 % | 53 % | 36 % |
  | warps ready to issue, a scheduler | 0.81 | 0.78 | 0.52 |

  Neither the instructions nor the read explain the time. It was taken for a want of warps.
- **Idea.** The same shared memory, twice the warps: 128 rows by two superblocks where a CTA holds them
  (IQ3_XXS, IQ2_S), or 256 rows of one.
- **Prediction.** IQ3_XXS 61.6 to 46-50 us: the read would bound it.
- **Measured.** 62 to 60 us. The faster of the two forms before and after, 24 and 32 tokens, six shapes:
  IQ3_XXS +3.7 and +2.6 %, IQ3_S +7 and +10, IQ2_S +12 and +11. 256 split rows take 30 to 75 % longer on
  the larger matrices.
- **Why.** With sixteen warps 1.5 a scheduler are ready, and it still issues in 59 % of the cycles: the
  stalls for the arithmetic and the memory pipe double and triple. The warps begin a unit at one barrier,
  decode together and multiply together, so they queue for the same pipe. In 256 split rows the queue for
  shared memory is the longest stall by far. Shifting the halves against each other was tried before and
  closed.
- **Decision.** Not taken, no kernel kept.

## Overlap the next weight group with full-head products

- **Use.** Full Q8 and row FP8 DFlash heads compute eight groups
  of sixteen rows for one sorted list. Three token fragments leave
  enough space to double buffer weights, including Q8 scales, but
  the activations still need one plane.
- **Prediction.** Sorting only the incoming half should help the
  17–24 column step by 5 to 12 %. It often did less. The second
  experiment predicted 5 to 25 % from overlapping the next weight
  group with the current products. Test both parts separately.
- **Measured.** The combination gave +11.15 % at the median across
  nine cards. All 144 short-head producer cases improved, 96 by 5 %
  or more. The three Ada cards stayed below 5 %. The extra gain
  over the better half-change was 2.40 % at the median. Preserve
  the 8 and 16 column paths, the split order, and all 64 key bits.

### Half tiles for Inkling 2 sink projections

- **Count.** With 24 query heads, one of two 16-row register MMA blocks
  masks half its output. Three eight-row CTAs use the same BF16 steps,
  retain two accumulator components per lane and exchange half as many
  FP32 partials per block. Preserve both eight and sixteen K-warp folds.
- **Prediction.** Exceed 1.10× at K2304, N24, T1–8. Compare against
  plain and latency RMMA on the same reduction order. Screen fixed K,
  narrower tiles, packed handoff and a transpose as separate controls.
- **Measured.** On Inkling 2 Mini UD-IQ3_XXS block 9 the dynamic
  eight-row form measured 1.715×. A fixed-width four-row transpose
  was 1.068× as fast as that form. Keep K dynamic. On block 18,
  nine paired rounds, RTX 3090, 4060 Ti, 4080 S, 5060 Ti and 5080,
  generated inputs, one and 24 addresses, 1.727× over the best
  same-order control and 1.548× over the best of either K partition.
  The latter includes a different rounding order as a timing control.
  All 160 isolated real-weight cells cleared 1.05×. The selected
  partition's bytes match exactly. A profile capture on SM89 replaced
  48 sink projections at T1, 3, 4 and 8 with no further grid changes.

## Keep BF16 LayerNorm operands across the Welford chain

- **Use.** The non-shortcut Nemotron-H MTP head normalizes a
  short BF16 batch without a bias. At width 2688, lanes 128
  apart have different counts until the first merge.
- **Prediction.** Unroll the bounded recurrence and issue loads
  first for 10 to 40 % faster execution. Compare a smaller block
  with multiple independent Welford chains per lane.
- **Measured.** Keeping the original 256 lanes and retaining
  both operands in BF16 was more effective. Across seven cards,
  the median was 2.26 times as fast warm, 2.60 under cache
  pressure, against the faster of the current unshifted and
  zero-bias general kernels. All 4116 cases gained over 5 %.
  Keep both the ragged merge and the multiply-add with +0.

## Short Q8 stores under a 16-way register split

- **Seen.** Inkling 2 Mini projects a 2,304-wide activation to 384 relative or 1,024 K/V rows.
  These full rows do not require segment selection. Each lane already holds four FP32 partials.
- **Idea.** Split each signed byte before permutation, transfer four partials together and preserve
  the planned warp order. Use this only for at most one 16-row CTA per SM and the same store plan.
- **Prediction.** 5–12% on short calls. Test against both latency templates and the other split.
- **Measured.** The 144 admitted cells on five boards averaged 1.297x geometrically against the
  fastest existing control. The K/V/relative graphs averaged 1.108x including fallback calls.
  On the RTX 5060 Ti this graph measured 0.968x at one address and 1.017x at 24 addresses.

## Gather the embedding inside the MTP input normalization

- **Use.** Both Nemotron-H MTP branches consume the embedding
  only through the normalized join with the hidden row. The
  separate gather stores and reads a temporary even for one token.
- **Prediction.** Save 10 to 35 % of time by gathering inside
  the two-plane grid. Compare direct pairs and shared quartets.
  The latter restore the existing 256-lane reduction order.
- **Measured.** Eight cards, eight widths from 2176 to 3072,
  BF16 and split Q6/Q8 tables. Repeated and changing IDs both
  took 22 % less time at the median. After cache pressure the
  ratio was 1.10 times, with 83 of 1152 cases slower. Keep the
  previous calls at 2048, above six passes and for other formats.
  Issuing the gain load early made the median worse.

### Give the two longest IQ3_XXS GateUp streams their own Up warps

- **Regime.** Exact ggml_frag_v1 GateUp with 18 whole steps, one 16-row
  by eight-slot tile and eight K partitions (377). In Inkling 2 Mini
  UD-IQ3_XXS revision 8078d149 this covers 29 of 48 narrow A16 visits.
- **Count.** The current CTA processes 36 projection steps. Two warps do
  six and the other six do four. Give an extra warp to each long Up
  stream, lowering peak work to four. It costs six additional activation
  reads per 18 steps. Keep the 16 logical partials and their order.
- **Prediction before timing.** 5–17% faster at T3/4. Require identical
  BF16 output and at least 5% over stock on multiple GPUs. Reject broad
  losses. Compare the scale-only control and splitting every pair.
- **Measured.** The complete block 9 GateUp weights with their F32 scales
  folded into d (306), synthetic activations and top-8 plans. Nine
  alternating ABBA/BAAB repetitions each, geometric mean of paired
  median ratios at T3/4 on RTX 3090, 4060 Ti, 4070 Ti, 4080 SUPER respectively
  1.087×, 1.120×, 1.084×, 1.098×. Across 27 direct cases
  at T1–32 the ratios are 1.075×, 1.102×, 1.070×, 1.085×.
  The raw screening run gave 0.997× and register spills on RTX 5080.
  The unchanged eight-warp fallback gives 1.000× with folded weights.
- **Scope.** Propose native BF16 before SM90. Two extra bodies add 51,968
  bytes per measured SM86/89 build, with the original 9,472 shared bytes.
  No new plan, price input, workspace or launch. R8 and wide jobs keep
  their routes. Served in `exact`: +0.7 to +1.8 % on an
  RTX 3090 and a 4070 Ti SUPER. Decision 457.

## Gather across chunks in a short single-query depth mix

- **Seen.** With nine chunks per token, every output block read 60 floats per chunk even when
  only the squares and the dot products for two to six states were live.
- **Idea.** Pack these two groups. Let one warp read multiple chunks per instruction, then
  recover the same order of FP32 additions with shuffles while the block reads the states.
- **Prediction.** More than 5% against the two existing ways of evaluating short mixes.
- **Measured.** Across seven runs on five boards, 315/315 direct cases cleared 5% over the
  faster control, with a 1.155x geometric mean. Including RMS the mean was 1.106x.
  Combining the two kernels of the tail instead had cost 2.5% in an earlier screen.

## Assign the Qwen4 PLE commit planes to cooperating warps

The text executor commits a chain with null parents. Every thread walks
nine rows and the one updating token history can also walk the ancestors.
For a chain all addresses follow directly from the accepted tip. Try
either one or three or nine warps per group and load all old values
before writing any state. Use the same slot pitch and leave trees on the
existing path. Compare against both stock and simple chain specialization,
including rejected tips, long and short chains and every allowed history
size. Expect 5 to 20% for active calls at 8192 channels. Verify entire
buffers against a host reference, including aliases into previous state.

## Apply the Inkling 2 FFN control inside the paired BF16 expansion

- **Seen.** The short FFN controller projected 64 values into two BF16 vectors, wrote them
  to scratch, then read both back to update the state. There are 24 calls per packed pass.
- **Idea.** Compute both 64-row tiles in one CTA, round each coefficient as before, and use
  the two register values for the same tanh update. Keep RMS and the existing plan checks.
- **Prediction.** Save one launch and two BF16 round trips per channel. Target more than
  5% on expansion and control against the best separate implementation.
- **Measured.** Across seven boards, all 336 direct cases cleared 5% against the quickest
  control with a 1.309x geometric mean. Including RMS the mean was 1.177x. Including input
  normalization and Down as well it was 1.054x, with 106/168 clearing 5%.

### Feed Inkling 2's FFN filter from the short expert combine

The separate GPU reduction of eight expert slots writes a BF16 row before a static
four-tap filter consumes it. A block covering 64 channels and T1–8 keeps the same
two BF16 roundings and saves one launch plus a BF16 round trip. A second barrier
protects the three history rows when the ring wraps. Keep the existing paths for
offload, observers, existing combined Down and unsupported layouts.

Predicted over 20% including the short ring. The held-out 2304-channel block 16
filter on synthetic routed rows measured 1.817× over the pair in 240 cells across
3080, 3090, 4080 Super, 4090 and 5070 Ti. The weakest cell was 1.561×. All 500
complete output and state comparisons matched. A paired SM89 graph capture removed
48 nodes at each of T1–8 in fast and exact. Overlap with Down and whole-model
throughput require separate measurements.

### Split the paired score tree after the first XOR in Inkling 2 attention

In the width-128, three-head decode path the first butterfly makes duplicate
partials. One half-warp per key can finish the two trees in the same order.
Broadcast scores on SM86/89. On SM12x exchange maxima, evaluate one weight
per half and broadcast both before zeroing an absent key.

Predicted over 5% in both groups. With public block 14 and 17 biases and
generated cache data, 360 paired timing cells gave 1.113× including the
existing split join, 1.056× on SM86/89 and 1.172× on SM120a. The slowest
cell was 1.001×. The previous conditional shuffle yielded only 1.026× on
SM120a. Output and FP32 split records agreed byte for byte across eight
boards. These numbers concern the isolated attention call.

### Publish eight warp partials once in the Inkling 2 controller input norm

A pair of 2,304-wide inputs uses exactly nine 256-lane strides. There are
24 FFN pair calls and up to 24 Q/K/V joint calls in a repeated pass.
The reduction owns a fresh shared array. Keep the original addition order
but synchronize only after publication. Limit the specialization to T1–8.

Predicted over 5% on both input paths. Across eight boards, all 192 direct
cases cleared 5% at 1.183× overall. The loop bound alone gave 1.084× and
a constant width gave 1.112×. Including Q/K/V Down on block 9 weights,
the 128 cases averaged 1.043×. All normalized rows and projected bytes agreed
with the prior kernels. Whole-model speed was not measured.

### Distribute the gated split-attention join across one warp

One lane per split computes the exponent. Broadcast maxima, weights and
denominators in the original order while reading and writing adjacent
channels together. A 130-float record preserves pair alignment. Keep the
original join when the gate is absent or any pair would be unaligned.

Predicted over 10% on the join. Eight boards from Turing through SM120a
gave 1.302× on all 275 naturally split calls and 1.019× including the
producer. All 120 fixed fan-ins also cleared 5%. Compact runtime-loop
alternatives measured 0.827–0.840×. The static specializations cost
88–127 kB in a separate device object audit. The consumer matched every
output byte with public blocks 18 and 23 and generated KV data.

### Compact the last pass of short plain RMSNorm rows

Between 2,048 and 3,072 channels, a ragged CTA has four full passes and
up to two more. Assign two logical BF16 pairs to one physical lane and
preserve the original tree through half-warp shuffles. Use the exact
pass count, one tail and one barrier. Require aligned packed rows with
at most 16 rows in the grid.

Predicted over 10% on three held-out public norm widths. Seven GPUs gave
1.177× on block 15 vectors at 2304, 2688 and 2816, with a 1.122× minimum.
FinalCheck alone gave 1.037×. The full in-place sweep passed on all 254
eligible widths. Keep longer grids on the original path, since the screen
dipped to 0.992× there. The timings cover just the operation.

### One warp for paired Inkling depth scores

- **Count.** At most 16 live totals per CTA for the paired grid.
  Replace 60 shared totals and two barriers with warp shuffles
  and a single publication of the final weights. Preserve the
  ordered chunk and state sums and the positive-zero term.
- **Prediction.** Aim for 1.15× on the output and 1.05× including
  its unchanged sum producer. Compare fixing nine chunks alone.
- **Measured.** Five GPUs, five real Inkling 2 Mini residual and
  message query banks, generated BF16 states and eight short widths.
  Output 1.151×, minimum 1.077×, both stages 1.064×. Fixing nine
  chunks alone reached 1.121×. The selected dynamic form also covers
  one to eight chunks. Its worst synthetic full pair measured 0.990×.
  CUDA 13.4.59 matched all 80 other entry points on three targets.

### Experts of few tokens on the FP16 tile

- **Seen.** In a prompt of 20 to 400 tokens an expert has 1 to 12. The FP16 tile multiplied 32 columns
  for them, and its look-ahead of one run does not cover a read of memory. These calls are 46 % of a
  prompt of 219 tokens of Qwen3.6 35B UD-IQ3_XXS (RTX 4070 Ti SUPER).
- **Idea.** #2604 computes the groups of eight columns in use and keeps the sums in registers, for
  NVFP4 Downs. Every format and stage has the same waste. While a run is multiplied, the same run of
  the next superblock can be on its way, one read between two products.
- **Prediction.** A third off these calls, 8 % off such a prompt.
- **Measured.** A gate and up + Down of 135 tokens 23 to 37 % shorter in one and two bits, 2 to 20 %
  in three to five (RTX 3060, 3090, 4060 Ti, 4070 Ti SUPER). Such prompts +3 to +18 %. NVFP4 lost up to
  6 % of a prompt on an RTX 4090 and stays as it was on RTX 40. A list of jobs cut at 16 slots won
  under 200 tokens and lost over 300, where a busy expert has more: each job looks at its own count.
  Asking for a whole superblock at once lost in NVFP4, Q5_K and IQ3, and won in IQ2_S, IQ2_XS and, on
  RTX 50, in the gates of IQ3_S. Several CTAs an SM were up to 31 % slower: L1 cannot hold their lines.
- **Decision.** 478.

### MXFP4 experts of nine to sixteen tokens in a round

- **Seen.** A drafted round of gpt-oss-20b with eight chats has 64 tokens, eight for each of the 32
  experts. The step tile took 69 % of it on an RTX 3090. An expert of more than eight tokens had two
  jobs, and each read and decoded the weights.
- **Count.** 45 jobs become 32, 29 % fewer bytes and about 19 % fewer instructions.
- **Prediction.** 857 us a call to 640 or 690.
- **Measured.** 732 us: a job of 16 slots, each job by its own count. The counters then showed 16 warps an
  SM that waited for loads, at 68 % of the memory's speed. Asking for the next step ahead gave nothing.
  By instruction, more than half of the waits were for the four exponents of a step, read one after the
  other where K is no multiple of 128. Two reads of 16 bits instead, and no check between the groups of
  two tiles: 640 us, and 6 to 9 % at every width from one token on.
- **Decision.** Kept on RTX 30 and 40: 495.

### NVFP4's packed signs in every stage of the step tile

- **Seen.** RTX 30 spreads four signs of an NVFP4 bank in software. Of the step tile's kernels only the
  Down of two by two warps did it by one permutation. #2609 proposed the same for the other Downs.
- **Prediction.** The gate and up too: 3 to 7 % of them on an RTX 3060, 2 to 5 % on an RTX 3090, nothing on
  RTX 40.
- **Measured.** Gate and up 10 % shorter on the RTX 3060, 6 to 9 % on the RTX 3090 from eight tokens on, Down
  0 to 3 %. RTX 40 level. Only with 16-bit activations: under `fast` the int8 tile takes these gates.
  In the Down of 512 values, which the general tile of four warps by one takes, 0 to 2 %: not built.
- **Decision.** Kept on RTX 30: 503.

### MXFP4's packed signs in the step tile

- **Seen.** gpt-oss-20b's experts pass at 650 to 720 GB/s on an RTX 3090, NVFP4's at 820 on the same tile.
  The tile with its reads alone, at the same blocks an SM: 790 to 820. So 10 to 18 % was its own work, and
  it spread its signs one by one, as NVFP4's did.
- **Prediction.** 4 to 6 % of a call on the RTX 3090, 6 to 10 % on an RTX 3060.
- **Measured.** 6 to 8 % and 8 to 10 %, the same bytes.
- **Decision.** Kept on RTX 30: 512.

### Two runs of a Q4_K Down by one load

- **Seen.** Two runs of a chunk lie in 16 bytes in a row, and the FP16 tile of a prompt's experts reads them
  by two loads of eight (#2632).
- **Prediction.** 5 to 12 % of the Down.
- **Measured.** 5 to 8 % at 43 and 135 tokens on an RTX 3060 and 3090, 0 to 3 % from 426 on, 1 % on an
  RTX 4090. The gates gained nothing. Under 1 % of a prompt.
- **Decision.** Kept for Downs on RTX 30: 503.

### Half-row bands and full K steps for grouped Inkling controllers

- **Count.** Three rank-64 Down projections at input width 4608
  expose 12 blocks of 16 rows. Eight-row bands double the grid and
  drop half of each block's accumulator exchange. Each warp has
  exactly 18 or nine whole steps depending on the selected split.
- **Prediction.** Aim for 1.10× over the grouped call. Compare a
  half tile alone, a fixed full tile and packed shared partials.
- **Measured.** 8 GPUs, Inkling 2 Mini block 9, T1–8, generated
  BF16 inputs with one and 24 banks. 1.284× over shipping,
  1.073× over the best of shipping and either half-change,
  0.997× vs the packed pilot. Including six real expansions
  at four widths yielded 1.152×. Worst direct ratio 0.985×
  on a 4060 Ti with sixteen K warps. Planner and fallback stay intact.
  Without requiring the K split to match, compare the faster of WK8
  and WK16 on each side per GPU, T and address count. The mean is
  1.249× across 128 cells, with a 1.005× minimum. Changing the split
  is a timing comparison only, because it changes the FP32 fold.
