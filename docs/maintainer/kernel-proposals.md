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

### B. Blackwell MoE expert kernel at 4-8 rows (#619 step 11)
- Regime: the routed experts on GB20x at 4 and 8 rows. They run at 0.74 and 0.63 of the DRAM-bound
  speed, against Ada's 0.91 and 0.81 (DECISIONS 65). The 5070 Ti IQ3_XXS estimate is 7-13 % slow
  at 2-6 rows.
- Law: none yet. The gap map lists MoE under "No law yet". The loss may come from the expert grid
  or from the GB20x tensor rate rather than from the kernel.
- Prototype: `moe_bench` (`r8vs.sh`) and nsys on the 5090 and 5070 Ti at C = 4 and 8.
- Decision: law first, then decide.

### C. Turing int8 tile: dense `w4a8_kernel` and MoE `moe_w4a8` (#619 steps 7-8)
- Regime: int8 prefill on sm_75: 30-34 SM clocks per K, against 12 on Ada. MMQ Q4_K reaches 22 % of
  peak there, against 37 % on Ada.
- Law (partial): Turing's int8 MMA is m8n8k16 only, half the shape of sm_80's m16n8k32, so the facts
  predict about 2x the MMA issues. The measured 2.5-2.8x leaves 30-40 % unexplained.
- Prototype: ncu of `w4a8_kernel` at K 4096 on the 2080 Ti (stalls, issue, ldmatrix count).
- Decision: open. The study (step 7) writes a counted-instruction prediction before the kernel
  (step 8).

### WL509–516. Decode contiguous Q5 MMA stripes per lane

The Q5 BF16 MMA tiles currently give each warp one row of 64
weights and decode one signed pair per lane. Four adjacent lanes
load the same scale and high byte and issue four independent
shared writes. Give one lane an adjacent eight-code stripe using
the existing Q5MmaDecodeAtom and a single 16-byte vector store.
Try four-code and eight-code stripes, aligned pair32 scale reads
and exact integer-to-float decoding with high-bit sign separation.
Preserve the complete FP32 dot order and original scale precision.
For the 64×128 tile the per-step loop falls from sixteen row
passes per warp to four. Predict 1.10–1.40× over the registered
schedules if decode dominates, smaller for bandwidth-limited grids.
Require exact bytes, all legal registered siblings in the same
non-sliced reduction order, 1.05× aggregate and no persistent
loss >2%. Check other Q5 users including LinearAdd before shipping.

### WL517–526. Rebalance Q5 row ownership and materialization

WL510 improved 32-row tiles by 15–29%, but R64 T128 retained
only four warps and regressed by 7–8% at T384–512. At 160
registers per thread this 46 KiB CTA is limited to four active
warps for each of two resident CTAs. Try eight warps, reducing
the 128 FP32 accumulators per lane to 64 and doubling parallelism
for the same staged input. Compare 32- and 16-row warp heights,
each with paired vs striped decode. Probe independent transfer
to R32 T128 and R64 T96. Forecast 1.15–1.40× over the original
if lane parallelism outweighs the increased ldmatrix traffic.
Keep the same byte and performance gates.

### WL527–532. Q5 32-row full-width MMA transfer

The 8-warp 16×32 variant (WL518) gained 1.23–1.35× for
32-row tiles, while 64×128 still lost up to 3%. Leave 64×128
alone. Compare this nominee across each registered R32 T128
projection and its pointwise residual epilogue, with R64 T128
and R64 T96 K128 as physical sibling tiles. Compare the R32
T32 K128 residual projection as a transfer check. Require
same bytes and gates, warm and cycling matrices, use only
feature or geometry constraints supported by independent reruns.

### WL554–571. Q5 scale slabs and deep row-panel staging

WL527 beat registered R32 T128 by 1.13–1.34×, but the wider
siblings were faster on several intervals. A K64 tile re-reads
the same two scales for two rows of K steps, and K128 reloads
the same aligned pair twice in one step. Instead stage eight
scales per aligned 16-byte copy every eight groups. Alternate
slots at slab boundaries to protect in-flight reads. Probe K128
with one activation stage, one or two weight stages, several
warp layouts and preloaded high bytes. Preserve legal fallback
for incomplete rows, unaligned scales or short K. Predict up to
1.25× over the stripe-only pilot on masked widths, require the
same byte and performance gates against registered siblings.

### WL582–588. Transfer slab decode across both Q5 consumers

The one-stage R64 T96 K128 tile with 32×16 warps improved
over its paired-load sibling by 15–33% at N5120 K6144 and 28%
for the residual update at K17408. At T161–192 the R64 T64
K128 variant also beat the physical R64 T96 sibling by up to
55%. Freeze a transfer probe of both sizes on Linear and
LinearAdd including against the registered R32 T128 launch and
alternate R64. Include T97–128 and larger existing 96- and
128-column schedules for transfer, accept only complete rows
and scales with suitable pointer and group alignment.
Expect 1.10–1.40× over the best. Same gates apply.

### WL593–599. Q5 scale-panel occupancy across both epilogues

WL582's 64×96 tile lost on SM120. Its 384-thread CTA used 88
registers per thread on SM120 and 64 on SM89. The two CTAs
allowed by shared memory need 67,584 registers on SM120, over
the 65,536 limit. Require two blocks in launch bounds there as
well. Both 64×64 K128 and 64×96 K128 staging fit this occupancy.
Choose 96 columns only when that removes a CTA wave at two
blocks per SM. Check a 96-column schedule with six warps and
the wide 128-column route as alternatives. Also exercise the
32×32 K128 pointwise residual winner, including alternative
schedules and masked tails. Forecast >=1.10× over the strongest
matched alternative in T161–192 and >1.05× for T193–256 where
the old width is nearly full. Same numerical and transfer gates.

### WL604. Check integrated Q5 slab decode

A production specialization uses a 16-byte scale row for eight
groups, protected by the same weight-stage slots. Restrict its
admission to fully aligned K/rows on native BF16 tensor hardware.
Compare using the existing contiguous Q5 decoder with the pilot's
nibble-minus-sign result and require no lost gains after code
integration, including the pointwise residual epilogue.

### WL617. Transfer a shared Q5 scale panel to projection and residual

At T193–256 and in the wide R64 route the earlier proposal
loses to at least one matched schedule (as low as 0.923×).
Keep those dispatches intact. Check only the three-tile T65–96
R32 T32 residual and the two-tile T161–192 R32 T128 projection
and residual. The latter can remove one quarter of scheduled
columns with two 96-column or three 64-column tiles. Use the
96-column tile only if it saves a two-block wave. Require
1.05× over the best equal-arithmetic alternative, exact bytes
on every width, no repeatable losses over 2%, and transfer
to cycling weights. Also time adjacent sliced-K launches for
context. They apply scales after the partial dot products and
cannot serve as a byte oracle. Forecast 1.10–1.35×.

### WL647. Real-weight holdout for WL617

Replay the Qwen3.8 27B DFlash2 layer 0 down projection,
materialized as Q5 G64 with the repository converter. Use
seeded BF16 activations and both the identity and pointwise
residual epilogues at all 32 admitted widths. Forecast at
least 1.10× on the local native BF16 device. Require the
same exact-byte gate and relative L2 under 1/256 against
sampled FP64 dots on the rounded BF16 weights.

**Outcome (WL617 and WL647).** One shared specialization,
limited to native BF16 tensor hardware, complete K512 weight
panels, complete 64-row groups and 16-byte aligned scales.
Stock `be4cf0f8b` stays in place outside the two admitted
bands, including the separately rounded residual collective.

Two CUDA Graph A/B/B/A runs per case with ten warmed event
samples per leg, medians within each leg, mean A / mean B per
run and geometric mean across runs and cases. All ratios below
are kernel times only. The seven boards were 3090, 4060 Ti,
4070 Ti, 4070 Ti SUPER, 4090, 5070 Ti and 5090. Tested all
161–192 widths for both 5120×6144 and 5120×17408 projections
and pointwise additions, plus all 65–96 widths for the 6144-K
pointwise addition. Every output byte and trailing guard agreed.

| Comparison | Cases | Geomean | Minimum |
| --- | ---: | ---: | ---: |
| Registered schedule, same weights | 1120 | 1.6609× | 1.0911× |
| Fastest matched non-sliced schedule | 1120 | 1.3039× | 1.0344× |
| Registered, cycling ≥128 MiB of codes | 140 | 1.6143× | 1.0299× |
| Unchanged dispatch controls | 84 | 1.0005× | 0.9821× |
| DFlash2 layer 0 down projection | 64 | 1.4041× | 1.2931× |

The matched comparison takes the smallest paired ratio for
each case among the R32 T128, R64 T96 and R64 T128 kernels.
R32 T32 is included throughout T65–96 and at T161,176,191,192.
The epilogue and reduction order are identical within each
comparison. 1111/1120 reached 1.05× even against this set.
The 4090 identity projection at K6144 T191 took 301.31 → 107.86
µs. On the 4070 Ti the corresponding instruction count fell
from 71.4M to 55.3M and global-load sectors from 14.68M to
8.26M. The measured matched gain met the 1.10–1.35× forecast.

This establishes a gain for the existing scaled-weight BF16
contraction. A separate timing of nearby sliced-K schedules
used a different numerical algorithm, scaling partial dots
in FP32. That alternative was faster at 71 of 140 sampled
points, by more than 2% at 63. Its best time divided by the
panel time averaged 0.9879× (minimum 0.6776×). There is no
claim to be fastest across the two numerical algorithms.

The real-weight holdout used Qwen3.8 27B DFlash2 BF16 weights
converted by `quantize_grouped_rows(kQ5)`, seeded synthetic
activations and both epilogues on the 4070 Ti. All 64 widths
and epilogues were byte-identical to stock. The largest
relative L2 against sampled FP64 dots on the rounded weights
was 0.001779. The projection and addition conformance tests
passed, including graph tails. Compute Sanitizer memcheck,
racecheck and synccheck passed on a reduced three-panel case
for all three layouts.

### D. Gemma 4 int8 KV plane for sm_75/80/86 (#619 steps 9-10)
- Regime: Gemma 4 attention below sm_89 (`kGemma4Fp8Hardware = arch >= 89`). The KV stays BF16
  there, which means twice the bytes and half the context.
- Law: long-context decode is bytes-bound on Ampere (1.0-1.16 of DRAM time). On Turing it is
  SM-bound, so the gain there is capacity, not speed.
- Variant: an int8 plane through the FP8 plane's "codes widened in registers" mechanism
  (`fp8_row.cuh`).
- Prototype: `gemma4_attention_bench` on the 3060 at 24K, then `mdecl.sh`.
- Decision: open. It is a B1 byte class, so the choice must be a fact of the arch.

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
### CW04. Reduce the eight INT8 cache group maxima with warp instructions

Full INT8 cache rows need eight maxima across four G64 groups in K and V. Replace 40
shuffle/comparison stages by eight native integer maxima on SM80+. A lane with two NaNs
contributes zero, which leaves the positive-scale test unchanged even when the whole group is
NaN. Keep the Hadamard order and the represented scale.

Expect 0.73–0.94 times the old duration. Frozen 2026-12-27. Require exact bytes, independent
operator checks, at least 1.05× geometric mean throughput in the target regime on two
architectures and no repeatable loss over 2% on changed paths.

D=256, two or four KV heads. Direct widths 1, 4, 8, 32, 127, 128, 129, 512 and 2048.
Four-request masked widths 1, 3, 64 and 129.

Synthetic CUDA graph ABBA on nine devices, two sweeps with different seeds, page offsets and
reverse suite order. Each arm uses the median of seven replays after warmup. A replay has 32
launches through T128 and eight above it. Speedup is (A1+A2)/(B1+B2) for the isolated kernel.
All output planes, untouched slots and scale bytes matched the original implementation. The
combined KV changes passed the operation oracle on all nine cards.

Against be4cf0f8b on the changed path, 361 of 364 comparisons reached 1.05×. The geometric mean
was 1.198× and the minimum 1.027×. No active case lost over 2% on both sweeps. On 104 controls
the geometric mean was 1.002× with a minimum of 0.986×. 0 control cases were below 0.98× in both
sweeps.

The original shuffle reduction is retained below SM80. A separate attempt at fused butterfly
arithmetic missed the speed target and was discarded.

Times are geometric means across the affected sizes and both runs per GPU. Ratios use unrounded
times. No model-level timing is inferred.

| GPU | Path | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---|---:|---:|---:|---:|---:|
| RTX 3090 | INT8 | 3.784 | 3.146 | 1.203× | 1.065× | 52/52 |
| RTX 4060 Ti | INT8 | 3.227 | 2.641 | 1.222× | 1.162× | 52/52 |
| RTX 4070 Ti | INT8 | 3.137 | 2.588 | 1.212× | 1.156× | 52/52 |
| RTX 4070 Ti SUPER | INT8 | 3.033 | 2.532 | 1.198× | 1.027× | 51/52 |
| RTX 4090 | INT8 | 2.995 | 2.531 | 1.183× | 1.077× | 52/52 |
| RTX 5070 Ti | INT8 | 2.748 | 2.301 | 1.195× | 1.036× | 50/52 |
| RTX 5090 | INT8 | 2.606 | 2.214 | 1.177× | 1.071× | 52/52 |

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

### BP01. Coalesce SwiGLU projection reads and stores

- **Regime.** The pointwise side of the gap map's SwiGLU, separate BF16 gate/up (dense
  and DFlash) and slices of a joint projection (Qwen3.8 dense FFN). Also see BP02–07
  below for the other post-projection kernels. These are isolated Ops, no model share.
- **Method shared by BP01–07, frozen 2026-12-27.** Compare against 7cb3dbc3d, same
  Release compiler flags, CUDA graphs, warm-cache ABBA in a lab driver using production
  kernel and launch source. Transfer from RTX 4070 Ti to at least one other chip
  among GA10x, AD10x and GB20x. For each proposal require >=1.05x geometric mean
  throughput in the target shapes, preserve finite BF16 outputs against the original
  route and compare with an independent FP64 calculation. Investigate any repeatable
  loss over 2% out of regime and narrow or discard that change. Timings are A/B per
  call or per pair of calls where fused. Output rounding and algebra must not change.
  No board names in dispatch, workspace, extra launches or global state.
- **Law.** A lane's four adjacent pair instructions per plane are 16 bytes apart
  across lanes. The warp issues 4 x 16 sectors of 32 bytes per plane instead of
  16 with a 128-bit access. Two reads plus a write cost 6 bytes/element to DRAM
  in both cases (11.9 us per million at 504 GB/s on 4070 Ti, gpu_facts.json). Only the issue and cache transactions can fall.
- **Variant and prediction.** Pack all eight adjacent elements if the source strides
  and addresses permit. At D=12288 or 17408 and T=64,256 expect 0.60–0.92 times
  original time on the three architecture groups. Control T=1 and 8.

### BP02. Address the row of a sliced sigmoid gate by CTA

- **Regime.** Qwen and dense packed attention gates, contiguous x, strided gate.
- **Law.** Each thread currently divides a 64-bit dynamic element index by the
  row size before its 16-byte gate read. At 6144 x 256 this is 196608 divisions
  with quotient reconstruction for 9 MiB total traffic. One y coordinate per CTA
  removes the quotient. A 128-thread CTA covers a whole 1024-element tile.
- **Prediction.** BP01 method. For D=4096,6144 and T=64,256 expect 0.64–0.92
  times the original. Check T=1,8 and a partial tile, preserve the PDL trigger.

### BP03. Address both GeGLU column planes directly

- **Regime.** Gemma 4 GeGLU, both a packed MLP and a sliced PLE multiplier.
- **Law.** One signed dynamic division per pair dominates the address dependency
  before 8 input bytes and 4 output bytes. For D=12288,T=256 the current grid
  does 1572864 divisions. Give each CTA one column and 128 pairs instead.
  Packed and separate planes share a single kernel using independent strides.
- **Prediction.** BP01 method. At D=8192,12288 and T=64,256 expect 0.45–0.85
  times the original with unchanged tanhf and FMA. Check D=256 PLE and T=1,8.

### BP04. A single packed add per BF16 residual pair

- **Regime.** Residual addition on dense Qwen, DFlash and Inkling.
- **Law.** Replacing four conversions, two adds and one pack per pair by an
  explicitly rounded pair addition removes up to six instructions per 12 B.
  BF16 addition cannot double-round through FP32: at an exponent distance over
  16 the smaller operand is too small to affect BF16 rounding, otherwise the sum
  fits the 24-bit significand. Use only where the hardware supports BF16.
- **Prediction.** BP01 method. D=4096,5120, T=64,256, warm resident inputs:
  0.70–0.94 times original. Check tiny and large widths. Cold traffic unchanged.

### BP05. Fuse a projected bias into a residual update

- **Regime.** Attention output and FFN down projection in the Qwen vision encoder.
- **Law.** With the vector bias cached, the two calls read/write 4+6 bytes per
  element. Elide the first write and second read, keeping its BF16 rounding
  in registers. Two launches become one. Projected data is dead after the sum.
- **Prediction.** BP01 method. D=1152,1536, T=64,256,1024: 0.48–0.78 times
  the paired time. Check odd widths and the tail. No intermediate storage.

### BP06. Fold a projected bias into GELU

- **Regime.** The same vision encoder's FC1 and merger use Tanh and Exact.
- **Law.** A cached bias plus 8 B per activation becomes a bias plus 4 B
  by feeding the rounded BF16 bias sum directly to the existing GELU expression.
  One launch remains. Unlike BP05 the special function cost stays on the critical path.
- **Prediction.** BP01 method. D=4304,4608, T=64,256,1024: expect 0.55–0.87
  times paired time. Check both formulas separately and include misaligned input.

### BP07. A packed logit softcap

- **Regime.** Gemma 4 and Inkling output heads, aligned groups of eight logits.
- **Law.** At 262144 logits, 131072 threads currently perform an indexed pair
  operation, an explicit scalar-tail check and two tanhf calls. Packing four
  pairs together leaves 32768 threads computing the same tanh at 1 MiB per
  column, with one quarter as many addresses and no scalar tail.
- **Prediction.** BP01 method. At 131072 or 262144 rows and 4,16 columns
  expect 0.62–0.93 times the original. Check C=1, odd and padded tails.

### BP01–07. First screen and follow-up predictions (2026-12-27)

- Warm ABBA on GV100, 2080 Ti, 3090, 4060 Ti, 4070 Ti, 4070 Ti SUPER, 4090,
  5070 Ti and 5090. BP01 gains 1.09–2.93x dense except GV100 at 0.986x and
  1.14–3.06x sliced. Short dense rows lose up to 9%. BP02 gains 1.01–1.08x
  at 64/256 and 1.06–1.22x at 1/8. BP03 misses its prediction (0.95–1.19x,
  packed) and BP04 regresses about 10% on GB20x. BP05 and BP06 pass on every
  board (1.59–1.95x and 1.69–2.11x). BP07 fails the local screen (0.905x
  on 4070 Ti) and is discarded. Every compared result matches baseline.
- **Second screen, same method.** BP01 use the pair route for fewer than 256
  1024-element CTAs, keeping the packed load above this crossover. Expect
  0.98–1.02x for short cases, at least 1.10x on SM75+ for long cases. Also
  test 6144 and 14336 rows. BP03 try a native four-element access to halve
  CTA and addressing overhead per element at wide D. Expect 1.05–1.20x at
  D>=4096 vs original. BP04 try one pack per thread without the grid-stride
  loop for aligned data. Avoid two 64-bit adds and a branch on a single pass.
  Expect 1.05–1.20x for T>=64 on Ampere through Blackwell, 0.98–1.05x on older
  chips. Reject if a second chip regresses.

### BP08. Stream aligned bias at large column counts

- **Regime.** Qwen vision QKV, FC2 and output bias, D=3456,4608,5120.
- **Law.** The current dispatch switches back from 128-bit to four scattered
  32-bit lane accesses for long sequences. Retain the coalesced 128-bit loads
  and change four serial rows per CTA to one, giving more independent loads.
  At D=4608,T=4096, one write plus a read transfer 72 MiB at minimum.
- **Prediction.** BP01 method. T=1024,4096: 0.55–0.92 times current. Check
  T=1,64,256 and odd or misaligned fallback. Include T=8192 at D=4608 to
  cross the 32 Mi-element cache cutoff.

### BP09. Combine patch bias with vision position interpolation

- **Regime.** Vision patch projection before position lookup, D=1152,1536.
- **Law.** A live patch is updated twice. Merging bias and bilinear position
  updates saves 4 B per element and one launch, retaining the indexed table
  traffic and BF16 sum rounding. At D=1152,T=1024, about 4.5 MiB is saved.
  Broaden the 1152-specific pair addressing to any aligned even width. One
  128-thread CTA per 256 features no longer needs a shared-memory barrier
  when controls are read directly for the owning patch.
- **Prediction.** BP01 method. T=64,256,1024: 0.52–0.88 times current at
  D=1152, 0.25–0.75 at D=1536. Check partial tiles, odd and misaligned data.

### BP01–09. Broad screen and retained scopes (2026-12-27)

- BP08 loses 7–11% at 1024 columns on 4070 Ti. Keep the existing reuse.
  BP09 gains 1.91–2.33x on nine GPUs. BP03 now gains 1.06–1.46x packed
  and 1.04–1.10x on PLE slices. The large Volta cases run up to 10% slower.
- BP01 loses on Volta inputs fitting in its cache. Three planes consume
  6 bytes/element. A 2 Mi-element floor puts 12 MiB of traffic above the
  cache and uses the existing pair route for smaller operands on SM70.
  Expect 1.09–1.50x on this subset, unchanged short shapes elsewhere.
- BP04 still costs 4–11% at 1024 tokens on Blackwell. Keep the old grid-stride
  route in the bandwidth regime. Use the single-pass kernel for at most 128
  CTAs of 1024 elements (one 256 KiB plane). Expect 1.08–1.22x at T=1,8,
  repeat on new widths and check T=16. Neither of the rejected BP04 long
  variants counts as an improvement. BP01 method throughout.
- BP03 retain one pair/thread at D*T>=2 Mi on SM70. The first screen showed
  almost neutral performance at these large sizes. At 6 B/element this region
  is bandwidth limited. Predict 0.98–1.03x there.
- BP02 repeatedly loses ~9% at D=3072,T=256 on GV100 and D=4096,T=256
  on 5090. Keep the 1D streaming route for more than 512 Ki elements or
  fewer than 256 channels. The 2D route then has at most 2048 columns and
  needs neither a stride loop nor a per-lane division. Predict 1.08–1.25x
  at T=1,8, up to 1.10x at T=64 and unchanged at T=256.
- BP03 repeats a 2.8% loss for 256-wide PLE at 1024 tokens on 4090.
  Two pairs/thread let one 64-thread CTA cover a full 256-wide column,
  halving live addressing lanes even here. Test the same four-wide access
  below D=512 whenever D>=256 and aligned. Predict 1.05–1.20x at T>=256
  vs original with no repeated short-shape losses. Keep the two-wide
  fallback for unaligned columns.
- BP03 64-thread trial loses up to 17% at 384 rows, 1024 tokens. Discard it.
  Keep the original streaming kernel for separate narrow inputs spanning a
  partial CTA or more than 64 columns, and the 128-thread variant on short
  whole-CTA columns. BP02 now restricts its 2D route to <=64 columns as
  well as <=512 Ki elements. The fourth screen found 4–7% losses at the new
  128/256-token probes. These changes select already measured code paths.
- BP03 D=12288,T=8 repeats at 0.975x on Turing, 1.052x on 3090 and
  1.091x on 5090. Before native BF16, small grids benefit from exposing
  two independent threads per four values instead of one. Use the original
  BP03 single-pair variant below 128 Ki elements on SM70/75 (up to 256
  four-wide CTAs). Predict 1.00–1.10x in the latency regime and check
  the full short sweep on both chips.
- **BP03 final scope correction.** The repeat on GV100 confirms 0.971x at
  8192x8. The same small-input guard that repaired Turing is counterproductive
  on Volta. Keep the two-pair short path measured in point5 on SM70 and the
  single-pair short path measured in point7 on SM75. This combines the existing
  build choices without adding another kernel or dispatch threshold. Confirm
  on both chips against the original. Expect 1.00–1.10x in the latency regime.

### BP01–09. Final paired measurements (2026-12-27)

Baseline 7cb3dbc3d, also identical to be4cf0f8b for these original kernels and
launchers. Seeded BF16 activations at Op dimensions, CUDA graphs and events,
ABBA with the median of nine warm replays per leg. Each replay restores in-place
inputs and performs 96 calls below 400,000 elements or 32 otherwise. A and B
are geometric means of the leg-pair averages in microseconds per logical call.
A fusion's A includes both original launches. Checks use a separate single call,
full BF16 equality, guards, preserved inputs and an independent FP64 calculation
at stride max(1,n/65536). This measures isolated kernel time on warm tensors.

| Op | Columns | Cases | A us | B us | A/B | GPU geomean range |
|---|---|---:|---:|---:|---:|---:|
| BP01 SwiGLU | 64,256 | 90 | 10.451 | 5.921 | 1.765 | 1.035–2.795 |
| BP01 projection slices | 64,256 | 90 | 10.739 | 5.662 | 1.897 | 1.150–2.839 |
| BP02 sigmoid rows | 2,4,8,64 | 216 | 1.680 | 1.491 | 1.127 | 1.089–1.207 |
| BP03 GeGLU | 64,256 | 90 | 6.797 | 5.440 | 1.249 | 1.083–1.460 |
| BP03 separate PLE planes | 64,256 | 54 | 1.199 | 1.156 | 1.037 | 1.019–1.060 |
| BP04 residual | 1,8,16 | 162 | 1.170 | 1.030 | 1.137 | 1.088–1.223 |
| BP05 bias + residual | 64,256,1024 | 108 | 4.360 | 2.452 | 1.778 | 1.598–1.972 |
| BP06 bias + tanh GELU | 64,256,1024 | 108 | 8.903 | 4.583 | 1.943 | 1.758–2.121 |
| BP06 bias + erf GELU | 64,256,1024 | 108 | 9.147 | 4.737 | 1.931 | 1.687–2.106 |
| BP09 bias + position | 64,256,1024 | 108 | 6.289 | 2.995 | 2.100 | 1.916–2.336 |

- The nine GPUs are listed in the first screen. In the complete grid including
  controls, 1,402 of 2,052 timing cells reach 1.05x. These are seven mechanisms.
  PLE misses 1.05x at the target, as does dense SwiGLU on GV100. BP02 and BP04
  qualify in their narrowed short regimes. The one cell below 0.98x is
  Turing SwiGLU slices 12288x8 (0.974x on an unchanged launch path). The
  final GeGLU checks give 1.006x on GV100 8192x8 and 0.993x on 2080 Ti
  12288x8.
- The initial BP02 lab called the strided launcher directly even at T=1.
  A one-column view is contiguous by Tensor::is_contiguous, so this would
  misattribute a gain to single-token decode. The final suite calls both
  full sigmoid_mul wrappers, counts T=1 as an unchanged control and adds
  T=2,4 to the short strided coverage.
- Repeated calls inside a timing graph mutate activations. As a sensitivity
  control on 4070 Ti, one logical call per replay, 39 samples per leg, restored
  input and 256/1024 columns gave 1.711x, 1.755x, 1.701x and 1.655x for BP05,
  BP06 tanh, BP06 erf and BP09, respectively. All 32 cases exceed 1.05x.
- Reproduction in the paired lab package: generate the translation unit with
  `python3 make.py` from the candidate checkout. Compile with `nvcc -O3
  -std=c++20 -arch=sm_${SM} -DNINFERNO_BUILD_ARCH=${SM} point.cu -o point`.
  Run `./point 1234569` on each board. CUDA 12.8 on SM70, 13.4 otherwise.
  The final table uses a single suite (point9) on all nine devices.
  The production Op tests add_bias, gelu, vision_pos_embed, residual_add,
  silu_mul, sigmoid_mul and gemma4_fused also pass on the local 4070 Ti.
### WL738–743. Eliminate Q6 sliced-K shared bank conflicts

In the Q6 sliced-K kernel a warp reads one four-byte code
word per lane group, for eight different rows. Four K warps
stride 128 bytes between code rows, and 64 between high
rows, producing eight- and four-way bank conflicts. XOR
the local row into the 16-byte copy destination, separately
for code and high planes. A warp then addresses eight bank
groups, preserving alignment, K order and the exact shared
footprint. Check each plane separately before combination.
Also test direct BF16 mantissa expansion of signed six-bit
integers against the integer-to-float baseline, in isolation
and with the conflict-free layout. Predict 1.10–1.40×
for the layout and 1.05–1.20× for decoding. Require byte
identity, >1.05× over the fastest same-order schedule,
and no repeatable losses over 2%. Check actual 248320-row
language heads and the 1152-row vision geometry separately.

### WL744–749. Reuse 32-bit Q6 high words for paired MMA fragments

The initial conflict-free decode reached 1.23–1.38× in four
vision schedules, but only 1.00–1.08× on language heads.
In each K16 step four consecutive high bytes carry both of
a lane's partial operand pairs. A single broadcast high-word
read and one lane-dependent shift serve them together. Keep
the original K order and compare shared code swizzle, high
swizzle, and the original row order. Separate weight-tile
validity from activation masks for the complete weight cases.
Forecast 1.12–1.3× on the vision projection and 1.05–1.12× on
the longer output heads. Same exact-byte and transfer gates.

### WL750. Transfer the Q6 warp layout across both large and small rows

The shared-word and swizzle combination retained byte
identity. On the local board vision gained 1.22–1.46× for
four K warps, but only 1.05× for two. Language heads
showed 0.99–1.09×. Compare the full combination, layout
alone, and adjacent W4 schedules against the exact
registered geometry. Check all active widths or boundaries
with aligned R and K and include language and vision paths.
Require strict performance against same-arithmetic schedules.
Predict 1.10–1.25× on vision with lower parity on the
language cases. Never reorder dot operands.

### WL794. Q6 four-warp masked and unmasked bank layout

In the seven-device pilot the R32 T16 head cycled large
weights with little benefit on 4060 Ti, 4070 Ti and 4090,
down to 0.95× vs the fastest wider sibling. Keep that
schedule and two-warp reduction unchanged. The other
four-warp schedules gained across both shape families.
On a full T32 strip a second nearly full wave of R16
CTAs can be slower than one wave of R32. At 144 CTAs
on 82 SMs this cost 9% vs R32. Try R32 with the new
layout only if it covers >=75% of all SMs without
needing a second wave. Keep masked tile boundaries and
all other schedule sizes. Test all vision widths through
384, sample every changed language width, include
unchanged controls and retest against all same-order
competitors. Expect 1.15–1.30× and no persistent
regressions over 2%. Check actual bank traffic separately.

### WL810. Reclaim inactive Q6 accumulator columns

The integrated layout removed nearly all measured bank
conflicts on the local test. At vision T36–48, two T32
tiles still compute 16–28 unused columns. Against a
two-tile T24 sibling this lost 8–11%. Try the same banked
R16 kernel with T24 whenever ceil(T/24) == ceil(T/32)
for an original 32-column strip. Retain all other calls,
including the R32 wave policy and head schedules. Verify
the resulting T36–48 and T68–72 regions against the same
full set of controls. Expected 1.10–1.25× over the best.

### WL843. Pack the masked Q6 wave after trimming columns

The 24-column strip fixed the register waste at 36–48 and
68–72. A held-out 60-token call has the same 144 CTAs as
the complete 64-token call. Its 82-SM result still trails
an R32 alternative by 6% although the registered schedule
improved. Apply the same activation-sharing rule to partial
strips when the T24 variant cannot reduce work at equal
grid size. Repeat all widths in the original R16 T32 route
and keep the exact gates. Expect 1.10–1.25× over best.

**WL843 result.** Land one W4 bank layout with the paired
high-word decode, leaving R32 T16, W2, padded or partially
stored weights, insufficient scale alignment and devices
without native BF16 on their old routes. No bit-packing,
public shape, dot order, scale timing or reduction changes.

Two independent Graph ABBA runs per case on 3090, 4060 Ti,
4070 Ti, 4070 Ti Super, 4090, 5070 Ti and 5090. Each leg
uses ten warm event samples and their median. Take ratios
of paired-leg means and geometric means across runs and
cells. Use the final R16 T32 retest in place of its pilot
at every T28–80. Compare every width with all six W4
schedules (R16 T8/24/32 S2, R32 T16 S2 and T32 S1/S2).
Each case checked all output bytes and a 16-byte guard.

- Vision N1152 K1536, T8 through 384 by four, 665 changes.
  1.346× vs registered, 1.277× vs fastest matched, min 1.037×.
- Language N248320 K2048/5120, T17–32 plus T3–8 on K5120.
  Against fastest matched, 112 and 154 changes at 1.246×
  and 1.193×. K5120 minimum 0.995×. Unchanged R32 T16
  and W2 controls gave 1.001× across 42 cases.
- Pooled 931 changes, 1.310× registered, 1.259× fastest
  matched, 896/931 at least 1.05× vs fastest. Kernel only.
- On the 4070 Ti, T256 vision fell from 31.54 to 23.01 µs.
  A separate Nsight Compute sample showed 2,215,306→4,241
  shared-load bank conflicts despite instructions rising
  from 6.15M to 6.51M. This supports the layout rationale.
  SM89 Q6 Linear and Gemma 4 Q6 tests passed, including
  graph coverage. Memcheck, racecheck and synccheck passed
  across five reduced K1024 tile configurations.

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

### CW07. Share NVFP4 KV group encoding across two lanes

After the Hadamard transform, the original code gave one 16-element group to a lane and left
half the warp idle. Give each lane eight values, share a maximum with the neighbor and use two
32-bit writes. XOR the shared row index into its column so the 32 lanes read 32 different banks.
Keep exact FP32 divisions and the existing E2M1 and E4M3 packing. Scratch size is unchanged.

Expect 0.58–0.91 times the old duration. Compare against CW01 as the incremental baseline.
Frozen 2026-12-27. Require exact bytes, independent operator checks, at least 1.05× geometric
mean throughput in the target regime on two architectures and no repeatable loss over 2% on
changed paths.

D=256, two or four KV heads. Direct widths 1, 4, 8, 32, 127, 128, 129, 512 and 2048.
Four-request masked widths 1, 3, 64 and 129.

Synthetic CUDA graph ABBA on nine devices, two sweeps with different seeds, page offsets and
reverse suite order. Each arm uses the median of seven replays after warmup. A replay has 32
launches through T128 and eight above it. Speedup is (A1+A2)/(B1+B2) for the isolated kernel.
All output planes, untouched slots and scale bytes matched the original implementation. The
combined KV changes passed the operation oracle on all nine cards.

Against CW01 (software encoder) on the changed path, 912 of 936 comparisons reached 1.05×. The
geometric mean was 1.185× and the minimum 0.978×. No active case lost over 2% on both sweeps.

All nine boards use the new distribution. No new byte layout or scale convention. Include both
NVFP4 and asymmetric K8V4. The incremental mean is smaller than the most optimistic prediction.
A separate comparison to master is in the review data.

Times are geometric means across the affected sizes and both runs per GPU. Ratios use unrounded
times. No model-level timing is inferred.

| GPU | Path | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---|---:|---:|---:|---:|---:|
| Quadro GV100 | NVFP4 | 7.365 | 5.819 | 1.266× | 1.167× | 52/52 |
| Quadro GV100 | K8V4 | 7.164 | 6.479 | 1.106× | 1.052× | 52/52 |
| RTX 2080 Ti | NVFP4 | 5.794 | 4.533 | 1.278× | 1.208× | 52/52 |
| RTX 2080 Ti | K8V4 | 5.977 | 5.317 | 1.124× | 1.083× | 52/52 |
| RTX 3090 | NVFP4 | 5.461 | 4.278 | 1.277× | 1.226× | 52/52 |
| RTX 3090 | K8V4 | 5.340 | 4.766 | 1.120× | 1.103× | 52/52 |
| RTX 4060 Ti | NVFP4 | 4.529 | 3.505 | 1.292× | 1.177× | 52/52 |
| RTX 4060 Ti | K8V4 | 3.730 | 3.183 | 1.172× | 1.128× | 52/52 |
| RTX 4070 Ti | NVFP4 | 4.261 | 3.313 | 1.286× | 1.210× | 52/52 |
| RTX 4070 Ti | K8V4 | 3.444 | 2.927 | 1.177× | 1.122× | 52/52 |
| RTX 4070 Ti SUPER | NVFP4 | 4.047 | 3.145 | 1.287× | 1.233× | 52/52 |
| RTX 4070 Ti SUPER | K8V4 | 3.280 | 2.798 | 1.172× | 1.127× | 52/52 |
| RTX 4090 | NVFP4 | 3.937 | 3.086 | 1.276× | 1.206× | 52/52 |
| RTX 4090 | K8V4 | 3.217 | 2.751 | 1.169× | 1.111× | 52/52 |
| RTX 5070 Ti | NVFP4 | 2.935 | 2.675 | 1.097× | 0.999× | 47/52 |
| RTX 5070 Ti | K8V4 | 2.608 | 2.402 | 1.086× | 1.001× | 43/52 |
| RTX 5090 | NVFP4 | 2.756 | 2.505 | 1.100× | 0.978× | 49/52 |
| RTX 5090 | K8V4 | 2.449 | 2.253 | 1.087× | 1.016× | 45/52 |
### WL758–765. Fuse Q4 dequantization into the warp MMA load

An R64 K64 Q4 tile stages 2 KiB of packed codes and then
materializes 8 KiB of BF16 weights in shared memory. The
staged weights require another CTA barrier and an ldmatrix
per fragment. Try a warp owning complete 16-row strips
across the token dimension, with each lane expanding its
four A words in registers just before MMA. This avoids
cross-warp replication of the decode while preserving dot
order. Contrast direct integer and mantissa conversion,
with and without row swizzling. Forecast 1.10–1.30× for
compact K or activation widths if the accumulator file
fits. Require byte identity, 1.05× against the fastest
same-order unsliced route, and no repeated loss over 2%.

### WL766–775. Q4 register decode for the narrow MMA launcher

K64 direct fragments on the R32 T32 vision case reached
1.43–1.5×, while larger T and long K lost up to 39%. Sweep
32, 48, 64 rows with the full 32-column warp and two to
four stages. Check all R32 T32 routes at both image and text
geometries. Compare the three-stage K64 tile and adjacent
48/64-column schedules. Predict ≥1.10× over the best
unsliced route on shorter K. Reject the generalization if
not competitive.

### WL776. Q4 full-strip transfer and competing wider schedules

The four-warp R64 T32 direct decode reached 1.54–1.73×
on the narrow routes. Screen all four registered matrices,
including the partial 4304-row case and both mask states.
Compare against all unsliced schedules at 32 through 128
columns, including both 112/120 layouts. Check R64 T64
and R64 T96 register strips as transfer controls. Expect
1.10–1.35× against the fastest alternative where the
logical width needs narrow tiles. Same transfer gates.

### WL802–809. Masked Q4 staging and conflict-free four-word copies

The broad R64 T32 transfer held a geometric lead over every
schedule, but single device-widths dropped to 0.96× against
the fastest sibling, and the 5090 ran near parity. Each
packed row is 32 bytes. Row r and r+4 alias the same banks.
Exchange only those rows' 16-byte halves in shared memory
and retain the original arithmetic. Also compare unrolling
the two small per-thread copy loops, filling masked codes,
scales and activations through cp.async zfill and requiring
complete 128-element K pairs. Retest two and three stages.
Expect a further 3–10% for masked tiles and full columns,
where the two-way bank conflict remains. Reject if the
wider geometry no longer transfers across devices.

### WL817–824. Rejoin adjacent Q4 groups at the producer

Eliminating the remaining shared code conflicts did not
improve the T32 pilot on SM89. The original K64 tile
loads both scales separately on each K step and waits
twice for two consecutive groups. Stage the two groups
together, using one aligned scale-pair transaction and
two adjacent 32-byte code records for eight ordered
MMAs. Test R32 and R64 plus both conflict-free and
plain shared copies. Compare activation and weight cache
hints. Forecast 5–12% on top of K64 if the larger
scratch footprint does not remove a scheduling wave.

### WL825. Direct-register MMA for Q4 narrow strips

Unrolling the short copies and issuing zero-fill loads
helped masked tiles on SM120 (the unmodified 5090 pilot
had stayed near parity). Swizzling did not transfer to
SM89. The two-group K128 producer lost 5–10%, and a
seven- or eight-strip projection can still lose against
wider token siblings. Restrict the direct-register
experiment to at most four 32-token tiles. Each packed
row can then be read across token tiles no more often
than the four warps in a CTA. Preserve K64 copies and
the existing FP32 scale and BF16 rounding atom. Compare
all 16 unsliced schedules over every routed width,
including incomplete rows, both long-K text projections
and the 1152-wide vision calls. Predict 1.10–1.25× over
the matched fastest alternative, with the original
regression and byte gates. Measure a cycling-weight
holdout before adopting.

### WL844. Limit Q4 register strips by complete rows and grid coverage

The transfer screen exposed two limitations. With only 16
live rows in the last CTA the 64-row path trailed the T80
sibling at 68–80 tokens on a 4060 Ti. Also, a grid with
too few blocks to give most SMs a second CTA after doubling
the row tile barely improved throughput and lost 10% cycling
weights at 192 CTAs on 128 SMs. Require full 64-row tiles
and enough work for a second block on a majority of SMs.
Retain existing schedules otherwise. Confirm the whole
width range again including the unchanged controls, with
no board names or model dimensions in the predicate.
Forecast 1.15–1.25× over the best matched alternative.
Same original byte and transfer gates.

### WL845. Keep Q4 register strips out of two-strip calls

The 4060 Ti passed every warm width with a worst matched
ratio of 0.993×. However N6144 K5120 T49 and T64 cycling
100 MiB of codes reproduced 0.876× and 0.856× over two
screening rounds. Leave all two-strip calls on the original
schedule across devices, including devices that benefited
warm. Keep three- and four-strip calls with the complete-row
and grid guards. Use all prior measurements for the unchanged
three- and four-strip kernels and rerun production dispatch
and graph checks. Do not count discarded observations as
unchanged controls.

**WL845 result.** Land the register decode only for full
64-row, unpadded-K, native BF16 calls through the current
R32 T32 K128 entry. Apply both strip-count and grid limits.
This preserves the existing ordered BF16 weight rounding
and FP32 accumulation. The fallback handles N4304, the
two-strip text route, the seven- and eight-strip calls,
smaller grids and all other schedule entries.

Two Graph ABBA runs on 3090, 4060 Ti, 4070 Ti,
4070 Ti Super, 4090, 5070 Ti and 5090. Each leg uses the
median of ten warm event samples. Form ratios of paired-leg
means and geometric means over runs and cells. All 16
unsliced schedules compared on every changed width,
including both T112 and T120 layouts. Full byte and 16-byte
guard checks. Kernel timings only. The reported WL844
runs cover the retained paths. After removing two-strip
calls we reran production conformance separately.

- N3456 K1152 T100–128 by four and N5120 K6144 T65–96.
  Across 240 changed cases, 1.569× vs registered (min
  1.430×) and 1.254× vs fastest matched (min 0.993×,
  226/240 at least 1.05×). Comparing absolute times
  across separate pair runs instead of matched ratios
  gave 1.257× with one 0.977× minimum on the 4060 Ti at
  T104 (its matched ratio was 1.001×).
- Cycling 100 MiB of codes gave 1.451× vs registered
  on 30 cases (min 1.072×). The 124 unchanged warm
  checks gave 1.001×. All 5090 controls retained the
  original path. These figures exclude all two-strip
  calls, including previously unchanged ones.
- On a 4070 Ti, N5120 K6144 T80 dropped from 178.47
  to 106.58 µs. A separate Nsight Compute sample showed
  55.83→35.62M instructions and 22.60→31.71% active
  warps despite shared-load bank conflicts rising from
  2,229 to 1.47M. Compiled shared storage fell from
  29,184 to 12,800 bytes. No shared BF16 weight tile
  remained in the generated code.
- SM89 Q4 Linear tests passed with graph checks. Reduced
  K1024 memcheck, racecheck and synccheck passed on
  complete and masked columns.

### M. MMQ column widths per arch and format (#619 step 13, DECISIONS 74)
- Regime: MMQ on short prompts. Ada and Turing are done (#597, #717). Q2_K and the IQ formats still
  keep the fewest tiles.
- Prototype: the forced-J grid on the 4090 and 2080 Ti.
- Decision: open. These are data rows.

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

### CW12. Copy short paged BF16 prefixes with adjacent 16-byte transactions

Each lane used two 16-byte copies spaced by half the lane stride. One contiguous transfer per
lane halves the sectors per warp instruction and doubles the available blocks. Keep the original
route beyond 128 slots across requests, the existing short ring envelope. Widths 64 and 128 each
keep a whole number of warps per token.

Expect 0.60–0.93 times the old duration within the short envelope. Frozen 2026-12-27. Require
exact bytes, independent operator checks, at least 1.05× geometric mean throughput in the target
regime on two architectures and no repeatable loss over 2% on changed paths.

Eight KV heads. Single-request widths 1, 3, 7, 32, 64, 127, 128, 129, 256, 512, 1024 and 2048.
Four-request widths 3, 17, 32, 33, 128 and 513. The envelope counts all requests.

Synthetic CUDA graph ABBA on nine devices, two sweeps with different seeds, page offsets and
reverse suite order. Each arm uses the median of seven replays after warmup. A replay has 32
launches through T128 and eight above it. Speedup is (A1+A2)/(B1+B2) for the isolated kernel.
All output planes, untouched slots and scale bytes matched the original implementation. The
combined KV changes passed the operation oracle on all nine cards.

Against be4cf0f8b on the changed path, 324 of 360 comparisons reached 1.05×. The geometric mean
was 1.257× and the minimum 0.997×. No active case lost over 2% on both sweeps. On 288 controls
the geometric mean was 1.001× with a minimum of 0.879×. 2 control cases were below 0.98× in both
sweeps. The first sweep pair used different output addresses for the arms. A follow-up using the
same timed output addresses on both arms after a disjoint byte check gave 1.260× geometrically
across 360 active comparisons, minimum 1.001×. In 0 cases both follow-ups were below 0.98×. A
follow-up using the same timed output addresses on both arms after a disjoint byte check gave
1.000× geometrically across 288 control comparisons, minimum 0.962×. In 0 cases both follow-ups
were below 0.98×.

The unrestricted eight-value version lost 4.6% and 2.7% at D128 T2048 on the 2080 Ti. The
alternative of interleaving two half-head copies also lost time on long calls. Both unrestricted
variants are removed. Check 63, 64 and 65 tokens at batch two against the host copy and
conversion oracle.

Times are geometric means across the affected sizes and both runs per GPU. Ratios use unrounded
times. No model-level timing is inferred.

| GPU | Path | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---|---:|---:|---:|---:|---:|
| Quadro GV100 | paged D128 | 2.897 | 2.227 | 1.301× | 1.087× | 20/20 |
| Quadro GV100 | paged D64 | 2.767 | 2.161 | 1.280× | 1.066× | 20/20 |
| RTX 2080 Ti | paged D128 | 2.531 | 1.926 | 1.314× | 1.073× | 20/20 |
| RTX 2080 Ti | paged D64 | 2.435 | 1.865 | 1.306× | 1.037× | 18/20 |
| RTX 3090 | paged D128 | 2.200 | 1.739 | 1.265× | 1.058× | 20/20 |
| RTX 3090 | paged D64 | 2.117 | 1.694 | 1.249× | 1.021× | 17/20 |
| RTX 4060 Ti | paged D128 | 1.747 | 1.395 | 1.252× | 1.051× | 20/20 |
| RTX 4060 Ti | paged D64 | 1.588 | 1.307 | 1.215× | 1.026× | 18/20 |
| RTX 4070 Ti | paged D128 | 1.732 | 1.363 | 1.271× | 1.027× | 18/20 |
| RTX 4070 Ti | paged D64 | 1.605 | 1.310 | 1.225× | 1.025× | 16/20 |
| RTX 4070 Ti SUPER | paged D128 | 1.759 | 1.406 | 1.251× | 1.029× | 18/20 |
| RTX 4070 Ti SUPER | paged D64 | 1.653 | 1.355 | 1.220× | 1.015× | 18/20 |
| RTX 4090 | paged D128 | 1.837 | 1.494 | 1.230× | 1.042× | 18/20 |
| RTX 4090 | paged D64 | 1.775 | 1.459 | 1.216× | 1.024× | 16/20 |
| RTX 5070 Ti | paged D128 | 1.760 | 1.381 | 1.275× | 1.000× | 18/20 |
| RTX 5070 Ti | paged D64 | 1.684 | 1.344 | 1.253× | 1.006× | 16/20 |
| RTX 5090 | paged D128 | 1.808 | 1.403 | 1.288× | 1.029× | 18/20 |
| RTX 5090 | paged D64 | 1.690 | 1.377 | 1.227× | 0.997× | 15/20 |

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

### WL307. Folded Q4 gate/up tiles with adjacent token consumers

**Gap and forecast.** One fused N17408 K5120 Q4 LinearSwiGLU output
requires both halves of a 90.3125 MiB matrix. The existing BM64×BN128
grid walks all 544 row blocks before touching a second token tile. The
80 K stages perform 240 CTA barriers and convert each scale 32 times.
WL260–267 explored fixed extents, unrolling, wider warp tiles and
vector decoding. WL285–293 put each warp's B fragments into registers
before the dequantization barrier so Cr, Sr and B can all be reused
after that barrier. Four code bytes per lane cut scale conversions
to eight per group. With only 160 barriers, the gain at partial widths
still varied across builds. WL295–306 tested zero-fill, clamping,
pipeline unrolling and tile order. The token-first pilot lost about 2%
on the 4090 at a single tile.

WL307 applies only to multi-tile calls. Pair two token tiles before
advancing the row block. This caps activation reuse distance at two
tiles even on long prompts and halves the number of row traversals.
Keep the existing single-tile and narrow tails. Predict 1.05–1.2× on
tensor MMA, including Turing. Require exact output bytes and no
reproducible losses over 2%. Check actual dispatch intervals and a
longer holdout. This is one shared schedule.

**Result.** At be4cf0f8b the affected registered A16 calls are
T225–256, T385–512 and T≥641. The A8 prefill family can take a
different route. Neither A8 nor materialized gate/up calls are
part of the timing. The 25, 39, 40 and 128 column launches cover
the original narrow and single-tile controls.

Two CUDA Graph ABBA runs compared isolated kernels at T225, 240,
255, 256, 385, 447, 511, 512, 641, 767, 768, 769, 896, 1024, 1281
and 1536. Each leg took the median of ten warmed replays with two
calls using one weight or three cycling distinct addresses. Every
changed cell matched output bytes and guard and exceeded 1.05×.
The 256 paired speedups had GM 1.1131×, minimum 1.0670×, reused
1.1122×, cycling 1.1140×. Full tiles averaged 1.1376× and masked
tiles 1.0986×. The 32 T1281/1536 holdouts averaged 1.1135×. The
64 unmodified schedule controls averaged 1.0019×, minimum 0.9867×.

| GPU | GM | Minimum | Cycling T512 before → after, µs |
|---|---:|---:|---:|
| 2080 Ti | 1.0829 | 1.0727 | 16772.31 → 15584.95 |
| 3090 | 1.1122 | 1.0811 | 3323.48 → 2883.50 |
| 4060 Ti 16 GB | 1.1181 | 1.0789 | 5529.22 → 4728.96 |
| 4070 Ti | 1.1250 | 1.0918 | 3060.82 → 2619.78 |
| 4070 Ti Super | 1.1180 | 1.0677 | 2842.62 → 2418.43 |
| 4090 | 1.1240 | 1.0671 | 1522.65 → 1287.38 |
| 5070 Ti | 1.1213 | 1.1075 | 2411.11 → 2173.09 |
| 5090 | 1.1038 | 1.0670 | 1067.84 → 979.03 |

The RTX 4070 Ti also ran layer 0 gate and up from Qwen3.8 27B.
The original FP8 E4M3 blocks with BF16 scales were decoded in FP32
then quantized to Q4 G64 with the repository's grouped quantizer.
Activations were synthetic BF16. Across the same 16 widths with that
one weight, all outputs matched the baseline byte for byte. An
independent double-precision dot and SiLU check sampled 64 evenly
spaced rows at the first, middle and last token of each width after
BF16 weight rounding. Maximum relative L2 was 0.002195. Speedup GM
was 1.1198×, with 15/16 above 1.05×. At T767 the first two runs
gave 1.0322× combined. A reverse-order repeat at that width gave
1.0989×, with the ten neighboring checks spanning 1.0828× or more.
The original result remains in the aggregate.

The public Q4 LinearSwiGLU test passed the numerical oracle and
additional graph cases on 4070 Ti. Compute Sanitizer memcheck,
racecheck and synccheck passed on reduced complete and odd
multi-tile grids. Nsight Compute saw DRAM reads fall from 207 to
97 MB at T256 and 695 to 428 MB at T769, with warp instructions
down from 311 to 245 million and 1103 to 877 million. Barrier
stalls rose from 11.0% to 20.5% and 9.9% to 19.3%, respectively.
The smaller traffic and instruction counts outweighed the stalls.
### W3L001. Sparse MoE grouped down-projection reduction

Regime: MoE prefill, K512→2048 projection, Q4/Q5, Q4/Q6 and
Q8 experts. The gap map has no model for the dispatch or
gating mix, so no change to dispatch pricing is proposed.
The rank-order output reduction reads eight BF16 2048-vectors
and writes one FP32 vector per token. Eight scalar stores
per thread span eight 32-byte sectors per 8 threads, four
times the minimum sector requests. One CTA per token also
leaves SMs idle for short prefill slices. Try paired 128-bit
stores, splitting a token over adjacent CTAs, and loading
the rank metadata as uniform vectors without a shared barrier.
No workspace or graph changes. Predict 1.2–1.8× for 16–128
tokens, 1.05–1.25× above it until DRAM saturates, first
3090 and 5070 Ti, then all eligible boards. Require exact
output bytes and guards, ≥1.05× geometric mean against the
best shipped reduction with no repeated regression >2%.
Test adaptive skip and nonadaptive calls, cycling packed
indices and the maximum prefill slice before keeping it.

The first integrated run on 3090 and 5070 Ti at four
strips gained 1.21/1.41× on active cases. Inactive
adaptive launches outside the legal window paid for more
empty CTAs (at T128, 0.84× on 3090). The actual launcher
only selects adaptive T47–52. Keep its one-CTA grid and
test the store change alone there. Retest every legal
adaptive width including its skip, and add independent
awkward prefill widths on the other path. Predict at
least 1.05× on active calls and parity on skips.

The 4090 inactive T50 control shifted 0.864 to 0.896
µs in both runs. This is one timer-sized step. Resolve
skips independently with 256 graph nodes per replay,
all legal widths, changing nothing else. Require no
persistent regression above 2% when measured this way.

Final decision: retain four strips outside adaptive
launches and the store change on both. On 3090, 4060 Ti,
4070 Ti, 4070 Ti Super, 4090, 5070 Ti and 5090 this gave
1.390× geometric mean against stock, worst 0.992× over
392 active cases. ABBA, two runs, nine warmed CUDA graph
timings per leg. All 434 pairs matched every byte and
the guard. The independent 256-call check over 42 skips
gave 0.999×, worst 0.996×. The public sparse MoE
correctness test passed with the replacement object on
3090, including two new Q4/Q6 widths. These numbers
cover the reduction alone, with synthetic inputs.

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

### CW13. Split short INT8 prefix encoding into eight-lane groups

A lane used 16 contiguous BF16 values and serialized 16 encodes. Assign eight values per lane,
with one extra shuffle per G64 maximum. All lanes in a warp own the same prefix position so
invalid tokens can return together. Keep the original path beyond 128 slots across requests. The
storage layout, represented scales, window wrap and lane selectors are unchanged.

Expect 0.60–0.93 times the old duration within the short envelope. Frozen 2026-12-27. Require
exact bytes, independent operator checks, at least 1.05× geometric mean throughput in the target
regime on two architectures and no repeatable loss over 2% on changed paths.

Eight KV heads. Single-request widths 1, 3, 7, 32, 64, 127, 128, 129, 256, 512, 1024 and 2048.
Four-request widths 3, 17, 32, 33, 128 and 513. The envelope counts all requests.

Synthetic CUDA graph ABBA on nine devices, two sweeps with different seeds, page offsets and
reverse suite order. Each arm uses the median of seven replays after warmup. A replay has 32
launches through T128 and eight above it. Speedup is (A1+A2)/(B1+B2) for the isolated kernel.
All output planes, untouched slots and scale bytes matched the original implementation. The
combined KV changes passed the operation oracle on all nine cards.

Against be4cf0f8b on the changed path, 346 of 360 comparisons reached 1.05×. The geometric mean
was 1.171× and the minimum 1.026×. No active case lost over 2% on both sweeps. On 288 controls
the geometric mean was 0.999× with a minimum of 0.851×. 4 control cases were below 0.98× in both
sweeps. The first sweep pair used different output addresses for the arms. A follow-up using the
same timed output addresses on both arms after a disjoint byte check gave 1.171× geometrically
across 360 active comparisons, minimum 1.001×. In 0 cases both follow-ups were below 0.98×. A
follow-up using the same timed output addresses on both arms after a disjoint byte check gave
1.001× geometrically across 288 control comparisons, minimum 0.967×. In 0 cases both follow-ups
were below 0.98×.

The unrestricted eight-value version lost time on long prefixes. Reordering two loads within a
group did not fix that. Check the original and new paths around 128 slots with 31, 32 and 33
tokens at batch four in both ring capacities. The short and wide forms add template instances.

Times are geometric means across the affected sizes and both runs per GPU. Ratios use unrounded
times. No model-level timing is inferred.

| GPU | Path | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---|---:|---:|---:|---:|---:|
| Quadro GV100 | paged INT8 | 3.563 | 2.985 | 1.194× | 1.138× | 20/20 |
| Quadro GV100 | cyclic INT8 | 3.245 | 2.580 | 1.258× | 1.181× | 20/20 |
| RTX 2080 Ti | paged INT8 | 3.148 | 2.600 | 1.211× | 1.115× | 20/20 |
| RTX 2080 Ti | cyclic INT8 | 2.763 | 2.235 | 1.236× | 1.158× | 20/20 |
| RTX 3090 | paged INT8 | 2.724 | 2.302 | 1.183× | 1.113× | 20/20 |
| RTX 3090 | cyclic INT8 | 2.420 | 2.015 | 1.201× | 1.150× | 20/20 |
| RTX 4060 Ti | paged INT8 | 1.991 | 1.765 | 1.128× | 1.068× | 20/20 |
| RTX 4060 Ti | cyclic INT8 | 1.769 | 1.540 | 1.149× | 1.105× | 20/20 |
| RTX 4070 Ti | paged INT8 | 2.057 | 1.769 | 1.163× | 1.113× | 20/20 |
| RTX 4070 Ti | cyclic INT8 | 1.816 | 1.538 | 1.181× | 1.130× | 20/20 |
| RTX 4070 Ti SUPER | paged INT8 | 2.129 | 1.842 | 1.155× | 1.116× | 20/20 |
| RTX 4070 Ti SUPER | cyclic INT8 | 1.896 | 1.614 | 1.174× | 1.121× | 20/20 |
| RTX 4090 | paged INT8 | 2.247 | 1.935 | 1.161× | 1.091× | 20/20 |
| RTX 4090 | cyclic INT8 | 1.988 | 1.688 | 1.178× | 1.141× | 20/20 |
| RTX 5070 Ti | paged INT8 | 1.861 | 1.761 | 1.057× | 1.026× | 14/20 |
| RTX 5070 Ti | cyclic INT8 | 1.838 | 1.524 | 1.206× | 1.135× | 20/20 |
| RTX 5090 | paged INT8 | 1.906 | 1.807 | 1.055× | 1.028× | 12/20 |
| RTX 5090 | cyclic INT8 | 1.865 | 1.546 | 1.206× | 1.138× | 20/20 |
### W3L003. Packed E2M1 weight expansion in Gemma grouped A16

For the Gemma 4 exact-activation prefill projection, each
128×64 tile expands 8192 weights with four nibble-pair
conversions per lane load followed by eight scalar
multiplies and four BF16 pair packs. The gap map has no
per-gate MoE law. Here the measured unit is the existing
grouped projection itself, including inactive jobs.
Try four-way byte permutations over the two magnitude-byte
tables, merging the signs separately and multiplying four
BF16 pairs by one exact scale. Compare the existing native
pair codec on supporting devices and an interleaved-nibble
FP16 path. Gate and down are one mechanism. Forecast
1.15–1.40× where instruction count dominates (Ampere / Ada),
1.02–1.15× with native widening. Require all output bytes,
≥1.05× geometric mean against the fastest equivalent and
no repeatable loss over 2%. Check finite scale bytes, signed
zero, token tails, skewed jobs and full tiles on both sides.

### W3L004. Gemma A16 live-column compression

The W3L003 register lookup alone reached 4–5% on the
3090 and parity on the 5070 Ti, below acceptance. The
grouped projection always builds 64 columns, including
one- and two-column gate jobs. For T≤32 each expert can
receive at most T assignments because selection emits
distinct experts per token. Packing the tile to 32 live
columns halves activation storage and MMA count. To cover
T≤16 try an eight-warp layout with one 16×16 accumulator
per warp, reducing scratch from 42 to 29 KiB per CTA.
Try a generic multiple-strip loop over each job too.
Predict 1.15–1.40× on the sparse window, with much less
gain on broad jobs. Keep only regimes with 1.05× against
the best same-order comparator, no repeated loss >2%,
byte identity on partial and full rows, and no new jobs.

The 32-column launch gained 1.15–1.62× on both projections
at short widths. A wider call still has many narrow jobs,
especially at 512 tokens or fewer (mean at most 32 columns
per expert across 128). Test complementary 16/64, 32/64
and 16/32/64 grids over the same read-only jobs, each
CTA exiting unless its job fits its exclusive band.
Compare the entire launch sequence, including empty
blocks, with the original 64-column grid, and test
clustered and uniform assignments separately. Expect
1.10–1.45× on balanced sparse calls. Reject a broad
second launch if its overhead is visible on packed jobs.

A second grid did not transfer to clustered jobs on
the 5070 Ti (0.91× at T128 down). Keep a single launch
per projection. Use the smallest of 16/32/64 that can
hold every distinct token of a job. Keep the 64-column
grid above 32 tokens, even if some jobs are narrow.
Retest every small width, cluster and scatter IDs, and
measure unchanged controls. Predict 1.15–1.6× geometric
mean for the two projections together.

On Ada the 16-column gate projection lost as much as 10%
with spread tokens. The down projection retained its full
gain. A 16-column producer only needs 128 activation
copies, leaving half of the 256 threads idle for the
copy, while 32 columns require exactly one per thread.
Try that minimum for gate/up with K2816, retaining the
16-column case for the K704 down projection. Make the
bounds check compile away when all threads copy to keep
the full-column control stable. Same acceptance gates.

Final decision: retain live-column compression at the
single-launch bounds above. For both projections on
3090, 4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti
and 5090, all 616 active board/layout/width pairs and
70 stock-width controls matched every output byte and
the guard. Two paired ABBA runs of nine warmed graph
event samples per leg gave 1.481× geometric mean against
the shipped 64-column kernel, worst 0.986×. Board means
were 1.362–1.724×. Controls averaged 1.000×. Timing
covers deterministic finite operands, T1–32 random
distinct experts plus six clustered and spread widths.
The A16 public graph/oracle test passed on 5070 Ti with
the replacement object. These are isolated projection
measurements. Gains depend on use of the A16 route.

Public reachability correction: only the two SM120a
builds in this fleet admit the native Gemma4 expert
banks. The other timings above are isolated portability
checks. The public wrapper rejects non-native builds
before dispatch. On 5070 Ti and 5090 the same runs give
1.518× geometric mean over 176 active pairs, minimum
1.013×. The 20 stock-width controls averaged 1.001×.
T1–16 exercises A16 through the invariant route (1.691×).
At T17–32 the A16Only profile also reaches this kernel
(1.363×). A4 and SIMT calls see no speedup.
### WL27 through WL30. Live Q6 tiles for vocabulary and vision projections

- **Regime.** Registered Q6 G64 FP16 with BF16 activations. One warp
  per row, eight rows per CTA, exactly one full tile of 4, 5 or 6
  tokens. Each lane consumes one 32-bit low word and one 16-bit
  high word per 256 K, plus a scale shared with seven other lanes.
  Neither plane changes ownership. Keep the existing Q6 decode,
  eight FMAs in order and the original warp sum. Load both planes
  directly and unroll the phase loop twice. This removes two
  warp barriers per stage and 12,800 B of staging per CTA.
- **Discovery, frozen 27 Dec 2026.** WL27 estimated 0.74–0.99 of
  vocabulary time, 0.65–0.95 of small projection time. On RTX
  4070 Ti the first two tokens at N248320 K5120 were already near
  DRAM throughput, 1.001× and 1.003×. WL28 and WL29 (high bits
  spread with a byte permute, then deeper unrolling) predicted
  incremental ratios of 0.90–1.00 and 0.95–1.02. No reliable
  further win. Drop both variants, W2 and partial tiles.
- **WL30, frozen before fresh confirmation.** For a full tile
  and K divisible by 256, expect 0.60–0.90 of time on cache-sized
  matrices and 0.82–1.00 on vocabulary matrices. Require 1.05×
  aggregate speedup, no repeatable regression over 2% on a changed
  registered call and exact bytes with an intact output guard.
  The six columns below cover every changed call. N1152 K1536
  T4 repeats weights or cycles across at least 128 MiB of codes.
  For N262144 one matrix already exceeds cache by a wide margin.
- **Result.** Across nine devices and two fresh runs, **1.3746×**
  over 54 cases, 1.4986× on the vision matrix and 1.3165× on the
  vocabulary matrices. Minimum 1.0224×. At K5376 T5 on RTX 3090,
  4346.11 to 2152.34 us. On RTX 5090, 1064.63 to 986.07 us.
  Measurements use isolated CUDA graph ABBA against `be4cf0f8b`,
  ten samples per arm with an untimed replay before each. Divide
  the two baseline medians' mean by the candidate medians' mean.
  Aggregate ratios geometrically. All bytes and guards matched.

| GPU | Vision | Cycling | K2816 T4 | K5376 T4 | K5376 T5 | K5376 T6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GV100 | 1.221× | 1.304× | 1.328× | 1.429× | 1.497× | 1.703× |
| RTX 2080 Ti | 1.402× | 1.464× | 1.584× | 2.257× | 2.580× | 1.253× |
| RTX 3090 | 1.743× | 1.777× | 1.679× | 1.934× | 2.019× | 1.558× |
| RTX 4060 Ti | 1.561× | 1.611× | 1.064× | 1.113× | 1.294× | 1.195× |
| RTX 4070 Ti | 1.653× | 1.664× | 1.086× | 1.022× | 1.177× | 1.065× |
| RTX 4070 Ti SUPER | 1.707× | 1.697× | 1.323× | 1.360× | 1.459× | 1.182× |
| RTX 4090 | 1.722× | 1.795× | 1.120× | 1.027× | 1.224× | 1.115× |
| RTX 5070 Ti | 1.286× | 1.329× | 1.172× | 1.159× | 1.142× | 1.157× |
| RTX 5090 | 1.149× | 1.181× | 1.133× | 1.156× | 1.080× | 1.109× |

- **Why the gains vary.** Nsight Compute on RTX 4070 Ti measured
  1,688,832 to 1,139,328 executed warp instructions on the vision
  matrix. At K5376 T5 the instruction count fell from 1.299 to
  0.940 billion while DRAM throughput rose from 70.2% to 94.0%
  of peak. Register use grew from 44 to 53 per thread. The T4
  DRAM throughput was already 82.6% and reached 95.6%. These
  counters describe separate profiled launches. The much larger
  wins on RTX 2080 Ti and RTX 3090 exceed the forecast. Their
  limiting counters remain unverified.
- **Limits.** Ninety synthetic cases with padding gave 1.4205×.
  On RTX 5090 the unregistered N1536 K2048 T6 padded to K2176
  lost in both runs, 0.952× repeated and 0.957× cycling. Do not
  infer general performance on future shapes. The 36 unmodified
  controls gave 0.9998×. The RTX 3090 T3 control had 0.947×
  despite identical code. A1 took 1109 us and A2 1263 us in one
  run. Keep that timing drift in mind for small differences.
- **Decision.** Keep WL30 inside the registered W1 launchers.
  The code never chooses a device or changes a shape route.
  The existing Q6 A16 and Gemma 4 Q6 suites now replay the changed
  widths under CUDA graphs. Both passed on RTX 4070 Ti, using full
  comparisons for vision and sampled CPU references for vocabulary.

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

### CW150. Overlap Gated DeltaNet packet writes with the triangular solve

Pack consecutive BF16 pairs into one aligned Q and K store per thread for the two matrix
products. After the products, assign the first warp to the solve, the other seven to publishing
the represented Q/K, and write the independent control fields without waiting for the solve.
Each lane publishes its own solved column directly. This removes the last block barrier. Use a
five-block register budget for native BF16 MMA and four for the larger conversion or FMA
fallback.

Before timing compare every byte of both output workspaces in separate buffers, including
padding. Add an operator test with four value heads per query and raw Q/K. Extra untimed probes
use three query heads and nine value heads at T=1,15,33,65, zero Q/K and extreme negative decay
with both normalization modes. The unbounded direct-store prototype lost up to a quarter of
throughput at some grid sizes. Retest the final launch bounds with new seeds and transfer cases.
Some individual long calls remain near parity.

Time only prepare_kernel against the register solve from #1940 on generated BF16 data at Qwen
35B-A3B and 27B head counts plus two transfer geometries. Use two sweeps with different seeds,
raw and normalized Q/K respectively, and reverse the main length order on sweep two. Each
A/B/B/A leg uses a warmed CUDA graph, median of seven, 24 calls through T128, eight through
T1024, three beyond. Report geometric means of paired ratios and individual minima. This
measures neither recurrence nor generation. Invariant routes bypass this kernel.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 29.117 | 25.450 | 1.144× | 1.019× | 72/100 |
| RTX 2080 Ti | 18.595 | 14.136 | 1.315× | 1.059× | 100/100 |
| RTX 3090 | 8.859 | 7.594 | 1.167× | 1.021× | 94/100 |
| RTX 4060 Ti | 9.039 | 7.392 | 1.223× | 0.989× | 92/100 |
| RTX 4070 Ti | 6.996 | 5.775 | 1.211× | 0.988× | 96/100 |
| RTX 4070 Ti SUPER | 6.703 | 5.592 | 1.199× | 0.999× | 96/100 |
| RTX 4090 | 5.528 | 4.703 | 1.175× | 0.978× | 96/100 |
| RTX 5070 Ti | 5.965 | 5.237 | 1.139× | 0.985× | 95/100 |
| RTX 5090 | 4.537 | 3.958 | 1.146× | 0.996× | 95/100 |
| All targets | 8.761 | 7.363 | 1.190× | 0.978× | 836/900 |
| 16 QK / 32 V | 8.862 | 7.496 | 1.182× | 0.978× | 267/288 |
| 16 QK / 48 V | 10.611 | 8.807 | 1.205× | 0.986× | 272/288 |
| Transfer, 8 QK / 8, 24 or 32 V | 7.315 | 6.180 | 1.184× | 0.996× | 297/324 |
### W3L005. Sparse MoE Q8 contiguous scale-group decode

MoE prefill, Q8 shared experts on every non-NVFP4 route,
plus Q8 MTP experts. Each 64×64 weight stage assigns
half-warps to two short columns of each scale group.
One thread broadcasts two scales through a shuffle.
Four such row visits issue eight 32-bit shared weight
stores per lane for sixteen outputs. Read eight contiguous
codes per lane instead. One warp then visits four rows
and writes one 128-bit vector per visit. Broadcast the
scale through shared memory. Compare scalar conversion
with offset-half pairs, including negative values. Try
four- and sixteen-code variants. Predict 1.10–1.30×
when the shared path is underfilled and less for streaming
routed weights. Compare both projections and all current
alternatives, including adaptive skips. Require byte
equality, 1.05× geometric mean against shipped and no
repeated losses beyond 2%. Check occupancy and register
growth before adopting.

The first integrated Q8 version improved shared paths
by 17–22% on the six post-Ampere pilots. Routed down
improved too, but routed gate/up lost 8% when streaming
many experts on the largest Ada board. Test the packed
half conversion or a smaller per-lane unit there before
keeping this regime. Measure CTA occupancy, registers,
and local stack against stock. If none transfers, leave
routed gate/up alone on all devices. Same gates.

All six conversion and vector-size alternatives lost
on the same streaming routed gate/up cases, at two CTAs
per SM. For example, on 4090 the eight-code scalar path
uses 104 registers versus 103, with no stack or occupancy
change. Leave this specific projection on its original
schedule everywhere. Apply the new unpack to both shared
projections and routed down. Remeasure the routed gate/up
control alongside the three new paths.

With routed gate/up restored, the 392 active SM86+
pilot cases gained 1.168×, worst 1.005×. Inactive
adaptive launches still fluctuate by up to 10% under
short timing, so repeat all skips at 256 nodes per
replay, as in the separate down-reduction experiment.
Keep the same 2% gate on resolved skip timings.

Final decision: retain shared gate/up and shared and
routed down. The production version over seven SM86+
GPUs (3090 through 5090, including four Ada boards)
gave 1.168× geometric mean against stock, worst 1.005×
over 392 active cases and two paired ABBA runs of nine
warmed CUDA graph samples per leg. All 602 active and
control pairs matched the stock bytes and guard.
Controls averaged 0.997×. Three routed gate/up checks
on 3090 and one on 4070 Ti Super repeated a slowdown
above 2% despite matching all 2968 SASS instructions
on both cards. Their worst ratio was 0.939×. Resolved
timings of 84 inactive cases averaged 1.003×, minimum
0.997×. The sparse MoE public oracle passed on 3090
with the replacement object, including Q8 widths
63, 65 and 257. These are isolated projection timings.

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

### CW121. Keep Gated DeltaNet forward substitution in lane registers

Give each of sixteen lanes one independent column of the inverse. Keep the unscaled entries in
registers, preserving the original row order and each FP32 fmaf. Scale only the value published
to shared memory. This removes sixteen warp barriers and the block-wide scaling pass. The final
block barrier still protects the cooperative write.

Compare both complete workspace tensors byte for byte before timing, including inactive rows and
padding, with independent buffers. Extra untimed probes use three query heads and nine value
heads at T=1,15,33,65, zero Q/K and extreme negative decay with both normalization modes. Add an
end-to-end operator check with nearly collinear inputs and a partial final chunk. A
column-update variant was slower and discarded.

Time only prepare_kernel against master be4cf0f8b on generated BF16 data at Qwen 35B-A3B and 27B
head counts plus two transfer geometries. Use two sweeps with different seeds, raw and
normalized Q/K respectively, and reverse the main length order on sweep two. Each A/B/B/A leg
uses a warmed CUDA graph, median of seven, 24 calls through T128, eight through T1024, three
beyond. Report geometric means of paired ratios and individual minima. This measures neither
recurrence nor generation. Invariant routes bypass this kernel.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 30.668 | 25.161 | 1.219× | 1.025× | 52/68 |
| RTX 2080 Ti | 17.565 | 15.893 | 1.105× | 0.975× | 67/68 |
| RTX 3090 | 8.487 | 7.719 | 1.099× | 1.061× | 68/68 |
| RTX 4060 Ti | 8.917 | 8.099 | 1.101× | 0.997× | 64/68 |
| RTX 4070 Ti | 6.582 | 5.981 | 1.101× | 1.063× | 68/68 |
| RTX 4070 Ti SUPER | 6.371 | 5.778 | 1.103× | 1.057× | 68/68 |
| RTX 4090 | 5.306 | 4.838 | 1.097× | 1.034× | 67/68 |
| RTX 5070 Ti | 5.650 | 5.165 | 1.094× | 1.064× | 68/68 |
| RTX 5090 | 4.443 | 4.061 | 1.094× | 1.006× | 66/68 |
| All targets | 8.484 | 7.630 | 1.112× | 0.975× | 588/612 |
| 16 QK / 32 V | 8.035 | 7.260 | 1.107× | 0.975× | 241/252 |
| 16 QK / 48 V | 9.534 | 8.529 | 1.118× | 0.997× | 245/252 |
| Transfer, 8 QK / 8 or 24 V | 7.334 | 6.609 | 1.110× | 1.006× | 102/108 |
### W3L006. Sparse D4 high-plane expansion and dot launch

The Q5/Q6 sparse small-T down projection has nine warps
per block. Eight routed warps extract high bits in two
separate shifts for each half of a pair. Try one packed
alignment of the high plane before the unrolled pair
loop, followed by paired masks. Also try overlapping
the residual and rank loads with the two K512 passes.
Check the latter separately so a neutral unpack change
does not survive. Predict 1.05–1.15× with repeated
experts and less with streaming weights. Retain the
order of all FP32 products, reductions and rank adds.
Measure against shipped Rows4 and Rows1/2 challengers,
with exact bytes and guards, ≥1.05× geometric mean
and no repeated loss over 2%.

The first five-board pilot gained 5–14% with both
preloads and high alignment on Q5 except 5090 (1%).
Q6 reached 2–7%. Eight-row blocks on Q6 gained more
on concentrated jobs but lost over 2% on 3090 with
dispersed routes. Keep Rows4. Test merging the final
four row reductions across lanes. The first butterfly
moves opposite row pairs to each half warp. The second
moves odd rows to the odd octets. Three 8-lane steps
complete the same reduction tree using six shuffles
rather than twenty. Compare independently and combined
with aligned highs and preloads. Same gates.

Aligning the high plane and reducing by octets without
the speculative loads improved both Q5 and Q6 on all
five pilot GPUs (1.052–1.157× by board and format).
The same reduction alone lost on Q8. Apply this only to
nonadaptive Q5/Q6 Rows4, leaving adaptive, Q8, NVFP4,
other row widths and single-token PDL untouched. Retest
all small-T widths, clustered and spread probes, and
the legal Rows1/Rows2 comparators at edge widths.

Transfer found a Volta loss (0.887×) and parity on
Turing (1.008×), so keep the previous implementation
on the pre-Ampere builds. Recheck both control builds
and the native-BF16 builds with the exact guard. The
boundary is empirical, not a claim that the butterfly
needs a new instruction or an individual GPU ID.

Final decision: retain aligned high pairs and the
octet reduction together. Over all T2–46 and clustered
and spread probes the seven SM86+ boards gave 1.077×
geometric mean against shipped Rows4 (826 pairs, worst
0.990×), with two paired ABBA runs of nine warmed graph
event samples per leg. Pre-Ampere controls averaged
1.000× across 236 pairs. At six widths the 504 active
comparisons to Rows1 and Rows2 gave 1.309×, worst
1.018×. All 1710 active and control pairs matched
every output byte and end guard. The public oracle
including both T17 graph checks passed on 3090.
These numbers cover D4 alone with synthetic inputs.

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

### CW109. Overlap the GDN gate epilogue with normalized output writes

The registered BF16 control projection has at most fourteen eight-element vectors of normalized
output per head. Warp zero finishes the norm and broadcasts it to the writers. Warp one emits
the controls concurrently, using the same ordered sums of per-warp dot products. The run-time
geometry and Q8 forms keep the original two barriers.

Compare every BF16 normalized activation and both FP32 control arrays by bytes. Cover every
registered width and odd final tiles. Extend the public FP64 checks around all thread and tile
boundaries. An earlier preload of normalization vectors lost up to 14% on long calls. It is not
included.

Qwen 27B control shape, D=5120 and 48 heads, widths 1 to 42 on nine GPUs. Each leg is the median
of seven CUDA Graph replays after warmup. Two paired ABBA sweeps with different seeds and
reverse width order. Use 32 calls per graph through 16 columns and eight above. A/B is
(A1+A2)/(B1+B2) for the isolated kernel, excluding downstream overlap, with reused buffers.
Generated inputs. Reference be4cf0f8b.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 14.334 | 13.709 | 1.046× | 1.003× | 40/84 |
| RTX 2080 Ti | 13.465 | 12.779 | 1.054× | 1.023× | 48/84 |
| RTX 3090 | 9.920 | 9.375 | 1.058× | 1.021× | 50/84 |
| RTX 4060 Ti | 12.149 | 11.550 | 1.052× | 1.017× | 43/84 |
| RTX 4070 Ti | 8.204 | 7.749 | 1.059× | 1.010× | 50/84 |
| RTX 4070 Ti SUPER | 7.991 | 7.539 | 1.060× | 1.023× | 53/84 |
| RTX 4090 | 6.507 | 6.111 | 1.065× | 1.023× | 64/84 |
| RTX 5070 Ti | 8.049 | 7.520 | 1.070× | 1.035× | 75/84 |
| RTX 5090 | 5.328 | 5.090 | 1.047× | 1.003× | 26/84 |
| All targets | 9.094 | 8.607 | 1.057× | 1.003× | 449/756 |
| T = 1 to 2 | 3.154 | 2.905 | 1.086× | 1.014× | 34/36 |
| T = 3 to 14 | 6.477 | 6.059 | 1.069× | 1.007× | 189/216 |
| T = 15 to 28 | 9.992 | 9.498 | 1.052× | 1.003× | 128/252 |
| T = 29 to 42 | 12.881 | 12.306 | 1.047× | 1.003× | 98/252 |
### CW01. Use exact midpoint regions in the software E2M1 encoder

The software path used by NVFP4 and K8V4 append compares a candidate with seven code magnitudes
per value. Use the exact midpoint regions for the first six comparisons. Keep the final FP32
distance check to preserve ties for huge values and infinities, and the original sign test for
negative zero. Native FP4 packing is unchanged.

Expect 0.60–0.90 times the old duration on pre-Blackwell software targets. Frozen 2026-12-27.
Require exact bytes, independent operator checks, at least 1.05× geometric mean throughput in
the target regime on two architectures and no repeatable loss over 2% on changed paths.

D=256, two or four KV heads. Direct widths 1, 4, 8, 32, 127, 128, 129, 512 and 2048.
Four-request masked widths 1, 3, 64 and 129.

Synthetic CUDA graph ABBA on nine devices, two sweeps with different seeds, page offsets and
reverse suite order. Each arm uses the median of seven replays after warmup. A replay has 32
launches through T128 and eight above it. Speedup is (A1+A2)/(B1+B2) for the isolated kernel.
All output planes, untouched slots and scale bytes matched the original implementation. The
combined KV changes passed the operation oracle on all nine cards.

Against be4cf0f8b on the changed path, 691 of 728 comparisons reached 1.05×. The geometric mean
was 1.106× and the minimum 1.031×. No active case lost over 2% on both sweeps. On 208 controls
the geometric mean was 1.000× with a minimum of 0.971×. 0 control cases were below 0.98× in both
sweeps.

A separate exhaustive GPU comparison of the two software functions covered all 4,294,967,296
FP32 bit patterns on every board with zero differences. The measured timings cover only append.
The software helper is shared with other encoders and no gain is claimed for them.

Times are geometric means across the affected sizes and both runs per GPU. Ratios use unrounded
times. No model-level timing is inferred.

| GPU | Path | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---|---:|---:|---:|---:|---:|
| Quadro GV100 | NVFP4 | 9.303 | 7.963 | 1.168× | 1.150× | 52/52 |
| Quadro GV100 | K8V4 | 7.795 | 7.168 | 1.087× | 1.065× | 52/52 |
| RTX 2080 Ti | NVFP4 | 7.429 | 6.595 | 1.126× | 1.094× | 52/52 |
| RTX 2080 Ti | K8V4 | 6.503 | 6.115 | 1.063× | 1.031× | 43/52 |
| RTX 3090 | NVFP4 | 6.257 | 5.598 | 1.118× | 1.067× | 52/52 |
| RTX 3090 | K8V4 | 5.661 | 5.335 | 1.061× | 1.034× | 41/52 |
| RTX 4060 Ti | NVFP4 | 5.256 | 4.597 | 1.143× | 1.077× | 52/52 |
| RTX 4060 Ti | K8V4 | 4.004 | 3.673 | 1.090× | 1.042× | 49/52 |
| RTX 4070 Ti | NVFP4 | 4.816 | 4.217 | 1.142× | 1.078× | 52/52 |
| RTX 4070 Ti | K8V4 | 3.759 | 3.462 | 1.086× | 1.043× | 48/52 |
| RTX 4070 Ti SUPER | NVFP4 | 4.553 | 4.037 | 1.128× | 1.078× | 52/52 |
| RTX 4070 Ti SUPER | K8V4 | 3.543 | 3.277 | 1.081× | 1.047× | 50/52 |
| RTX 4090 | NVFP4 | 4.420 | 3.937 | 1.123× | 1.077× | 52/52 |
| RTX 4090 | K8V4 | 3.444 | 3.213 | 1.072× | 1.038× | 44/52 |
### WL24 through WL26. Warp-local Q8 projections of several token tiles

- **Gap.** The registered R8T4 SIMT path, including Gemma 4 N2816 K2112.
  Each warp owns one row. Every lane alone consumes its eight codes.
  The original path stages them through shared memory in groups of
  1,024 K, committing copies and synchronizing the warp twice per
  stage. Read eight bytes into registers directly. Four adjacent
  lanes request the same G32 scale. Keep the eight products, K walk
  and warp sum in order. When T has a remainder, branch once per
  warp to a separately compiled last column count.
- **Discovery, frozen 27 Dec 2026.** WL24 predicted 0.60–0.90 of
  current time on all seven registered shapes and WL25 0.65–0.95
  for a compiled tail. The combined four-phase unroll gave 1.306×
  across nine boards. Rejected the unrestricted replacement. Eight
  repeatable losses above 2% were all in the first four columns.
  On RTX 5090 N1024 K2048 T4 it reached only 0.769×. A separate
  comparison with the single-tile GEMV also lost on some of these
  small calls.
- **WL26, frozen before two fresh runs.** Use the register loop
  only where a call occupies several four-column tiles, filling
  more of the device. R8T4 remains an eight-row CTA. Other
  schedules, partial rows and incomplete scale pairs keep their
  existing implementation. Predict 1.25–1.40×. Require byte
  equality, 1.05× aggregate and no repeatable loss over 2%.
- **Measured.** Every T reaching that regime in the five registered
  shapes, 61 calls on each of nine GPUs. Against `be4cf0f8b`,
  **1.3224×** on 549 repeated-matrix cases and **1.3140×** on
  549 cycling at least 128 MiB of codes. Minimum 0.9998×, maximum
  2.4111×. The 504 one-tile controls gave 1.0003×. For Gemma 4
  N2816 K2112 T8, rotating weights on RTX 3090 went from 25.57
  to 19.12 us and on RTX 5090 from 12.62 to 9.78 us.
- **Transfer limit.** The unseen shapes N4096 K5056, N2048 K2816
  and N6144 K1792 at eight widths gave 1.2688× over 432 cases.
  One missed the no-regression target twice. On RTX 4090, N4096
  K5056 T8 repeating the matrix took 25.38 to 26.88 us (0.944×).
  Cycling weights took 39.15 to 35.93 us. This experiment does
  not justify extending the launcher to arbitrary shapes. None
  of these three shapes currently uses the registered R8T4 path.
- **Protocol.** Isolated CUDA graph ABBA, same compiler per board,
  ten timed samples per arm after an untimed replay for each.
  Average the two medians for each implementation and take the
  geometric mean of paired speedups over runs and cases. Repeating
  a matrix does not imply L2 residency. All BF16 bytes and guards
  matched. `ninferno_linear_q8_multi_tile_test` checks the shipped
  regimes against a full FP64 oracle and replays all four kinds
  of final tile through a graph.

| GPU | Repeated | Rotating |
| --- | ---: | ---: |
| GV100 | 1.280× | 1.311× |
| RTX 2080 Ti | 1.370× | 1.390× |
| RTX 3090 | 1.412× | 1.463× |
| RTX 4060 Ti | 1.286× | 1.230× |
| RTX 4070 Ti | 1.299× | 1.246× |
| RTX 4070 Ti SUPER | 1.322× | 1.313× |
| RTX 4090 | 1.347× | 1.364× |
| RTX 5070 Ti | 1.312× | 1.256× |
| RTX 5090 | 1.281× | 1.233× |
### W3L009. Dual Q8 pair projection scale transpose

The live pair decode owns two independent 1024×2048
Q8 matrices. Each warp visits eight K256 phases. The
first eight lanes separately fetch two 16-byte slices
of scales at each phase, then issue two shuffles. Try
one full 128-byte read of each scale row with each
lane owning two adjacent groups. Shuffle the packed
values and unpack according to the low bit of each
four-lane subgroup. Also try a direct all-lane read
and exact signed-pair conversion through biased half
lanes. Preserve each FP32 product and accumulation.
Predict 1.10–1.25× hot and at least 1.05× on rotating
weights. Compare Rows4, 8 and 16 and the strongest
separate GEMV if compatible. Require byte equality
and ≥1.05× against the best incumbent at the same
residency, no repeated loss over 2%.

The K2048 DFlash pair contract requires adjacent K/V
row views, but outputs are separate. A warp currently
does both outputs. Assign independent warps to K and V
via a second grid dimension to double the warp supply
without changing columns per dot, reduction order or
launch count. Test separately and with the scale
transpose, including 64 weight pairs (272 MiB).

The pilot gave 1.187× for four rows per CTA, split
K/V grids and packed-half conversion, and 1.201× for
two rows. Compare both against all dual decode widths
and two separate Q8 R8T4 SIMT launches from the exact
linear schedule. Keep the four-row contract if it is
within the noise of the narrower grid. Check equality
on every matrix of the rotating pool and vary the
working set from one to 64.

On nine boards, four split rows reached 1.187× versus
the active Rows4 launcher and 1.086× geometric mean
against the strongest of all four incumbent schedules
per working set. Two split rows were within 1% at
1.090× against that stronger baseline. Retain four rows.
Retest the production implementation on all nine,
including all 64 K/V pairs and the R8 and R16 schedules.
The two-call alternative uses the separate R8T4 SIMT
schedule and lost on every GPU.

Production split Rows4 gained 1.184× against stock
over 81 board/working-set cases. The best comparator
on Turing at two K/V pairs was Rows16, which beat
split Rows4 by 3.4% in both runs. The split Rows16
candidate also lost 2.4% there. Rerun a single-warp
dual dot with packed scales, and direct scale loads,
against both incumbents at all working sets before
deciding. Avoid any split-by-board rule.

Keeping K and V in one warp, broadcasting each FP16
scale directly to four adjacent lanes and expanding
signed byte pairs hit 1.188× over Rows4 and 1.104×
over Rows16 with neither repeated loss. The very same
two-row dot exists in K2048 SwiGLU decode. Extend the
experiment there before adopting either implementation.
Treat both callers as one optimization if retained.
Leave forced schedules unchanged unless they also
clear the guard.

The SwiGLU extension was marginal (1.04975× against
the fastest comparator), so it is excluded. The KV
pair reached 1.180× over the default and 1.079× over
the strongest alternate per working set. Retest the
production direct-scale code in place with all three
legal warp counts. No new queue or grid dimension.

Final decision: retain direct scale broadcasts and
signed byte pairs with the original dual projection.
Rows4 gained 1.179× over stock across nine boards and
nine working sets (1 to 64 K/V pairs), worst 1.063×.
Taking the smallest paired ratio against stock Rows4,
Rows8, Rows16 and two separate R8T4 calls per case
still gave 1.078×, worst 0.996×. The forced Rows8 and
Rows16 variants together averaged 1.106× against their
respective baselines, worst 0.987×. Two paired ABBA
runs of nine warmed graph samples per leg, synthetic
inputs. All 486 comparisons matched every byte and
the guard. The separate 64-pair check passed across
the fleet and the public linear pair oracle with a
second independent decode seed passed on 3090.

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

### CW93. Compute the Gemma 4 router norm only in its owning CTA

Every expert computes a different dot product against the same input. Only expert zero publishes
the sum of squares. Skip its duplicate reduction in the other 127 CTAs and fit the shared tile
to the four tokens that a block actually owns. Preserve the FP32 reduction order and the early
PDL trigger.

Compare all 128 logits and every squared norm by bytes. Add widths immediately below, at and
above four to the public MoE test. The complete NVFP4 route is supported on the two Blackwell
boards in this fleet. The forced wider SmallT calls are not public dispatch results.

D=2816, 128 experts. All widths 1 through 32 and 44, 64, 95 and 128 on the two SM120 devices.
Each leg is the median of seven CUDA Graph replays after warmup. Two paired ABBA sweeps with
different seeds and reverse width order. Use 32 calls per graph through 16 columns and eight
above. A/B is (A1+A2)/(B1+B2) for the isolated kernel, excluding downstream overlap, with reused
buffers. Generated inputs. Reference be4cf0f8b.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| RTX 5070 Ti | 3.892 | 3.428 | 1.135× | 1.061× | 32/32 |
| RTX 5090 | 3.739 | 3.560 | 1.050× | 1.024× | 15/32 |
| All targets | 3.815 | 3.493 | 1.092× | 1.024× | 47/64 |
| Decode | 1.964 | 1.763 | 1.114× | 1.086× | 4/4 |
| SmallT | 3.988 | 3.656 | 1.091× | 1.024× | 43/60 |
| Forced wider control | 8.711 | 7.782 | 1.119× | 1.002× | 64/80 |
### BG01. Factor the generic embedding index into token and feature

- Regime outside the linear gap map, gathering the embedding rows of
  GGUF and row/group-quantized checkpoints, including Qwen and Gemma.
  The original kernel divides a signed 64-bit offset by runtime K once
  per lane per iteration. A grid of 128-feature CTAs along x and tokens
  along y removes that divide. A token stride along y retains T > 65535.
  The token ID is uniform over each CTA. The dependent read is unchanged.
- Frozen 2026-12-27. Expect time ratio 0.63–0.90 at T1–16 and 0.75–1.01
  at T128–2048, D2048–6656. ABBA (old, candidate, candidate, old)
  event timings on warm CUDA graphs against be4cf0f8b, same compiler
  and target for both builds. Check every output against the baseline
  and the public Op tests independently. Keep a variant at ≥1.05x
  geometric mean with no repeatable losses over 2% in the changed
  path, transferring from Ada to Volta, Turing, Ampere and Blackwell.
  Count mechanisms separately from codecs and measured cells.

### BG02. Specialize the generic embedding by weight codec

- The table codec is constant for every call. The existing switch in
  decode_element covers 37 formats. Resolve it once on the host. The
  GPU uses the same decoder with a constant enum, so it only compiles
  one branch per kernel. Keep BG01 geometry and compare with BG01.
  The compiled kernel count and binary size increase.
- Frozen 2026-12-27. Expect ratio 0.60–0.85 of baseline and 0.85–1.0 of
  BG01 on small grids, 0.5–0.90 and 0.70–1.02 at prefill. As BG01.

### BG03. Store adjacent BF16 pairs in the generic embedding

- Two neighboring values generally share metadata (group scale, code
  byte or codebook entry). Decode both in one lane, exposing reuse to
  the compiler, pack a single four-byte store and cut thread count by
  two. Use only if the destination allows this alignment.
- Frozen 2026-12-27. Expect ratio 0.52–0.90 at T1–16 and 0.34–0.78 at
  T128–2048 vs baseline. Compare with BG02 to assess the lost parallelism.
  Same protocol as BG01.

### BG04. Decode one codebook word per lane

- GGML IQ1/IQ2/IQ3 decode four consecutive values from a common grid
  lookup. Each lane can consume four values and store eight bytes,
  replacing up to four dependent index/table chains with one. Q3,
  Q4 and zero-point groups can reuse the same scales. A warp covers
  128 values and one CTA covers two 256-value blocks at 128 threads.
- Frozen 2026-12-27. Expect ratio 0.44–0.85 vs baseline for IQ at
  T128–2048 and 0.55–0.95 at T1–16. Compare all codecs as BG01.

### BG05. Reuse 32-lane packed planes of GGML superblocks

- In Q2_K/Q3_K and Q6_K pairs of values 32 or 64 places apart share
  high or low code bytes. In Q4_K/Q5_K the high nibble is 32 places
  apart. Traverse corresponding positions in four 32-wide stripes
  from each 128-value half-block. One warp writes four complete lines
  with no extra alignment contract. Keep the existing decoder arithmetic.
- Frozen 2026-12-27. Expect ratio 0.40–0.79 at prefill and 0.53–1.00
  at short T for K-quants. Test all codecs as BG01.

### BG06. One row per grid ordinate with two parallelism regimes

- BG01 regressed at prefill, BG02 ran more CTAs than the baseline and
  regressed on Blackwell. BG03 and BG04 won on long calls, but four
  values per lane cost up to 36% on short calls. A paired CTA of 128
  threads has the original 256 outputs, with two values per lane. Once
  a four-value CTA grid has at least 512 CTAs, use four values, otherwise
  two. Remove the per-CTA token stride and loop branch by launching
  exactly T grid ordinates and preserve the original general path beyond
  the grid limit or if the output cannot hold paired stores.
- Frozen 2026-12-27. Expect time ratio 0.65–0.99 for 2-wide and
  0.25–0.73 for 4-wide stores. Exercise all 33 public generic formats
  at D2048–6656, plus partial tiles, alignment and grid limits.
  Same protocol as BG01.

### BG07. Keep the five-trits-per-byte codec scalar

- BG06 lost up to 10% on TQ1_0. Its unpacking uses different base-3
  digit indices across 32-, 16- and 4-value planes. Grouping adjacent
  features is not consistently beneficial here.
- Frozen 2026-12-27. Preserve the existing TQ1_0 launch, expect
  a time ratio of 0.98–1.02 for unchanged controls, 0.65–0.99 for
  two values and 0.25–0.73 for four. Repeat the BG06 matrix.

### BG07 transfer check. Broader lookup working sets

- Frozen 2026-12-27 after the 256-row run. Keep the candidate unchanged.
  Measure all 33 codecs with random indices in 65,536 rows and repeated
  indices in 16 rows. Hold out D6144 T8 and T4096, D3584 T64, D4096 T1024.
  Expect less gain near the memory bandwidth limit. Test for a geometric
  mean above 1.05x in both patterns, byte agreement and the same controls.

### BG01–07 measurements, 2026-12-27

One family with two store widths, tested on GV100, 2080 Ti, 3090,
4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti and 5090. The number
of codecs and the number of cases measure coverage.

- Against the original scalar fallback, the five exploratory kernels
  measured 0.796x, 1.287x, 1.526x, 1.627x and 1.496x geometric mean
  speedup respectively (1,485 cases each). All five had individual
  losses exceeding 2%. BG06 reached 1.798x overall but regressed on
  TQ1_0. Only BG07 is enabled.
- Final warm CUDA graph comparisons use the existing scalar kernel
  and new dispatch from the same translation unit. Each A or B value
  is the median of ten event measurements, with one warm replay per
  measurement. Divide the sum of the two A medians by the sum of the
  two B medians. A replay has 32 calls below 1 Mi output elements,
  eight otherwise and two above 8 Mi on the transfer test. Each call
  reuses its synthetic token IDs. This measures GPU execution alone.
- The initial 256-row matrix has 12 shapes per codec, plus partial
  widths, store offsets and T65536. The transfer check uses the four
  held-out shapes above. No output bytes differed in 6,138 comparisons.
  The public generic embedding test also checks 33 codecs against
  independently decoded weights, input bytes and allocation guards.

| Final BG07 path or check | Cases | Geometric mean | Minimum |
| --- | ---: | ---: | ---: |
| 256 rows, two values | 2,115 | 1.410x | 1.056x |
| 256 rows, four values | 1,440 | 2.706x | 1.142x |
| Random among 65,536, both widths | 1,152 | 2.045x | 1.062x |
| Repeated among 16, both widths | 1,152 | 2.116x | 1.089x |
| All changed calls, 32 codecs | 5,859 | 1.929x | 1.056x |
| Unchanged path, including TQ1_0 | 279 | 1.002x | 0.977x |

All changed cases cleared 1.05x in this run. Per-board geometric
means ranged from 1.643x on 5090 to 2.204x on 4060 Ti. The four-wide
minimum missed the predicted time bound (1 / 1.142 = 0.876).
One unchanged case also missed the 2% noise band. On 4090, Q4_K D5120
T8 went from 1.504 to 1.288 microseconds and T1024 from 28.800 to
9.984. These are isolated gathers. The same addresses recur in graph
replays even in the large-vocabulary check. Neither cold-cache timings
nor end-to-end inference gains follow from them.
### WL15. Share a G32 scale request in a Q8 single-column GEMV

- **Gap.** Registered Q8A16 decode tiles, including Gemma 4 assistant
  projections. A warp consumes V signed bytes per lane. Its 32 V codes
  need V halves. Instead of asking V lanes and shuffling, let each group
  of 32 / V consumers ask for the same aligned half together. That keeps
  the sectors of the load and removes a lane predicate and a shuffle.
  A static K covers complete warp phases, even if the last round of a
  row has no work for some of its W split warps.
- **Discovery, frozen 27 Dec 2026.** Predicted 0.88–0.98 times current
  latency for direct requests on static K. Rejected the unrestricted
  change. A four-column K16384 GEMV on the RTX 4070 Ti regressed to
  0.712× speed in a repeated-matrix graph. Even at one column the RTX
  4090 saw 0.912× on a loop with 16 complete rounds. With equal visits
  per warp the compiler can already schedule uniform scale requests.
- **Confirmation, frozen before two fresh runs.** Try the single-column
  loop with unequal visits only, `K % (W * 32 * V) != 0`. Expect 1.108×
  reusing a matrix and 1.063× cycling code planes. Require at least 1.05×
  in aggregate, no repeatable regression beyond 2%, and matching output
  bytes. This is a repeatability check on the discovery fleet.
- **Measured.** The 12 matching registered schedules on each of nine
  boards gave **1.1064×** on 108 repeated-matrix cases. Cycling at least
  128 MiB of code planes gave **1.0623×** on 99 cases. The matrix exceeding
  128 MiB was measured only in the first set. The minimum paired result
  was 0.9900×. The 135 unchanged controls gave 1.0002×. All BF16 bytes
  and guards matched. On a rotating N10240 K2816 call the RTX 2080 Ti
  went from 81.83 to 56.20 us. For N1024 K10752 the RTX 4090 went from
  14.00 to 13.71 us.
- **Protocol.** Against `be4cf0f8b`, same compiler per board, CUDA graph
  ABBA with ten event samples per arm, one untimed replay before each
  sample. Average each arm's two medians then take the geometric mean of
  paired ratios over runs and cases. Repeating the same matrix does not
  imply L2 residency. These are isolated projection times. The independent
  full FP64 check including graph replay is
  `ninferno_linear_q8_decode_scales_test`.

| GPU | Repeated | Rotating |
| --- | ---: | ---: |
| GV100 | 1.135× | 1.159× |
| RTX 2080 Ti | 1.190× | 1.209× |
| RTX 3090 | 1.121× | 1.134× |
| RTX 4060 Ti | 1.081× | 1.009× |
| RTX 4070 Ti | 1.086× | 1.011× |
| RTX 4070 Ti SUPER | 1.105× | 1.022× |
| RTX 4090 | 1.137× | 1.021× |
| RTX 5070 Ti | 1.059× | 1.006× |
| RTX 5090 | 1.051× | 1.013× |
### WL47 through WL53. E4M3 pairs for FP32 dot products before SM80

- **Regime.** FP8 rows with BF16 activations on Volta and Turing,
  including Qwen3.8 dense projections. The SIMT and GEMV innermost
  loops consume FP32 pairs. Without BF16 arithmetic the old path
  builds an exact FP16 pair, widens it to FP32, rounds to software
  BF16 and expands those bits back to FP32. Every finite E4M3 code
  is exactly representable in FP16 and FP32, including subnormals
  and signed zeros. Return the first FP32 pair directly. Preserve
  the GEMV load ring, FMA order, row scales and epilogues.
- **Discovery, frozen 27 Dec 2026.** WL47 predicted 0.60–0.90
  of GEMV time before SM80 and a smaller effect on newer hardware.
  Across four linear geometries and four same-K holdouts, repeated
  and cycling weights, 1.649× on GV100 and 1.277× on RTX 2080 Ti.
  On the seven newer devices the range was 0.997–1.020×.
  WL48–52 tested exact token widths, deeper unrolling, a GEMV
  substitution and the pair change on the plain and fused N34816
  K5120 SIMT routes. Exact widths alone gave 1.138× on GV100
  and 1.062× on RTX 2080 Ti. With the new pair widening, 1.718×
  and 1.431×. The pair change alone did better at 1.758× and
  1.459×. Retain the original schedule.
- **WL53, frozen before fresh confirmation.** Change the shared
  SIMT and GEMV pair conversion only below SM80. Predict 0.55–0.85
  of time there. Keep at 1.05× aggregate with exact output bytes,
  an intact guard and no repeatable regression over 2%. Check the
  seven unchanged devices as controls. Against `be4cf0f8b`,
  **1.4726×** over 50 changed cases, minimum 1.1765×. The 175
  controls gave 1.0000×, minimum 0.9916×. This includes a real
  difference between runs. On RTX 2080 Ti the first N14336 K5120
  GEMV gave 1.543× and 1.117×. The minimum single-run ratio over
  all changed cases was 1.110×.

| Operator | Cases per GPU | GV100 | RTX 2080 Ti |
| --- | ---: | ---: | ---: |
| Linear, four GEMV and four SIMT | 8 | 1.602× | 1.353× |
| Residual add | 5 | 1.619× | 1.289× |
| Attention Q, K, gate, V | 1 | 1.491× | 1.363× |
| GDN input | 4 | 1.555× | 1.435× |
| GDN convolution and snapshot | 3 | 1.412× | 1.293× |
| SwiGLU | 4 | 1.756× | 1.457× |

- **Protocol.** Two isolated CUDA graph ABBA runs with ten samples
  per arm, each preceded by an untimed replay. Within a run divide
  the mean of the two baseline medians by the mean of the two new
  medians. Aggregate ratios geometrically. Cycle matrices covering
  at least 128 MiB of codes. A single gate/up matrix is larger
  than that. All projected BF16 outputs and snapshot histories
  matched. For fused SwiGLU T4, GV100 went from 514.05 to 286.59 us
  and RTX 2080 Ti from 462.97 to 315.41 us. Counter profiles for
  these older boards are unavailable.
- **Decision.** Keep the pre-SM80 conversion inside the dot-product
  decoder. The generic GEMM conversion and native BF16 routes are
  unchanged. The production widening test compares both FP32 bit
  patterns against CUDA's published FP16 pair conversion expanded
  to FP32. All 64,516 finite pairs passed on GV100, RTX 2080 Ti
  and RTX 4070 Ti. The converter excludes E4M3 NaN codes.
### W3L010. Cooperative sparse R8 activation quantization

A grouped R8 down CTA quantizes all 32 values of each
activation block in one lane. At K512 and a single
slot only 16 lanes work, and each owns 32 floats on
top of the live weight registers. Try four and eight
adjacent lanes per activation block. Exchange absolute
maxima, round and pack the local signed codes, and
reduce integer sums only for affine decoders. Preserve
the near-slot layout, tails and all dot reductions.
Predict 1.10–1.40× for short rows and less for several
slots. Check all schedules, min-term, symmetric and
codebook codecs, including short tails. Require exact
outputs and guards, ≥1.05× geometric mean against the
best incumbent and no repeated loss over 2%.

The 4-lane pilot gained 14–20% at K512, one slot,
and 9–15% at two slots, but lost on larger tiles.
Eight lanes cost more. Quantizing only live slots
is valid because the down stage has no far reads
and every near consumer checks count. Test that
independently. For one cooperative pass per CTA at
K512 and one or two slots, use warp-aligned groups
and a DP4A with unit bytes for the affine sum.
Compare a two-lane implementation and measure the
live-slot loop as the general fallback.

A live-count scalar fallback removes work on sparse
eight-slot jobs but is nearly neutral elsewhere.
Four lanes won at one CTA pass (32 active 32-value
blocks). Try a compact runtime path at that boundary:
each lane reads a BF16 vector, the group exchanges two
maxima, each lane stores a 64-bit half of one uint4.
Address the flattened active row directly because
a.ldx equals the expert K in the down stage unless a
bank is padded. Keep the existing pitched path for
padded calls. Remeasure broad jobs for register cost.

A CTA-wide runtime branch gained 5–9% at short widths,
but its register allocation cost up to 10% on longer
Q4_K rows on Blackwell. Keep stock binaries for those
calls. Instantiate the four-lane loop only for the two
smallest job schedules, and only dispatch it when the
entire scheduled activation fits in one CTA pass and
the input has no pitch. Do not retain the scalar loop
change, which did not pay for itself independently.
Test staged experts and codebooks explicitly.

Three of 1044 narrow comparisons regressed repeatedly,
all on 3090 with a single slot and K768 or K1024,
including a 0.956× Q6_K result. These are the large
planes of the contiguous K-block formats. Test a
two-lane reduction for one slot and use the explicit
half-warp ceiling if it also loses: at most 16 input
blocks per slot and two slots in one pass. No board
or format branch.

Two-lane packing retained the Q6_K losses on 3090.
Adopt the half-warp limit of 16 blocks per slot at
NT1 or NT2 across formats. Keep the aligned four-lane
path as a separate task, leaving longer widths on the
existing kernels. Check the production entry, staged
and regular experts, and an independent two-token
test for each R8 profile.

With the half-warp limit, the production entry was
1.163× over 1404 active pairs on nine GPUs from GV100
to RTX 5090. The slowest pair was 0.999×. All outputs
and guards matched across two CUDA Graph ABBA runs.
Each leg used the median of nine samples of 16 calls.
K256 and K512 cover Q4_K, Q5_K, Q6_K, Q4_0 and IQ4_NL
at one and two slots in both direct and relocated banks.
The G32 formats also cover narrower widths and tails.
The layer tests with a new two-token R8 case passed
on 3090. The measurements cover isolated down kernels.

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
- **Byte rule.** Bounded error, not exact (E4M3 activations): `check_fp8_block_a8` bounds the
  relative error at 0.05 (SwiGLU 0.07), activation magnitudes from 2^-4 to 2^4 a block. KLD of
  the model on the quick corpus (`ninferno-perplexity`, Qwen3-8B-FP8, context 4096, stride
  2048; RTX 4060 Ti at 56589ea44, this tile against the exact reference): mean KLD 0.0031,
  median 0.0008, p99 0.035; top-1 agreement 97.8 %; PPL ratio 1.0011.
- **Decision.** Kept, as an intercept in `generic::run`; its route on the selector side (describe,
  goldens, manifests) is #1265.

### CW03. Reduce FP8 cache row magnitudes with a native warp maximum

For full FP8 cache rows the running K and V maxima start at +0 and accumulate nonnegative
magnitudes by fmaxf. Their unsigned bit order is exact. On SM80+ use two native warp reductions
in place of ten shuffle steps. The row scales and represented-value boundary stay the same.

Expect 0.85–0.97 times the old duration on short rows and 0.88–1.03 on long rows. Frozen
2026-12-27. Require exact bytes, independent operator checks, at least 1.05× geometric mean
throughput in the target regime on two architectures and no repeatable loss over 2% on changed
paths.

D=256, two or four KV heads. Direct widths 1, 4, 8, 32, 127, 128, 129, 512 and 2048.
Four-request masked widths 1, 3, 64 and 129.

Synthetic CUDA graph ABBA on nine devices, two sweeps with different seeds, page offsets and
reverse suite order. Each arm uses the median of seven replays after warmup. A replay has 32
launches through T128 and eight above it. Speedup is (A1+A2)/(B1+B2) for the isolated kernel.
All output planes, untouched slots and scale bytes matched the original implementation. The
combined KV changes passed the operation oracle on all nine cards.

Against be4cf0f8b on the changed path, 341 of 364 comparisons reached 1.05×. The geometric mean
was 1.075× and the minimum 0.988×. No active case lost over 2% on both sweeps. On 104 controls
the geometric mean was 1.000× with a minimum of 0.978×. 0 control cases were below 0.98× in both
sweeps.

A second experiment loading V in pairs was rejected. It regressed against the new reduction on
Ada and Blackwell. The older GPUs retain the shuffle path.

Times are geometric means across the affected sizes and both runs per GPU. Ratios use unrounded
times. No model-level timing is inferred.

| GPU | Path | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---|---:|---:|---:|---:|---:|
| RTX 3090 | FP8 | 4.762 | 4.485 | 1.062× | 1.042× | 48/52 |
| RTX 4060 Ti | FP8 | 2.262 | 2.093 | 1.080× | 1.048× | 50/52 |
| RTX 4070 Ti | FP8 | 2.173 | 2.030 | 1.071× | 1.023× | 47/52 |
| RTX 4070 Ti SUPER | FP8 | 2.114 | 1.974 | 1.071× | 1.003× | 49/52 |
| RTX 4090 | FP8 | 2.113 | 1.980 | 1.067× | 1.044× | 51/52 |
| RTX 5070 Ti | FP8 | 1.945 | 1.789 | 1.087× | 1.008× | 47/52 |
| RTX 5090 | FP8 | 1.848 | 1.705 | 1.084× | 0.988× | 49/52 |
### CW90. Distribute Gemma 4 expert reductions across the hidden dimension

A single CTA per token leaves nearly all SMs idle during verification. Each warp now owns 256
channels of a token as a separate CTA. Keep the eight terms per channel in the original rank
order with FP32 FMA and a single BF16 rounding. Preserve the programmatic dependency on the down
projection. The old grid stays available to forced SmallT runs above the public cutoff.

Check every BF16 element against the previous grid and an independent CPU std::fma reference.
Exercise every production width, identity and shuffled expert row assignments. Extend the public
decode parity test to eleven tokens. Two preliminary alternative layouts mismatched on the RTX
5090 with asynchronous buffer initialization. They are excluded. Both retained paths passed
after a synchronization before the first launch.

CUDA Graph ABBA on nine devices against be4cf0f8b, 48 calls per graph, median of seven replays
per leg. Two seeds, reverse width order. Generated expert outputs, 2816 hidden channels and
eight experts. Geometric means of (A1+A2)/(B1+B2) for the isolated final weighted sum, with both
layouts. The public SmallT route is T=2 to 16. Direct decode, prefill, expert projections and
router are unchanged. Timings exclude producer overlap.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 3.891 | 2.174 | 1.790× | 1.595× | 60/60 |
| RTX 2080 Ti | 4.027 | 2.042 | 1.972× | 1.676× | 60/60 |
| RTX 3090 | 2.653 | 1.611 | 1.647× | 1.417× | 60/60 |
| RTX 4060 Ti | 1.970 | 1.452 | 1.356× | 1.094× | 60/60 |
| RTX 4070 Ti | 1.991 | 1.270 | 1.568× | 1.322× | 60/60 |
| RTX 4070 Ti SUPER | 2.002 | 1.273 | 1.573× | 1.372× | 60/60 |
| RTX 4090 | 2.186 | 1.322 | 1.654× | 1.493× | 60/60 |
| RTX 5070 Ti | 1.842 | 1.178 | 1.563× | 1.292× | 60/60 |
| RTX 5090 | 1.893 | 1.074 | 1.763× | 1.569× | 60/60 |
| All active | 2.384 | 1.449 | 1.646× | 1.094× | 540/540 |
| Forced SmallT at one token | 2.321 | 1.188 | 1.954× | 1.839× | 36/36 |
| Rejected above 16 | 4.081 | 3.748 | 1.089× | 0.881× | 75/180 |
### WL16 and WL17. Issue both columns of a Q8 verification pair

- **Gap.** A registered Q8A16 GEMV with V8 and two columns of capacity
  admits a partial tile. The generic loop guards the second activation
  read on every visit. A prefetch of up to 64 code bytes per lane can
  overlap a producer only with a programmatic dependent launch. For a
  full pair without that dependency let the two activation reads issue
  alongside the actual code requests. Preserve each dot's FMA order,
  warp sum and split sum.
- **Discovery, frozen 27 Dec 2026.** Predicted 0.85–0.97 times current
  latency for dropping the prefetch (WL16) when reusing one matrix,
  0.95–1.02 cycling weights. Predicted 0.75–0.95 and 0.88–1.00 for
  compiling out dead token tests on full tiles (WL17). Rejected both
  broad changes. On the RTX 4070 Ti the first lost 8% on a V8 W8 pair
  and the second lost 6% on a four-column K10752 tile with rotating
  weights. Combining them for all full tiles still gave 0.899× on a
  V16 K32256 pair on the RTX 2080 Ti.
- **Confirmation, frozen before two fresh runs.** One specialization for
  a static K, V8, full row tiles and exactly two columns of two, without
  PDL. This lets the compiler unroll two independent accumulators without
  carrying the larger V16 operand set. Retain the original kernel for
  partial tiles and on PDL devices. Cost is an additional instantiation.
  Predicted 1.10× repeating one matrix and 1.07× cycling code planes.
  Require at least 1.05× in aggregate, no repeatable loss beyond 2%
  and matching output bytes. This retests the discovery fleet.
- **Measured.** The 15 matching registered shapes per non-PDL board
  gave **1.1106×** on 105 repeated-matrix cases and **1.0750×** on
  105 cases cycling at least 128 MiB of codes. The minimum paired
  result was 0.9851×. The 330 unchanged controls, including partial
  pairs and the RTX 5070 Ti and 5090 schedules, gave 1.0010×. All BF16
  bytes and guards matched. Gemma 4 assistant N1024 K16384 with rotating
  weights took 37.82 to 27.09 us on the RTX 3090 and 22.98 to 21.07 us
  on the RTX 4090.
- **Protocol.** Isolated projections against `be4cf0f8b`, same compiler
  per board, CUDA graph ABBA with ten event samples per arm, one untimed
  replay before each sample. Average each arm's two medians then take
  the geometric mean of paired ratios over runs and cases. Repeating one
  matrix does not imply L2 residency. The independent full FP64 check
  including graph replay is `ninferno_linear_q8_pair_test`.

| GPU | Repeated | Rotating |
| --- | ---: | ---: |
| GV100 | 1.116× | 1.120× |
| RTX 2080 Ti | 1.186× | 1.192× |
| RTX 3090 | 1.140× | 1.140× |
| RTX 4060 Ti | 1.086× | 1.016× |
| RTX 4070 Ti | 1.078× | 1.017× |
| RTX 4070 Ti SUPER | 1.089× | 1.031× |
| RTX 4090 | 1.084× | 1.024× |
### W3L012. Flatten the grouped W4A8 and MX8 pack pass

The standalone MoE prefill packer computes a dynamic
64-bit row division even when input and output are
contiguous and every 32-value block maps to itself.
Use a flat vector address for that case. Shorten the
32-element maximum chain via four independent pairs
and obtain the signed sum from packed bytes via DP4A
on integer calls. Preserve the FP32 maximum and scale
rules, including MX8's exact scale exponent. Test
256-, 128- and 64-thread launches with no new buffers.
Predict 1.10–1.40× over the standalone packer at
prefill widths, with no change to padded calls. Check
the codes, scales, sums, zero blocks, overflow and
non-finite handling separately, paired geometric
gain ≥1.05× and no repeated loss over 2%.

The 128-thread flat pass reached 1.17–1.24× with the
existing INT8 arithmetic on short requests in a five-GPU
pilot. DP4A did not consistently improve this. Beyond
the short grid it occasionally lost over 10%. Retain
the existing common codec and check a compact 128-thread
grid up to 256 CTAs (at most 2 MiB BF16 input). Treat
each G32 block as a one-block row to fold the address
calculation. Recheck both integer and E4M3 paths around
the boundary and on untouched pitched calls, with a
separate test of all BF16 bit patterns.

A four-warp CTA degraded the repeated E4M3 near-wave
boundaries by up to 9.1% on both Blackwell boards. The
integer pass also showed repeated losses on a smaller
Ada GPU. Hold the original eight-warp wave size fixed
and test the flat address calculation independently.
Use a 32-bit task index only on short grids.

Keeping eight warps reduced the gains and retained
losses over 5% on larger Ada calls. Four warps won
consistently up to 64 CTAs (at most one CTA per SM
on a 64-SM device). Commit to that narrower grid,
regardless of architecture. Include down K256 and the
last active and first inactive rows for each width.
Exclude the unsupported Volta route from gain claims.

The 64-CTA limit yielded 1.211× over 1020 finite
short-pack pairs on eight GPUs from RTX 2080 Ti to
RTX 5090, with a slowest pair of 1.030×. The ten
board/codec combinations also passed every BF16 bit
pattern, signed zero, NaN and infinity blocks. All
outputs and guards matched in two CUDA Graph ABBA runs.
Each leg took the median of nine event samples (64
calls per short sample). The inactive controls showed
noise down to 0.920× at four calls per sample. Their
machine code matched stock in local SM75/86/89/120a
builds. The 3090 layer and 5070 Ti MX8 tests passed
across the new K256, top-4, T256/257 boundary.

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

### CW79. Pair BF16 channels across batched GDN snapshot tiles

Load, update and publish two independent channels per thread in batched materialized GDN. Use
128 threads per CTA and four time steps. Retain all four FP32 FMAs per channel and delay aliased
state publication exactly as in the one-request implementation. Keep the prior kernel for odd or
misaligned planes, width below 8 or over 16, and ragged batches over four requests below three
full tiles. The single-request path is unchanged.

Check every BF16 output and snapshot byte against fresh parent buffers. Both dense and ragged
invocations cover initial histories in the first, last or middle slot and disjoint histories.
The public test covers a three-request batch with widths eight through eleven, feeding
materialized BF16 projections directly into the convolution. The original Q4/Q5 cases remain.
The earlier additional Q4/Q5 case at B=3 W=11 exceeded the FP64 criterion on state element
15518. Relinking with the baseline convolution produced exactly the same failure on RTX 4070 Ti.
See the original test in cf50e7b50 to reproduce the remaining projection discrepancy. No
tolerances were changed. Unpaired scalar time tiling lost up to 30% in earlier trials.

CUDA Graph ABBA on nine devices against CW77, which retains CW72 for batches. Two sweeps with
different seeds and reverse width order. Median of seven replays per leg. Use 32 calls per graph
below 32 aggregate columns and 12 above, with reused state for the timed runs. Geometric means
of (A1+A2)/(B1+B2) for the isolated convolution. Every batch size from two to eight, every width
from eight to sixteen, 8192 and 10240 channels. The final row measures an excluded region. No
projection or model throughput claim.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 13.054 | 10.076 | 1.296× | 1.012× | 476/480 |
| RTX 2080 Ti | 12.256 | 10.095 | 1.214× | 0.987× | 461/480 |
| RTX 3090 | 7.620 | 5.301 | 1.437× | 1.063× | 480/480 |
| RTX 4060 Ti | 6.566 | 5.637 | 1.165× | 0.973× | 466/480 |
| RTX 4070 Ti | 5.131 | 4.056 | 1.265× | 1.018× | 464/480 |
| RTX 4070 Ti SUPER | 5.113 | 4.141 | 1.235× | 0.968× | 445/480 |
| RTX 4090 | 4.584 | 3.244 | 1.413× | 0.986× | 464/480 |
| RTX 5070 Ti | 4.783 | 3.607 | 1.326× | 1.000× | 453/480 |
| RTX 5090 | 4.400 | 2.649 | 1.661× | 1.161× | 480/480 |
| All active | 6.484 | 4.884 | 1.327× | 0.968× | 4189/4320 |
| Active B = 2 | 4.913 | 3.094 | 1.588× | 1.127× | 720/720 |
| Active B = 3 | 5.202 | 3.647 | 1.426× | 1.013× | 717/720 |
| Active B = 4 | 5.509 | 4.147 | 1.328× | 0.987× | 710/720 |
| Active B = 5 | 6.883 | 5.343 | 1.288× | 1.023× | 534/540 |
| Active B = 6 | 7.793 | 6.357 | 1.226× | 0.968× | 499/540 |
| Active B = 7 | 8.617 | 7.173 | 1.201× | 1.001× | 514/540 |
| Active B = 8 | 9.230 | 7.888 | 1.170× | 0.973× | 495/540 |
| Rejected short ragged | 5.496 | 4.651 | 1.182× | 0.925× | 624/720 |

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

### CW77. Prefetch complete GDN projection tiles before the causal updates

Load the four independent BF16 inputs into registers before computing the serial dependence
chain. Unroll the four updates and predicate tail writes. No change to the tile grid, the local
order of the four FMAs, the history publication or the existing fallback. Unrolling alone was
nearly flat on the pilot boards.

Compare every output byte and every snapshot slot with the parent on freshly initialized
buffers. Include disjoint history, in-place first, middle and last state, and untimed zero live
columns or a half-full request. Test the final tile with two and three valid columns against the
complete FP64 reference in the public test. A speculative extension to several requests lost up
to 30% against CW72 and stays disabled.

Paired CUDA Graph ABBA on nine devices with 8192 and 10240 channels, one request, widths 8 to
512. Two sweeps with different seeds and reverse width order. Each leg is the median of seven
replays. Use 32 calls per graph below 32 columns, 12 below 256 and four above. Timed runs reuse
state. The ratio is (A1+A2)/(B1+B2) for the isolated materialized convolution against CW73. The
last row is a separate rejected experiment. No full model speedup inferred.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 8.023 | 7.490 | 1.071× | 1.013× | 151/208 |
| RTX 2080 Ti | 8.739 | 8.015 | 1.090× | 0.969× | 182/208 |
| RTX 3090 | 5.507 | 4.752 | 1.159× | 1.020× | 189/208 |
| RTX 4060 Ti | 5.984 | 5.553 | 1.078× | 1.001× | 144/208 |
| RTX 4070 Ti | 4.287 | 3.793 | 1.130× | 0.983× | 178/208 |
| RTX 4070 Ti SUPER | 4.199 | 3.669 | 1.144× | 0.992× | 180/208 |
| RTX 4090 | 3.630 | 3.111 | 1.167× | 1.011× | 175/208 |
| RTX 5070 Ti | 3.733 | 3.123 | 1.195× | 0.944× | 193/208 |
| RTX 5090 | 3.117 | 2.487 | 1.253× | 1.009× | 186/208 |
| All active | 4.941 | 4.328 | 1.142× | 0.944× | 1578/1872 |
| Active W ≤ 16 | 2.869 | 2.385 | 1.203× | 1.013× | 842/864 |
| Active W ≥ 17 | 7.874 | 7.213 | 1.092× | 0.944× | 736/1008 |
| Rejected batch > 1 vs CW72 | 5.492 | 4.535 | 1.211× | 0.699× | 144/216 |
### W3L016. Reduce the dense FP8 A8 row in BF16 storage

Each registered row spans 5120, 6144 or 17408 BF16
elements. The quantizer expands the whole tile into
FP32 registers before computing a maximum, then uses
two CTA barriers to elect and broadcast the scale.
Keep the BF16 pairs live. Remove their sign bits and
exclude NaNs before taking an unsigned maximum, which
orders positive finite BF16 values and infinity exactly.
All warps can reduce the short list of warp maxima after
one barrier. Widen values only during E4M3 conversion.
Check scalar, paired and four-pair input transactions,
with fallback on unaligned caller rows if necessary.
Predict 1.15–1.5× on narrow packs, less on long batches.
Require exact codes, FP32 scales and guard bytes across
normal, nonfinite, zero and subnormal inputs. Retain
only regimes with group speedup ≥1.05× and no repeated
loss exceeding 2% against the current row quantizer.

The unsigned pair comparison and explicit NaN masks
cost more than widening on Ada. A single-barrier pass
with four BF16 values per load and conventional FP32
pair maxima gained 1.13× at K5120/6144 through T128,
but approached parity in longer batches. Try the
hardware numeric BF16 pair maximum before the integer
warp reduction. Preserve the E4M3 conversion path and
the original mask and scale semantics for extremes.
Check all three registered widths starting at T17.

A BF16 pair maximum gave 1.125× through 256 tokens
on a five-device pilot and a repeated 0.950× at T512
on one Ada device. Use the existing compact prefill
range through T256 on aligned input and leave larger
calls unchanged. Include T257, larger bulk calls and a
two-BF16 pitch offset as controls. Compare all codes
and FP32 scales on all 65536 BF16 bit patterns.

An asynchronous input copy in the lab raced a new
nonblocking test stream when replacing a full matrix
with exceptional values. Rejected that run. Replaying
after stream-ordered initialization matched all 65536
codes on six devices, but a long row lost 2.8% three
times near a wave boundary on one Ada device. Split
the 34 dependent BF16 maxima of a long per-thread
chunk into two chains and recheck all short widths.
If a long row still loses, use a per-call 4 MiB input
ceiling on top of the original 256-CTA limit.

Two independent chains did not help. Keep one chain
and guard both grid size and the 4 MiB input budget.
This is the same decision for every architecture.
Test immediately before and after the long-row cap
and use the original kernel for all fallback timings.

Across 612 active pairs the measured isolated gain
was 1.127×, below the 1.15–1.5× prediction but above
the acceptance threshold. The lowest pair was 1.004×.
Six GPUs (Ada and Blackwell), K5120/6144/17408, two
ABBA runs with nine CUDA event samples per leg, 64
calls per short sample. All codes, FP32 scales and
end guards matched, including every BF16 bit pattern.
The 270 controls included the edge inputs and offset
and bulk calls of the original kernel. The FP8 A8
linear test passed on 5070 Ti at the new boundaries.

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

### CW180. Transpose Gated DeltaNet state inside each owning warp

For a warp that owns all 128 keys of a value stripe, turn two accumulator elements into the
transposed pair for the next chunk using two shuffles. The odd keys swap which shuffle carries
each element. Use four warps and keep state private through prediction, readout and update.
Reuse shared memory only for the stages and delta, synchronizing the participating warp before
each reuse of its own delta columns. The next chunk still waits at the block barrier. Keep the
existing tile picker, the 8/16-wide kernels, the synchronous-copy fallback and the 32-wide
schedule when the grid fits in one SM wave. In a single wave with at most two chunks keep the
former 64-wide launch too, as the initial pipeline fill has no later chunks to hide it. That
case lost up to 5.6% with FP16 state in an earlier run.

Compare all BF16 outputs and state bytes against the original before every timed pair. Use
distinct result buffers and a fixed input state. Include FP32, BF16 and FP16 state, uneven
tails, raw state initialization, additional head counts and the original dispatch for controls.
The operator test adds an independent rounded-state comparison with 40 value heads and three
calls. The initial prototype with only one float as shared padding misaligned float2 accesses
and was discarded. Four floats keep the alignment. Unconditional warp ownership lost throughput
with synchronous copies. Changing barriers alone gave about one percent.

Time only chunk_recurrence_kernel against be4cf0f8b at the production value tile. Feed both
versions the same represented packets computed by #1944 from generated BF16 data. Use Qwen head
counts 16/32 and 16/48 at T=1,16,17,31,32,33,48,64,127,256,513,1024,2048 and transfers at eight
query heads with V=8,16,24,40,56,64. Two seeded sweeps, reverse primary length order, A/B/B/A
CUDA Graph legs, seven-replay medians. Seven calls through T128, three through 512 and one
above. Ratios compare paired means. Control rows are outside the changed dispatch. Time the
final dispatch on seven asynchronous-copy GPUs. The pre-SM80 binaries keep the synchronous path.
No gain claimed for the exact activation profile.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| RTX 3090 | 33.528 | 28.447 | 1.179× | 1.048× | 208/210 |
| RTX 4060 Ti | 34.754 | 27.265 | 1.275× | 1.034× | 268/270 |
| RTX 4070 Ti | 24.602 | 20.030 | 1.228× | 1.042× | 261/264 |
| RTX 4070 Ti SUPER | 25.131 | 21.139 | 1.189× | 1.041× | 210/216 |
| RTX 4090 | 25.539 | 23.421 | 1.090× | 1.004× | 78/102 |
| RTX 5070 Ti | 20.438 | 17.142 | 1.192× | 1.028× | 196/216 |
| RTX 5090 | 20.258 | 18.879 | 1.073× | 0.994× | 58/84 |
| All targets | 26.678 | 22.295 | 1.197× | 0.994× | 1279/1362 |
| FP32 state | 25.926 | 21.447 | 1.209× | 1.043× | 260/262 |
| BF16 state | 27.407 | 22.691 | 1.208× | 1.007× | 250/262 |
| FP16 state | 28.174 | 24.041 | 1.172× | 1.001× | 237/262 |
| Other head counts | 26.042 | 21.752 | 1.197× | 0.994× | 532/576 |
| Unchanged controls | 7.966 | 7.959 | 1.001× | 0.951× | 0/738 |
### CW89. Normalize a single live QSA split without a reduction

A short call can allocate many splits but have only one live tile range. For a finite maximum
its weight is one. Omit both reductions and retain the original mask for invalid denominators
and nonfinite maxima. Load maximum and sum together in the short multiple-split path. Keep the
wide entry point and register budget for widths above eight. A prototype with one shared launch
bound slowed some wide controls by 18%.

Compare every BF16 output byte on distinct buffers before timing. Include optional gates, ragged
and inactive rows, empty unions, zero denominators, NaN accumulators and infinite maxima. The
public case reserves the invariant grid for 24 heads and a short FP8 KV prefix. Only the
separate merge is timed. When the reserved capacity is one the engine already bypasses it.

CUDA Graph ABBA on nine devices against CW48. Two seeds, reversing capacity order. Median of
seven replays per leg, 32 calls through 4096 allocated head splits and eight above. Generated
partials at 16 or 24 heads, widths 1 to 16, capacities 2 to 256 and batches up to 16. Speedup is
(A1+A2)/(B1+B2). Per-device rows cover short calls with exactly one live split in every active
request. Mixed batches and other controls are separate. Individual control timings can regress.
No claim for complete attention or throughput.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 3.348 | 2.437 | 1.374× | 1.280× | 404/404 |
| RTX 2080 Ti | 2.632 | 1.946 | 1.353× | 1.228× | 404/404 |
| RTX 3090 | 2.532 | 1.838 | 1.378× | 1.263× | 404/404 |
| RTX 4060 Ti | 2.106 | 1.584 | 1.330× | 1.189× | 404/404 |
| RTX 4070 Ti | 1.943 | 1.423 | 1.365× | 1.182× | 404/404 |
| RTX 4070 Ti SUPER | 1.999 | 1.460 | 1.369× | 1.232× | 404/404 |
| RTX 4090 | 2.019 | 1.488 | 1.356× | 1.260× | 404/404 |
| RTX 5070 Ti | 2.028 | 1.466 | 1.383× | 1.246× | 404/404 |
| RTX 5090 | 2.042 | 1.493 | 1.368× | 1.239× | 404/404 |
| One live split | 2.258 | 1.655 | 1.364× | 1.182× | 3636/3636 |
| Mixed | 2.593 | 2.393 | 1.083× | 0.998× | 120/252 |
| Other short calls | 3.479 | 3.351 | 1.038× | 0.938× | 351/3240 |
| Wide control | 3.624 | 3.619 | 1.002× | 0.919× | 12/2016 |
### W3L017. Batch the FP8 TMA final-wave accumulator loads

The FP8 TMA split tail closes each output pair with a
dynamic loop over two to four FP32 partials. The runtime
division, the dependent part loop and its repeated
address updates cost more than four independent reads.
Issue the partials at fixed offsets before closing the
pair in exactly the same order. Check shared activation
and weight-scale reuse across gate and up outputs.
Predict 1.15–1.5× for small tails, with less speedup
for bandwidth-bound tiles. Compare the exact sm_rules
plans for the registered shapes including residual and
paired calls, tail tokens, odd split counts, shifted
tokens and guards. Require exact bytes, geometric mean
≥1.05× and no repeated loss over 2% against production.

The bounded read batch improved the six device/path
aggregates by 18–36%, with all active outputs equal.
Keep the caller's row and token policies and test
every registered split projection shape, including
the legal nonpaired N14336, N16384 and N34816 layouts,
the two different N16384 tile choices, and odd tails.
Do not add alternate launch heuristics.

Across the 5070 Ti and 5090 the final-wave reduction
gained 1.250× on 204 active pairs, with a slowest pair
of 1.053×. Plain, residual and paired SwiGLU paths
measured 1.221×, 1.291× and 1.273× respectively. All
outputs and guards matched in two CUDA Graph ABBA runs
with the median of nine samples of 16 calls per leg.
The test uses the device SM count and the real split
planner. It excludes unsplit and invariant-profile
calls. The FP8 A8 test passed on 5070 Ti, including
an extra 897-token residual case.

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

### CW73. Compute GDN snapshot windows across parallel token tiles

For one request of 8 to 262140 columns, each CTA processes four consecutive tokens. Later CTAs
recover their three predecessors from the immutable projection. Only tile zero may publish to
the initial state slot. If a later snapshot aliases that slot, tile zero produces its three
values after consuming its original history and the other tile skips just that write. This
avoids a race between CTAs without a second launch. The first prototype serialized the entire
request on this overlap and lost 8% in one case. A separate batched experiment regressed and is
not dispatched. The fallback includes the faster CW72 routing.

Compare complete BF16 query, key, value and state buffers to the routed parent. One request,
widths 8 to 512. Test disjoint state and the first, last or middle snapshot as the initial slot.
A middle overlap above width 64 is a correctness-only check. The full public projection test
adds FP64 comparisons for initial slots at the start of the second and third tile, with a final
incomplete tile. The rejected batched trials are listed separately to show why the dispatch is
limited.

Two CUDA Graph ABBA sweeps per GPU with the second reversing width order. The baseline is CW72.
Generated BF16 projections at 8192 and 10240 channels, with 2048 query and 2048 key rows. Each
letter is the median of seven replays after warmup. A graph contains 32 calls below 32 columns,
12 below 256 and four above. The state is reused in timed replays. Correctness is checked with
independent fresh buffers before timing. Speedup is (A1+A2)/(B1+B2) for the isolated convolution
with state publication. Geometric means include both sweeps. Per-board rows cover active calls.
No claim for projection, dependent recurrence, or complete inference.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 22.769 | 10.098 | 2.255× | 1.307× | 132/132 |
| RTX 2080 Ti | 21.508 | 10.177 | 2.113× | 1.191× | 132/132 |
| RTX 3090 | 16.008 | 6.871 | 2.330× | 1.238× | 132/132 |
| RTX 4060 Ti | 11.802 | 7.898 | 1.494× | 1.179× | 132/132 |
| RTX 4070 Ti | 10.771 | 5.352 | 2.013× | 1.224× | 132/132 |
| RTX 4070 Ti SUPER | 10.944 | 5.172 | 2.116× | 1.236× | 132/132 |
| RTX 4090 | 10.984 | 4.244 | 2.588× | 1.286× | 132/132 |
| RTX 5070 Ti | 11.155 | 4.582 | 2.434× | 1.306× | 132/132 |
| RTX 5090 | 11.240 | 3.590 | 3.131× | 1.276× | 132/132 |
| All active | 13.513 | 6.045 | 2.235× | 1.179× | 1188/1188 |
| Active W ≤ 16 | 4.390 | 2.855 | 1.538× | 1.179× | 432/432 |
| Active W ≥ 17 | 25.691 | 9.281 | 2.768× | 1.300× | 756/756 |
| Rejected batch > 1 | 5.431 | 4.921 | 1.104× | 0.673× | 124/216 |
### CW190. Share QK staging across grouped DeltaNet value heads

Prepare two or three value heads in the same block when they share the same Q/K. Load and
normalize the input only once. Assign one gate tile per head, let two warps compute its
products, and write the independent fields directly. The remaining warps publish one Q/K packet
per query head. Keep the existing representation and the single-head route for small grids. The
group must divide the number of value heads per Q/K and the reduced grid must exceed two blocks
per SM. A group of six can use either divisor.

Compare all bytes in both workspaces against the parent before each timed pair. Additional
untimed checks use zero inputs and extreme decay, normalized and raw Q/K, three query heads,
partial chunks and a 2049-token probe. Extend the operator test to multiple bundles within the
same Q/K group. An early design shared the product accumulator too, but serializing the gates
reduced throughput. Another unified kernel regressed controls, so keep the two schedules
separate and extract just their common computations.

Time only prepare_kernel or its grouped replacement against #1944. Generated data, two seeded
sweeps with and without normalization, reversed main length order, A/B/B/A CUDA Graph legs with
median of seven replays each, 24 calls through T128, eight through T1024, three beyond. Primary
Qwen head counts are 16/32 and 16/48. Include 16/16 and transfers with 8 query heads, 8 to 64
value heads, and 17 to 1025 tokens. Show all control timings separately. The exact activation
profile uses a different kernel.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 74.653 | 57.280 | 1.303× | 1.118× | 48/48 |
| RTX 2080 Ti | 40.699 | 27.482 | 1.481× | 1.250× | 54/54 |
| RTX 3090 | 21.875 | 16.821 | 1.300× | 1.002× | 46/48 |
| RTX 4060 Ti | 16.282 | 12.190 | 1.336× | 1.000× | 63/72 |
| RTX 4070 Ti | 13.245 | 10.222 | 1.296× | 0.988× | 54/58 |
| RTX 4070 Ti SUPER | 13.463 | 10.317 | 1.305× | 0.999× | 50/54 |
| RTX 4090 | 12.963 | 10.364 | 1.251× | 0.997× | 35/38 |
| RTX 5070 Ti | 13.069 | 8.546 | 1.529× | 1.015× | 50/54 |
| RTX 5090 | 10.953 | 7.265 | 1.508× | 1.242× | 34/34 |
| All targets | 19.395 | 14.239 | 1.362× | 0.988× | 434/460 |
| Two value heads per block | 19.343 | 15.140 | 1.278× | 0.988× | 124/138 |
| Three value heads per block | 24.611 | 17.674 | 1.393× | 0.997× | 126/138 |
| Other active head counts | 16.256 | 11.563 | 1.406× | 1.054× | 184/184 |
| Single-head controls | 5.381 | 5.376 | 1.001× | 0.957× | 4/836 |
### W3L018. Correct a shared NVFP4 group reciprocal with an FMA residual

Sixteen E2M1 input values divide by the same decoded
E4M3 scale. Share its rounded reciprocal, estimate the
quotient by multiplication, then correct the residual
with two fused multiply-adds. Keep signed underflow
and saturation results outside the decision interval.
No algebraic replacement by an uncorrected reciprocal:
it can change a midpoint code. Preserve the existing
input divisor multiplication and group-scale encoding.
Predict 1.15–1.5× on short and medium A4 packs, less on
bandwidth-bound prompts. Test both SM120a boards, tile
padding, every legal positive scale, every BF16 input
pattern and FP32 neighbors of every E2M1 midpoint with
both signs. Require exact codes, scales and guards and
a group speedup ≥1.05× with no repeated loss over 2%.

The first native tests gave 1.309× and 1.281× on
the 5070 Ti and 5090. Keep the existing common
decoder and packer and limit the change to the dense
activation pack, leaving all other quantizers alone.
Add an independent direct host oracle for every E4M3
scale with positive and negative midpoint inputs and
two adjacent FP32 multipliers. Expand the timing sweep
to the ten registered widths and both TMA layouts.
Include a separate nonfinite and extreme input pass.

The native packer measured 1.295× across 728 active
pairs on 5070 Ti and 5090 (lowest 0.996×) in two ABBA
runs, median of nine CUDA Graph event samples per leg.
All ten widths, all three scale layouts and sixteen
additional extreme-input matrices matched byte for byte
with guards. Each run also checked 8315748 combinations
of scale and value, including 33 FP32 neighbors at each
signed threshold, with no error. The new direct host
oracle and the NVFP4 A4 linear test passed on 5070 Ti.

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

### CW72. Select the GDN destination plane once per projected channel

In the materialized BF16 GDN input path, each channel writes to exactly one of query, key or
value. Move this choice and the column pitch out of the token loop for widths greater than four.
Preserve the width-four unrolled kernel, the shorter dynamic loop and every fused projection. No
snapshots are removed.

Check the complete BF16 query, key, value and state buffers, including untouched slots, with and
without live counts. Cover one, two, four and eight requests, widths 5 to 512, and initial
states disjoint or overlapping snapshot storage. The new public case also exercises width five
with in-place state under the invariant route.

Two CUDA Graph ABBA sweeps per GPU with the second reversing width order. The baseline is
be4cf0f8b. Generated BF16 projections at 8192 and 10240 channels, with 2048 query and 2048 key
rows. Each letter is the median of seven replays after warmup. A graph contains 32 calls below
32 columns, 12 below 256 and four above. The state is reused in timed replays. Correctness is
checked with independent fresh buffers before timing. Speedup is (A1+A2)/(B1+B2) for the
isolated convolution with state publication. Geometric means include both sweeps. Per-board rows
cover active calls. No claim for projection, dependent recurrence, or complete inference.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 13.850 | 12.541 | 1.104× | 1.038× | 145/148 |
| RTX 2080 Ti | 11.656 | 10.689 | 1.090× | 1.009× | 140/148 |
| RTX 3090 | 9.343 | 8.710 | 1.073× | 1.000× | 118/148 |
| RTX 4060 Ti | 7.965 | 7.367 | 1.081× | 0.988× | 110/148 |
| RTX 4070 Ti | 7.070 | 6.549 | 1.080× | 1.005× | 110/148 |
| RTX 4070 Ti SUPER | 7.037 | 6.553 | 1.074× | 1.000× | 107/148 |
| RTX 4090 | 6.972 | 6.461 | 1.079× | 1.014× | 116/148 |
| RTX 5070 Ti | 6.997 | 6.440 | 1.087× | 1.034× | 144/148 |
| RTX 5090 | 6.952 | 6.381 | 1.089× | 1.048× | 147/148 |
| All active | 8.375 | 7.725 | 1.084× | 0.988× | 1137/1332 |
| Active W ≤ 16 | 4.383 | 4.079 | 1.075× | 0.988× | 717/900 |
| Active W ≥ 17 | 32.273 | 29.227 | 1.104× | 1.009× | 420/432 |
### BR01. Equal-count Welford merge in the vision LayerNorm warp

- Regime outside the linear gap map, Qwen vision D=1152 BF16, aligned, 128 threads.
  Each of 32 lanes sees exactly 36 terms. At the five merge levels the two
  child counts are equal, so the ratio is exactly 1/2 and the M2 coefficient
  is exactly half the child count. Remove 5 count shuffles and 10 divisions,
  keep the Welford updates and the original shuffle order. Retain the 18
  packed inputs per lane to avoid the second read when applying scale and bias.
- Frozen 2026-12-27. Expect time ratio 0.75–0.98 for 256–4096 rows, 0.85–1.05
  for 1–8 rows. Long dependency chain of 36 updates may limit the gain.
- Common protocol for BR01–BR08. ABBA vs 7cb3dbc3d, warm graph replays on Ada,
  transfer to the available Ampere, Turing, Volta and Blackwell cards. CUDA 13.2
  or the same available toolkit within each comparison. Test isolated production
  kernel bodies at the launch geometries of their Ops. Each variant keeps only
  with byte agreement, the Op's independent reference and at least 1.05x
  geometric mean throughput in a stated regime with no repeatable regression
  over 2% elsewhere in the changed path. No extrapolation to model speed.
  The arithmetic model uses the 32 lanes of warp.cuh and isa_facts.json
  (27 SM clocks for a dependent shuffle on sm_89) and four schedulers per SM.

### BR02. Collapse the last five shared LayerNorm tree levels into a warp

- Generic affine LayerNorm (Nemotron and other widths off the packed vision path),
  D=1024, 1152 misaligned, 2688, 4608, 1–1024 rows. The 256-lane tree has
  nine synchronizations. Once 32 threads remain, replace the five shared
  levels with a fixed descending shuffle tree, retaining the per-node count
  and Welford ordering. Four CTA barriers leave the tree, no extra storage.
- Frozen 2026-12-27. Expect 0.72–0.97 of baseline with 1–8 rows, 0.70–0.96
  with 256–1024 rows. The per-thread division chain remains at large D.
  Protocol as BR01.

### BR03. RMSNorm fallback with a warp tail

- Unaligned, narrow D=384 or wide D=9600, plus odd D=319, 1–1024 rows.
  A scalar fallback has nine barriers, a sum, then a second pass. Keep the
  same ordered additions and leave only the last five levels to warp zero,
  replacing four barriers with shuffles at the same offsets. No change to
  the architecture-specific fast paths or to PDL.
- Frozen 2026-12-27. Expect 0.65–0.94 for D up to 512 and 0.82–1.01 above
  8192 for 1–1024 rows. Protocol as BR01.

### BR04. Give a warp two full 64-wide text rotations

- Standalone split Qwen text RoPE, D=256 R=64. Each warp has only 16 active
  lanes. Map the two adjacent heads to half-warps. The number of head-loop
  iterations on each CTA becomes ceil((Q+K)/(2*warps)), formerly
  ceil((Q+K)/warps). Keep the coefficient setup, the strided token view
  and the loads of adjacent BF16 pairs. Compare 16+2 and 24+4, 1 or 3 axes.
- Frozen 2026-12-27. Expect 0.56–0.86 at 256–2048 tokens and 0.94–1.04
  at 1–16 where many warps share the fixed coefficient barrier. Protocol as BR01.

### BR05. Linear packed BF16 pairs in the generic RoPE kernel

- Generic text and vision rotations outside the fixed headers at D/R=128/128,
  256/64, 80/80. For aligned even half widths pack adjacent BF16 elements
  per thread. Issue two instead of four loads and stores per two angles.
  Keep exact scalar coefficients, the axes and the fallback for odd or
  unaligned views. The coefficient arithmetic remains one call per angle.
- Frozen 2026-12-27. Expect ratio 0.65–0.95 at R >= 128, 0.85–1.04 for
  narrower widths. T=1–2048, same protocol as BR01.

### BR06. Hide the D128 fused DFlash head read behind the angle barrier

- D128 pair 32+8 or 16+2 and K alone, one or both cache lines per lane
  currently depend on the CTA barrier for the 64 angles and norm weights.
  Read the two independent packed values before that barrier so the 256 B
  per head can overlap the position load and angle range reduction.
  Predicate the idle key lanes, keep every lane at the barrier.
- Frozen 2026-12-27. Expect 0.80–0.96 at T=1–16, 0.88–1.02 at 128–1024.
  Cost two live registers. Protocol as BR01.

### BR07. Broadcast wide RMSNorm through replicated final reductions

- CTA RMSNorm D=5120, 2816, 4096 on aligned rows. Instead of the second
  CTA barrier each of the 8 or 16 warps reads the same 8 or 16 partials.
  Use a width-limited XOR sum producing lane zero's ordered additions in
  every lane, with one shared read per participating lane. Duplicate the
  inverse but remove one barrier, its store and the serialized broadcast.
- Frozen 2026-12-27. Ratio 0.80–0.97 at 1–16 rows, 0.92–1.10 at 256–1024
  due to replication. Protocol as BR01.

### BR08. DFlash split RoPE preloads

- The D128 standalone split kernel at 32+8, 5 or 8 heads per CTA. Each
  thread touches the same two BF16 pairs as in BR06 but there is no norm.
  Stage the pairs from both head halves while the angles are being computed.
  No new memory traffic or new synchronization.
- Frozen 2026-12-27. Expect 0.77–0.95 at T=1–16 and 0.88–1.03 at T=17–400.
  Protocol as BR01.

### BR09. Balanced Welford subtrees on general-width LayerNorm

- BR02 recovered only 1.8–3.5% on average across the nine boards. Warp
  communication was not dominant. For D divisible by 32, after reducing
  the first three levels in shared memory the per-lane count is uniform.
  Five serial Welford merges can use constant 0.5 and count/2. Up to D=8192
  count squared is exact in float. Keep the general ordered tree otherwise.
- Frozen 2026-12-27. Expect time ratio 0.62–0.90 at D=1024, 1152 misaligned,
  2688 and 4608, T=1–1024. Include ragged controls. Protocol as BR01.

### BR10. Preload text rotations in independent half-warps

- BR04 lost 4–8% at T=1 and had uneven medium-token results. Its two-head
  warps had better utilization but could not overlap loads between iterations
  or with angle preparation. A text CTA with W warps and H heads has
  ceil(H/(2W)) pairs of independent loads per lane. Stage up to the maximum
  5 such pairs for the registered shapes in registers before the barrier.
  Use the compile-time block size for the actual launcher at each width.
  Cost additional code and 2–10 registers per lane, same angle count.
- Frozen 2026-12-27. Ratio 0.78–0.96 at T=1–16 and 0.60–0.89 at
  T=128–2048 for text and MRoPE, 8/2, 16/2, 16/4, 24/4 and 32/2.
  Same protocol as BR01.

### BR11. Generic RoPE packing as a launch-time geometry

- BR05 improved R128 by 1.19–1.45x per board but added an alignment branch
  to every head of other calls. Move it to the launcher. Each aligned head
  with rotary width divisible by four from 128 through 256 takes 1 or 2
  iterations of a 32-lane packed loop, rather than 2–4 scalar ones.
  Retain exactly the original scalar kernel for all other calls.
- Frozen 2026-12-27. Ratio 0.6–0.93 for aligned 128 and 256, 0.98–1.02 for
  unaligned or shorter heads. Protocol as BR01.

### BR12. Coalesced loads of the 64 full-head rotation frequencies

- BR06 and BR08 lost on longer calls. DFlash uses 64 different double
  constants, one per thread. A warp load from constant memory splits by
  address into 32 transactions. Replace the lookup with a contiguous
  immutable global table, a 256-byte warp load, eight 32-byte sectors.
  Same row arithmetic, shared staging, FP64 range reduction and split.
- Frozen 2026-12-27. Expect ratio 0.76–0.98 on prefill T >= 128, 0.87–1.05
  at T up to 16. Test both fused RMSNorm + RoPE and split RoPE as BR01.

### BR13. Gated RMSNorm head permutation in the validated row index domain

- Qwen GDN output gate, sigmoid or SiLU with tiled head order. A warp spends
  a 64-bit quotient on every head to find a token under a signed 32-bit
  row count limit. Compute the permutation in unsigned 32-bit, then widen
  once for the physical BF16 offset. The wrapper ensures groups divide
  heads, and both are positive for a permuted call.
- Frozen 2026-12-27. Expect 0.75–0.95 at T=1–16 and 0.84–0.99 for 128+
  tokens, D128 with 32 or 48 heads. Nongrouped output as control.
  Protocol as BR01.

### BR14. Tile the D72 vision heads in units of one packed pair

- A fixed Qwen vision warp activates only 18/32 lanes. A 128-thread CTA
  sweeps 32 heads in eight rounds. Mapping 18 packed pairs per head
  contiguously reduces that to five rounds with 64 inactive lanes at the
  end. Each thread derives the head and position within it with a
  constant divisor. Keep the 2-D coefficient table and view strides.
- Frozen 2026-12-27. Ratio 0.65–0.95 on 16+16 and 16+0 at
  T=128–2048 and 0.77–1.04 at T=1–16. Protocol as BR01.

### BR15. Narrow generic RMSNorm with a register-resident row

- BR03 recovered 5–16% for scalar D<=512 on all nine cards, none on
  average at D=9600. A 256-thread CTA sees at most two values on these
  narrow rows. Hold both values and gains during reduction to eliminate a
  full read of x (2D bytes) and move the gain reads before the merge.
  Keep the original generic kernel on larger dimensions.
- Frozen 2026-12-27. Ratio 0.64–0.90 on odd and non-warp widths up to
  512, 0.98–1.02 above. Compare all epilogues as BR01.

### BR16. Require complete warp turns for packed generic RoPE

- BR11 lost 2.7% and 2.9% of throughput on the Turing holdout D256,
  R192, seven heads, 512 tokens. Three scalar warp turns there turn
  into two packed turns with half the lanes inactive in the second.
  Reject that unrestricted change, including the wins on other partial
  widths. Pack only rotations where each warp turn handles 32 pairs
  of adjacent elements and replaces two full scalar turns. This requires
  a rotary dimension divisible by 128, irrespective of board, model,
  tokens, scaling and head count.
- Frozen 2026-12-27. Expect time ratio 0.6–0.95 at R128 or R256,
  0.98–1.02 otherwise. Test both 1-D and 2-D heads, 1–2048 tokens,
  odd and even numbers of heads, explicitly scaled frequency inputs,
  unaligned views and partial-width controls. Protocol as BR01.

### BR17. Separate the generic text and 2-D domains

- BR16 produced a repeatable Turing miss for D256 two-axis rotation,
  16+4 heads, 512 tokens. The 2-D kernel has a distinct coefficient
  calculation with pair/quarter and pair%quarter. Neither registered
  vision width (64 and 72) has a complete packed turn. Reject BR16
  across domains, keep 2-D generic on its scalar implementation and
  retest the one-axis text path including explicit frequency tables.
- Frozen 2026-12-27. Expect time ratio 0.6–0.95 for packed text with
  two complete scalar turns per packed warp, 0.98–1.02 in all generic
  2-D controls and partial text rotations. Protocol as BR01.

### BR01–BR17 results, 2026-12-27

**Method.** The original side uses the sources of `7cb3dbc3d`. Its five
affected production files match `be4cf0f8b`. CUDA launchers on both sides
were compiled in separate translation units in one executable with the
same toolkit on each board, `-O3 -std=c++20`, one native SM target.
Each of A B B A measures the median of ten event timings of 32 calls in
a CUDA graph (8 calls at three million elements or more). One warm replay
precedes each timing. Input for in-place rotations resets before the warm
replay. Repeated rotations create a hot-buffer microbenchmark. Per-cell
speedup is (A1+A2)/(B1+B2), summarized by unweighted geometric means.
This describes isolated kernels. It does not measure a model or the
frequency with which fused graphs still use these standalone kernels.

**Correctness.** One baseline and one candidate launch before timing
compared every BF16 output bit. Zero differences across 4,266 runs
(474 per GPU). An independent FP64 reference sampled up to 16 evenly
spaced rows, including all heads. The largest relative L2 error was 0.0019493.
The device tests also check the public Ops against independent references,
including strided/padded storage, unrotated tails and guard regions.
The earlier trials are separate experiments, excluded from these totals.

**Coverage.** Remove seven fixed text cases also generated by the generic
sweep and two repeated generic cases per board. Of 465 distinct fixtures,
357 exercise a changed kernel and 108 exercise an unchanged route. Each
fixture has nine board results. 3,021 of 3,213 changed cells reach 1.05x.
The changed cells average 1.261x, the worst is 0.990x.
The 972 controls average 1.000x (minimum 0.950x).
Shapes absent from the second trial account for 1,233 changed
cells, averaging 1.255x. They were used to check and revise the
dispatch, so they are not an untouched validation set.

| Change | 2080 Ti | 3090 | 4060 Ti | 4070 Ti | 4070 Ti S | 4090 | 5070 Ti | 5090 | GV100 | All | Minimum | ≥1.05x |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BR01 | 1.262 | 1.197 | 1.230 | 1.180 | 1.171 | 1.175 | 1.166 | 1.130 | 1.220 | 1.192 | 1.113 | 45/45 |
| BR09 | 1.113 | 1.104 | 1.105 | 1.101 | 1.098 | 1.092 | 1.089 | 1.084 | 1.111 | 1.099 | 0.990 | 217/396 |
| BR10 | 1.333 | 1.241 | 1.254 | 1.240 | 1.236 | 1.218 | 1.291 | 1.289 | 1.236 | 1.259 | 1.000 | 1164/1170 |
| BR14 | 1.213 | 1.201 | 1.181 | 1.196 | 1.195 | 1.212 | 1.181 | 1.183 | 1.215 | 1.197 | 1.060 | 126/126 |
| BR15 | 1.258 | 1.258 | 1.299 | 1.290 | 1.263 | 1.217 | 1.385 | 1.340 | 1.207 | 1.278 | 1.055 | 1008/1008 |
| BR17 | 1.199 | 1.295 | 1.608 | 1.499 | 1.515 | 1.405 | 1.501 | 1.424 | 1.292 | 1.410 | 1.012 | 461/468 |

Examples, microseconds per launch, original → candidate.

| Kernel and workload | GV100 | RTX 3090 | RTX 5090 |
|---|---:|---:|---:|
| Vision LayerNorm D1152, 256 rows | 13.128 → 10.304 | 8.704 → 7.456 | 7.296 → 6.526 |
| LayerNorm D2688, 256 rows | 9.304 → 8.384 | 6.688 → 6.112 | 5.879 → 5.438 |
| MRoPE D256 R64, 24+4, T128 | 3.520 → 2.752 | 2.368 → 1.760 | 1.984 → 1.280 |
| Vision RoPE D72, 16+16, T128 | 4.640 → 3.600 | 3.088 → 2.528 | 2.624 → 2.048 |
| Gated RMSNorm D384, 256 rows | 3.712 → 3.520 | 3.024 → 2.568 | 2.295 → 2.038 |
| Generic 1-D R128, 16+4, T128 | 4.872 → 3.936 | 3.488 → 2.688 | 3.264 → 2.432 |
| Scaled D256 R128, 7+2, T128 | 3.680 → 3.136 | 2.624 → 2.160 | 2.368 → 1.920 |

**Decisions.** Six kernel changes remain. The BR labels include unsuccessful
experiments and alternatives to the same change.

- BR01 retained the aligned D1152 warp, tested with 1–4096 rows.
  BR02 alone gave 1.018–1.035x per board, below the prediction. BR09
  reached 1.150x for equal-count general widths through D8192.
  Other rows averaged only 1.016x, below target in isolation.
  They share the shortened shuffle tail and retain the actual counts.
- BR03 gave 1.054–1.158x per board on narrow scalar rows but roughly
  1.01x above D8192. BR15 retained only the narrow register-resident
  path, covering plain, offset, sigmoid and SiLU, 1–1024 rows.
  BR07 wide replicated reductions lost up to 10% at large row counts.
- BR04 half-warps without preloads lost up to 9% at short T. BR10
  preloads reached 1.280x on pairs (8+2, 16+2, 16+4, 24+4,
  32+2), 1.218x on single inputs (4, 16, 24 heads), 1-D and
  three axes, T1–2048. Leave single inputs with two heads on the
  original kernel after a preliminary trial lost up to 4.8% there.
- BR14 missed its long-sequence prediction, down to 0.955x at T≥256.
  Retain the short-grid implementation through T128, including held-back
  T64, 96 and 127 and the T129 fallback check. This cutoff is empirical.
- BR05 runtime packing lost up to 11% on misaligned rows. BR11 moved
  dispatch to the host but failed on partial turns. BR16 lost repeatedly
  on synthetic 2-D R256 at T512 on 2080 Ti (0.968x, 0.964x, 0.964x).
  BR17 covers aligned one-axis R128/R256 text, 1.404x unscaled and
  1.417x scaled, T1–2048. Generic 2-D, partial and unaligned
  controls stay scalar. Fixed 2-D D72 uses BR14 where applicable.
- BR06 and BR08 preloads lost up to 10% and 13%. BR12 occasionally
  lost 4.9%, despite good average gains. Retain the existing DFlash
  code. BR13 improved grouped output by 1.045–1.070x per board but
  cost up to 4.5% in regular order. No change to either warp route.
- Benchmark correction. A preliminary combined translation unit put
  the two identical text frequency tables at 0x200 and 0x4c8 on sm89.
  Identical two-head SASS with identical launch dimensions measured
  0.932x across the boards. Separate translation units restored 0x200
  on both sides, matching the production object. The unchanged two-head
  cases then averaged 0.999x. The table uses separate units only. The first two
  exploratory rounds also shared a translation unit, so their small
  differences, especially fixed-frequency RoPE, remain provisional.

### CW18. Count selected positions and boundary ties in a single scan

Frozen 2026-12-27. The key set needs the number of earlier above-threshold and equal keys, both
bounded by 1024 per tile. Pack two counts into one scan, compute taken ties by clamping their
prefix. Remove three block barriers per tile. Expect 0.6–0.93 times CW17 on long contexts.
Require exact results and a geometric speedup of at least 1.05× on two or more generations with
no repeated regression over 2%.

Stacked on CW17. The high field counts scores above the threshold and the low field counts ties.
Each count is bounded by the 1024 entries of a tile. Clamp only the tie prefix to the remaining
quota. This keeps the first matching positions and ascending output order even across tiles.
Grouping updates to the first histogram digit was tested separately and regressed by up to 39%,
so that change is excluded.

Mistral 5 sparse attention. Synthetic CUDA graph ABBA against CW17 with two sweeps in reverse
suite order on nine GPUs. Each letter is the median of seven replays after warmup. Speedup is
(A1+A2)/(B1+B2) for the isolated kernel, excluding host overhead. Per-board rows cover active
calls. Geometric means include both sweeps. Minimum ratios are single comparisons. Tested
lengths 63–131073, 1 and 32 columns, K64 and K2048. Replays use 128 launches at length 63, 24
through 8192, six above. All counts and positions agree with the host stable sort, including
padding. Length 63 is the keep-all control.

The combined sparse attention build passed the extended ninferno_dsa_test on nine GPUs. The
operation tests include BF16 and one-byte KV, random scores, and the lowest tied positions over
five tiles. No end-to-end inference measurements.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 27.680 | 24.381 | 1.135× | 1.056× | 88/88 |
| RTX 2080 Ti | 21.402 | 18.179 | 1.177× | 1.070× | 88/88 |
| RTX 3090 | 17.743 | 14.471 | 1.226× | 1.103× | 88/88 |
| RTX 4060 Ti | 12.766 | 10.450 | 1.222× | 1.098× | 88/88 |
| RTX 4070 Ti | 12.904 | 10.565 | 1.221× | 1.096× | 88/88 |
| RTX 4070 Ti SUPER | 12.923 | 10.583 | 1.221× | 1.095× | 88/88 |
| RTX 4090 | 13.143 | 10.795 | 1.218× | 1.097× | 88/88 |
| RTX 5070 Ti | 11.030 | 8.765 | 1.258× | 1.083× | 88/88 |
| RTX 5090 | 10.998 | 8.744 | 1.258× | 1.081× | 88/88 |
| Active | 14.876 | 12.247 | 1.215× | 1.056× | 792/792 |
| Control | 0.888 | 0.886 | 1.002× | 0.986× | 0/72 |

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

### CW17. Locate the sparse attention radix cutoff in one warp

Frozen 2026-12-27. Replace each of four serial searches over 256 histogram bins by one warp,
eight reverse-order bins per lane and five shuffle stages. Expect 0.2–0.8 times the old
duration, strongest on short selections. Require exact results and a geometric speedup of at
least 1.05× on two or more generations with no repeated regression over 2%.

The first warp computes an inclusive scan of 32 descending groups of eight bins and locates the
rank in the unique covering group. The warp synchronizes before its winning lane updates the
shared rank. Keep the four bytes and the tie convention. Check all-equal, repeated, random and
concentrated scores, signed zeros and incomplete tiles. Some very long rows on older boards
improve by less than 5%.

Mistral 5 sparse attention. Synthetic CUDA graph ABBA against be4cf0f8b with two sweeps in
reverse suite order on nine GPUs. Each letter is the median of seven replays after warmup.
Speedup is (A1+A2)/(B1+B2) for the isolated kernel, excluding host overhead. Per-board rows
cover active calls. Geometric means include both sweeps. Minimum ratios are single comparisons.
Tested lengths 63–131073, 1 and 32 columns, K64 and K2048. Replays use 128 launches at length
63, 24 through 8192, six above. All counts and positions agree with the host stable sort,
including padding. Length 63 is the keep-all control.

The combined sparse attention build passed the extended ninferno_dsa_test on nine GPUs. The
operation tests include BF16 and one-byte KV, random scores, and the lowest tied positions over
five tiles. No end-to-end inference measurements.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 54.837 | 27.676 | 1.981× | 1.039× | 86/88 |
| RTX 2080 Ti | 41.164 | 21.404 | 1.923× | 1.004× | 78/88 |
| RTX 3090 | 37.973 | 17.744 | 2.140× | 1.033× | 86/88 |
| RTX 4060 Ti | 27.360 | 12.767 | 2.143× | 1.033× | 86/88 |
| RTX 4070 Ti | 27.663 | 12.901 | 2.144× | 1.035× | 86/88 |
| RTX 4070 Ti SUPER | 27.678 | 12.926 | 2.141× | 1.034× | 86/88 |
| RTX 4090 | 27.940 | 13.142 | 2.126× | 1.033× | 85/88 |
| RTX 5070 Ti | 25.916 | 11.033 | 2.349× | 1.037× | 86/88 |
| RTX 5090 | 25.847 | 10.997 | 2.350× | 1.036× | 86/88 |
| Active | 31.837 | 14.876 | 2.140× | 1.004× | 765/792 |
| Control | 0.888 | 0.887 | 1.001× | 0.990× | 0/72 |
### CW67. Commit QSA tail keys with one warp per retained rank

Move a final pool of up to four contiguous 128-element BF16 keys with four independent warps.
Only the warp for the pool head can write its position. The host checks both pointers for every
layer while assembling the argument list. Keep the scalar launch if any pointer lacks 8-byte
alignment. No added allocation or synchronization.

The first prototype checked alignment inside the kernel and slowed single commits. Checking the
count early also penalized active calls. The final version rejects inactive ranks with a
warp-uniform guard, including the empty prefix. Timings cover 1, 8 or 16 layers, batch sizes 1,
8 or 32, 1 to 128 tokens and all four starting offsets. Check the full destination, including
untouched bytes, reversed table rows and one or three position axes. Aligned active, zero commit
and unaligned fallback cases are reported separately. Each replay uses 32 calls. No charge for
constructing the host argument list.

Synthetic CUDA graph ABBA against be4cf0f8b. Each letter is the median of seven replays after
warmup. Two runs reverse the width sweep. Speedup is (A1+A2)/(B1+B2) for the isolated kernel,
excluding host overhead. Per-board rows cover active calls. Geometric means include both sweeps
and the minimum uses individual ABBA comparisons.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 2.156 | 1.828 | 1.179× | 1.018× | 465/576 |
| RTX 2080 Ti | 1.629 | 1.336 | 1.219× | 1.027× | 499/576 |
| RTX 3090 | 1.683 | 1.365 | 1.234× | 1.044× | 551/576 |
| RTX 4060 Ti | 1.327 | 1.099 | 1.207× | 1.031× | 529/576 |
| RTX 4070 Ti | 1.303 | 1.062 | 1.226× | 1.029× | 554/576 |
| RTX 4070 Ti SUPER | 1.358 | 1.114 | 1.220× | 1.031× | 536/576 |
| RTX 4090 | 1.416 | 1.178 | 1.202× | 1.021× | 533/576 |
| RTX 5070 Ti | 1.327 | 1.047 | 1.268× | 0.999× | 566/576 |
| RTX 5090 | 1.421 | 1.099 | 1.293× | 1.019× | 560/576 |
| Active | 1.494 | 1.217 | 1.227× | 0.999× | 4793/5184 |
| Fallback | 1.481 | 1.481 | 1.000× | 0.971× | 0/810 |
| Zero | 0.898 | 0.866 | 1.037× | 0.980× | 149/810 |
| Active T1 | 1.212 | 1.137 | 1.066× | 0.999× | 446/648 |
### WL86–112, 121, 126. Q8 prefetch for an underfilled R32 T64 grid

- Gap. One block per SM or less leaves no second block to hide an
  operand-copy stall. The Q8 R32 T64 K64 MMA reads codes through one
  shared plane, synchronizes, converts them and synchronizes again.
  Its 128 threads have exactly two independent eight-code chunks each.
- Frozen on be4cf0f8b. Require bit agreement, >=1.05x aggregate with
  no repeatable losses over 2% on eligible calls. Preserve the FP16
  scale and BF16 multiplication operands. Only the standalone R32 T64
  registered launcher is in scope. Measure selected launcher calls,
  without assuming they win policy selection.
- WL86–88. A byte XOR 128 in byte one of 0x47000000 adds that integer
  to FP32 32768. Subtract 32896 exactly before the scale multiply.
  This, a fused bias and a half2 alternative each stayed below 1.02x
  locally. Do not fold the scale into the subtraction, which would
  change signed zeros.
- WL89–98. Prefetch raw codes directly into registers and let two
  decoded weight tiles share the activation pipeline's single CTA
  barrier. Predicated loads lost on short grids, while whole compact
  tiles gained up to 1.3x. A single 16-byte load per lane reduced
  independence. Two 8-byte loads and a 4-scale cache per row gave
  1.142x locally but fell to 0.828x on large streaming projections.
  Reject an exploratory eight-tile shuffle whose final read assumed
  512-aligned K. The retained load requires two whole K64 steps.
- WL99–102. Require full output rows and unpadded K divisible by 256.
  Keep activation tail predication. The first one-CTA-per-SM screen
  averaged 1.187x. Extending to the launch-bound minimum of three
  CTAs per SM fell to 0.859x on Blackwell. Keep the smaller grid.
- WL103–112. Factoring out the register code cut the local win to
  1.092x. The compiler scheduled conversion ahead of current fragment
  loads. Changing address arithmetic, load order and warp fences did
  little. A single-step loop restored overlap (1.266x).
- WL121/126. The final screen lost repeatedly at six Volta cells
  (minimum 0.971x). Keep its FP32 emulation unchanged. The Turing
  results favor the new single-step loop despite having no BF16 MMA,
  so gate on tensor MMA. Predict 1.13–1.37x for native BF16.
- Results. Synthetic weights repeated or cycling at least 128 MiB.
  Two runs of ABBA CUDA graphs, each letter the median of ten warmed
  replays. Geometric mean of per-run ratios. The eight tensor-core
  boards gave 1.2816x over 802 cases (1.2586x reused, 1.3050x
  cycling). 801 reached 1.05x, minimum 1.0464x. Coverage varies with
  SM count. N1024, K4096–16384, T17–320, plus wider projections
  through N5376 where the grid and registered schedule allow it.

  | GPU | Cases | Reused | Cycling | K8192 N1024 T64 cycling, us |
  | --- | ---: | ---: | ---: | ---: |
  | 2080 Ti | 90 | 1.5928 | 1.5949 | 574.23 to 338.94 |
  | 3090 | 90 | 1.3623 | 1.3878 | 111.09 to 79.26 |
  | 4060 Ti | 50 | 1.2618 | 1.2694 | 88.66 to 67.13 |
  | 4070 Ti | 50 | 1.2376 | 1.2935 | 88.41 to 67.20 |
  | 4070 Ti Super | 90 | 1.2741 | 1.3423 | 86.31 to 62.71 |
  | 4090 | 152 | 1.2546 | 1.3775 | 86.54 to 62.53 |
  | 5070 Ti | 90 | 1.1315 | 1.1750 | 74.90 to 63.23 |
  | 5090 | 190 | 1.1411 | 1.1558 | 81.53 to 69.94 |

- The 94 transfer cases at K6144 averaged 1.2787x, minimum 1.1167x.
  72 larger-grid controls averaged 0.9997x. K4096 T192 reused on
  2080 Ti gave 0.9763x in two passes. A second compilation with orders reversed
  as well still gave 0.980x on this control despite identical
  cuobjdump instruction streams for both kernels. Across its 48
  controls the retest averaged 0.9968x. The 32 active retests averaged
  1.5858x with minimum 1.3564x. Treat small control differences as
  unresolved. Do not infer a production speedup for those calls.
- Per-case output bytes and guard matched. The public Gemma 4 Q8
  suite passed on SM89 including full FP64 comparisons and graph
  replay around T64. A T17/64 probe passed memcheck, racecheck and
  synccheck. At T64 K4096 reused, Nsight Compute reported 23,040
  to 24,576 bytes static shared memory, 7.92% to 5.40% barrier
  stalls and 53.50 to 39.94 us. It issued slightly more instructions
  (2.49M to 2.53M).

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

### AT. Streaming QSA top-512, coalesced threshold pass

- Regime: Qwen4 index selection (the prefill gap map has no MoE law); see
  [the QSA measurements](qwen4-qsa.md#6-ops-and-budgets) for the island, not a model time. At 24K the
  indexer already took 7.2 ms/layer on a 4070 Ti. Above 65,539 visible tokens the scores no
  longer fit in 16 registers/thread in the 1024-thread select CTA. W=2048, N=131072 and
  262144, plus W=4 and N=32768 controls. No benchmark mix weight known.
- Law: the last two passes of the streaming case count equal keys then set bits in rank order
  even for a unique threshold. At 32K/64K pools, consecutive lanes read 128/256 B apart.
  A warp load takes 32 sectors instead of four (32 B sectors, gpu_facts / isa_facts). For
  2048 rows at 128K, ~4 GiB sector requests plus ~768 MiB from the three histograms vs
  1 GiB for four coalesced passes. Not all these bytes reach DRAM. At 1,792/896/936 GB/s
  (5090/5070 Ti/3090) four full reads cost at least 0.60/1.20/1.15 ms if cold. Score
  arithmetic (34 G FFMA), atomics and launch latency stay. No generic GEMM snapshot covers
  this selector. Predict the combined score + selection, not a 4.75x kernel speedup.
- Variant: when all threshold ties are wanted, take the threshold in pool stripes in parallel.
  Resolve a cut through a tie in pool order. No change to keys, mask layout, scratch or routes.
- Frozen 2026-12-27: at 128K predict combined select 1.1–3.8 / 2.4–8 / 3–10 ms respectively,
  twice these at 256K, 10–40% less time. Prototype: ninferno_qwen4_qsa_test --bench
  131072 2048 int8 0.1 fast 16, likewise at 262144, ABBA. Accept at least 5% less select
  time, exact bitmap vs oracle (including zero ties, repeated keys, tails), <=2% regression
  in unchanged paths. Require >=5% higher prompt speed in the targeted real serving run for a
  standalone product win. Otherwise report only the measured component or discard.
- **Method.** RTX cards, Release, CUDA 13.4, ABBA vs `be4cf0f8b`. Each time is the mean
  of two runs per build. CUDA graph with 40 iterations and 128 MiB of writes before
  each timed call. The fixture uses synthetic scores. The serving check uses real weights.
- **A/B.** In us, standalone threshold kernel at 128K and 256K (512 rows),
  followed by the full score and selection at both lengths (2048 rows), INT8 fixture.
  `--bench-mask` times the second graph node alone only for one score tile, with
  the score buffer already populated. Timings for the full selection include all tiles.

| Card | 128K select | 256K select | 128K full | 256K full |
|---|---:|---:|---:|---:|
| 3090 | 883.5 → 373.5 | 2213.3 → 717.3 | 8177.1 → 6580.5 | 18635.0 → 13046.6 |
| 5070 Ti | 695.4 → 243.5 | 1388.2 → 446.9 | 6565.6 → 4849.9 | 13505.4 → 9796.5 |
| 5090 | 375.4 → 123.8 | 739.6 → 247.0 | 3174.5 → 2220.6 | 6557.7 → 4620.2 |

- **Decision.** Retain for review with the control miss below. At W=4 and 128K the threshold kernel took 64.0 → 33.6,
  51.1 → 30.7 and 51.4 → 30.7 us respectively. The 32K controls at W=512 were
  58.1 → 57.5, 43.9 → 44.6 and 24.4 → 24.5 us. Nsight Compute on a 3090
  selection tile saw 63 registers in both builds, 71.9 → 42.2 warp cycles per issue
  and 64.5 → 28.8% L2 throughput. The higher effective DRAM utilization after
  coalescing explains why sector counts alone do not predict the ratio.
  The bitmap tests compare with an independent ranking of the scored keys.

A separate 3090 control at W=512 and 256K measured the unchanged INT8 attention
*after* selection at 678.4 → 716.2 us. The second candidate sample was 737.3 us.
This control exceeded the 2% bound in that run.

A 3090 follow-up sample also flagged software thermal slowdown at 52 C in the
combined 2048-row run. No sampled hardware slowdown.

The follow-up on 3090 used fresh builds and ABBA then BAAB, with four runs per
build. At W=512 and 256K, selection alone took 2209.19 → 714.37 us and score plus
selection took 4668.83 → 3226.78 us. The 32K selector control was 57.67 → 57.67 us.
The INT8 masked operation after repeated selection again exceeded the 2% noise
budget at 256K (673.63 → 700.58 us). The original control remains a miss.

Two further ABBA probes in a lab copy of the test used identical inputs and
the same binaries apart from index.cu. For the first, run selection once,
synchronize, read back the mask and replay only masked attention (12 sets of
40 replays per process). Mask and output checksums matched, 697.52 → 699.52 us
(+0.29%). One software thermal flag at 52 C. For the second, capture score,
selection and masked attention in one graph, six sets of 40 replays per
process. Same checksums, 5394.20 → 3965.74 us (1.36x). The original difference
depends on benchmark order. The specific hardware cause has not been isolated.
### CW48. Publish split QSA weights and denominator terms together

At most 32 live splits need only the maximum of the first warp. Above that bound publish eight
independent maxima and let the warps finish the maximum locally. Stage each weight and its
denominator term under the same barrier. Keep the original accumulation order for numerator and
denominator. Applies only to the separate merge after split attention.

Check the complete BF16 output. Generated partials for 16 and 24 heads, 2 to 256 split capacity,
live and inactive rows, optional gates, widths 1 to 16 and batches up to 16. Include untimed
empty unions, zero denominators and NaN partials. Use 32 calls per graph through 4096 allocated
head splits, eight above. Splitting features into duplicate CTAs hurt many configurations and is
excluded.

Synthetic CUDA graph ABBA against be4cf0f8b. Each letter is the median of seven replays after
warmup. Two runs reverse the width or capacity sweep. Speedup is (A1+A2)/(B1+B2) for the
isolated kernel, excluding host overhead. Geometric means include both sweeps and the minimum
uses individual ABBA comparisons. No throughput claim for a whole model.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 7.842 | 6.608 | 1.187× | 0.981× | 219/308 |
| RTX 2080 Ti | 5.267 | 5.003 | 1.053× | 1.016× | 166/308 |
| RTX 3090 | 4.637 | 4.354 | 1.065× | 1.016× | 199/308 |
| RTX 4060 Ti | 4.149 | 3.867 | 1.073× | 1.017× | 223/308 |
| RTX 4070 Ti | 3.477 | 3.245 | 1.072× | 1.007× | 207/308 |
| RTX 4070 Ti SUPER | 3.447 | 3.239 | 1.064× | 1.018× | 202/308 |
| RTX 4090 | 3.126 | 2.950 | 1.060× | 1.021× | 195/308 |
| RTX 5070 Ti | 3.427 | 3.191 | 1.074× | 1.000× | 278/308 |
| RTX 5090 | 3.189 | 2.992 | 1.066× | 0.999× | 267/308 |
| Capacity over 32 | 5.685 | 5.169 | 1.100× | 0.999× | 780/900 |
| Capacity up to 32 | 3.500 | 3.276 | 1.068× | 0.981× | 1176/1872 |
| All | 4.097 | 3.799 | 1.079× | 0.981× | 1956/2772 |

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

### CW16. Merge sparse attention splits independently for each head

Frozen 2026-12-27. A single block serially merges all H heads of a column, doing H passes
through its splits. Assign one block to each head. Count the same bytes and arithmetic, H times
more independent blocks. Expect 0.1–0.65 times the merge duration for H4–16, test H1 controls
too. Require exact results and a geometric speedup of at least 1.05× on two or more generations
with no repeated regression over 2%.

The first version slowed single-head merges by up to 27%. The final schedule keeps the previous
loop at H1 and parallelizes only independent heads. Unrolling a fixed 16 splits on top of this
change also regressed on several devices and is excluded. Cases cover 1–16 heads, 1–48 columns,
2–16 splits, empty splits and completely empty heads. All BF16 bytes matched the original. A
replay contained 48 calls for T up to 16 or 16 calls for larger T.

Mistral 5 sparse attention. Synthetic CUDA graph ABBA against be4cf0f8b with two sweeps in
reverse suite order on nine GPUs. Each letter is the median of seven replays after warmup.
Speedup is (A1+A2)/(B1+B2) for the isolated kernel, excluding host overhead. Per-board rows
cover active calls. Geometric means include both sweeps. Minimum ratios are single comparisons.

The combined sparse attention build passed the extended ninferno_dsa_test on nine GPUs. The
operation tests include BF16 and one-byte KV, random scores, and the lowest tied positions over
five tiles. No end-to-end inference measurements.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 13.383 | 3.759 | 3.561× | 1.091× | 210/210 |
| RTX 2080 Ti | 8.424 | 3.041 | 2.770× | 1.092× | 210/210 |
| RTX 3090 | 8.417 | 2.827 | 2.978× | 1.084× | 210/210 |
| RTX 4060 Ti | 6.301 | 2.523 | 2.498× | 1.059× | 210/210 |
| RTX 4070 Ti | 6.308 | 2.224 | 2.837× | 1.048× | 209/210 |
| RTX 4070 Ti SUPER | 6.498 | 2.238 | 2.904× | 1.038× | 209/210 |
| RTX 4090 | 6.547 | 2.127 | 3.079× | 1.080× | 210/210 |
| RTX 5070 Ti | 6.294 | 1.954 | 3.220× | 1.160× | 210/210 |
| RTX 5090 | 6.478 | 1.858 | 3.486× | 1.162× | 210/210 |
| Active | 7.386 | 2.446 | 3.020× | 1.038× | 1888/1890 |
| Control | 2.193 | 2.191 | 1.001× | 0.973× | 0/270 |
### CW47. Rotate quantized QSA queries in warp registers

One warp transforms a 256-element BF16 query. XOR shuffles exchange the first five Hadamard
butterfly stages. The last three operate on each lane’s eight registers. Keep the signs, FP32
evaluation order, exact 1/16 scale and final BF16 rounding. Applies to rotated FP8 and INT8 key
paths only. BF16 cache dispatch and other RoPE kernels are unchanged.

Check every output byte, with aligned and one-element-offset buffers, 16 and 24 heads, widths 1
to 2048 and batches 1 to 32. Additional untimed zero and arbitrary BF16 patterns. Use 64 calls
per graph through 262144 elements, 16 through 1048576 and six above. Long widths stress the
kernel in isolation. Some attention dispatches bypass this rotation, including the dedicated
INT8 row route.

Synthetic CUDA graph ABBA against be4cf0f8b. Each letter is the median of seven replays after
warmup. Two runs reverse the width or capacity sweep. Speedup is (A1+A2)/(B1+B2) for the
isolated kernel, excluding host overhead. Geometric means include both sweeps and the minimum
uses individual ABBA comparisons. No throughput claim for a whole model.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 7.163 | 4.648 | 1.541× | 1.206× | 136/136 |
| RTX 2080 Ti | 8.689 | 3.935 | 2.208× | 1.209× | 136/136 |
| RTX 3090 | 6.548 | 3.066 | 2.136× | 1.305× | 136/136 |
| RTX 4060 Ti | 8.161 | 3.162 | 2.581× | 1.279× | 136/136 |
| RTX 4070 Ti | 5.660 | 2.403 | 2.355× | 1.273× | 136/136 |
| RTX 4070 Ti SUPER | 5.501 | 2.453 | 2.242× | 1.279× | 136/136 |
| RTX 4090 | 4.016 | 2.307 | 1.741× | 1.217× | 136/136 |
| RTX 5070 Ti | 4.389 | 2.053 | 2.138× | 1.139× | 136/136 |
| RTX 5090 | 2.756 | 1.768 | 1.559× | 1.110× | 136/136 |
| At most 16 rows | 1.545 | 1.130 | 1.368× | 1.110× | 432/432 |
| Over 16 rows | 11.162 | 4.447 | 2.510× | 1.218× | 792/792 |
| All | 5.554 | 2.742 | 2.026× | 1.110× | 1224/1224 |
### W3L024. Widen NVFP4 tiles by aligned vector instead of pair

In the A16 shared-memory MMA, one thread currently
reads one code byte and one E4M3 scale to produce a
32-bit shared store. The XOR swizzle preserves each
group of eight BF16 elements. Assign one such group
per thread, consume the aligned four-byte code word
and one scale, and store the vector in one transaction.
Two-code and full-scale chunks are controls. Each
64-column row strip occupies exactly eight threads.
Keep packed storage, MMA order, widening primitives,
the row policy and the epilogue. Predict 1.10–1.35×
in the shared stage on native FP4 hardware. Require
whole-kernel speed ≥1.05× on a group, no repeated
loss over 2%, and exact bytes with tail guards.

Pilot: packing two, four or eight adjacent code bytes
accelerated the balanced schedules. All three lost time
on the six-warp CTA where 512 scale groups do not
divide evenly among 192 threads. Keep pair ownership
if there is a partial round of G16 groups. On balanced
tiles use one whole G16 scale per thread, with two
eight-element writes, preserving the original swizzle.
Verify all dense schedule shapes and the residual and
segmented outputs before accepting.

Decision: retain complete-scale ownership on balanced
tiles. For all five dense schedules, both residual
geometries and both segmented stores, 176 active
GPU/shape/layout pairs on SM120a averaged 1.104×.
The 5070 Ti averaged 1.116× and 5090 averaged 1.093×.
Worst 0.983×. The 24 incomplete-round controls averaged
1.000×. Two ABBA runs of nine warmed graph medians
per leg, CUDA 13.4, finite synthetic values and full
output/guard byte checks. The public NVFP4 A16 linear
test passed on 5070 Ti with the five dense shape objects
rebuilt. The A4 and generic routes are unaffected.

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

### CW45. Overlap QSA phase reduction with query and pooled key normalization

Use the first warp to calculate the FP64 phase while the other warps normalize the head or
pooled key. Publish just the upper 32 rotated values in shared memory and write the final 64
values directly. Four independent scratch slots per head eliminate the barrier before reuse. No
change to weight precision, order of the four sums or cache layout. Count this as one combined
change for both paths.

The one-warp-per-head prototype lost throughput on long calls. In a second attempt the compiler
contracted the other term of the upper rotation. That attempt failed the byte comparison. The
explicit FP32 FMA fixes its order to match the original compiled path. The earlier attempts are
excluded. Both the entire FP32 query buffer and the entire paged BF16 cache, including padding,
must match. Generated data includes zeros and arbitrary BF16 patterns as untimed checks. Timing
covers one and three position planes near one million, reversed page mappings, partial tails,
offset starts, key-only calls, ragged batches and widths 1 to 4096. Use 48 calls per graph for
up to 512 rows and 12 above.

Synthetic CUDA graph ABBA against be4cf0f8b. Each letter is the median of seven replays after
warmup. Two runs reverse the width or capacity sweep. Speedup is (A1+A2)/(B1+B2) for the
isolated kernel, excluding host overhead. Geometric means include both sweeps and the minimum
uses individual ABBA comparisons. No throughput claim for a whole model.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 4.081 | 3.831 | 1.065× | 0.971× | 156/212 |
| RTX 2080 Ti | 3.762 | 3.512 | 1.071× | 0.969× | 182/212 |
| RTX 3090 | 3.308 | 3.005 | 1.101× | 1.000× | 180/212 |
| RTX 4060 Ti | 2.868 | 2.592 | 1.106× | 0.999× | 192/212 |
| RTX 4070 Ti | 2.536 | 2.294 | 1.105× | 1.000× | 192/212 |
| RTX 4070 Ti SUPER | 2.568 | 2.319 | 1.107× | 1.000× | 192/212 |
| RTX 4090 | 2.411 | 2.197 | 1.097× | 1.000× | 191/212 |
| RTX 5070 Ti | 2.397 | 2.102 | 1.140× | 0.962× | 191/212 |
| RTX 5090 | 2.219 | 1.956 | 1.135× | 0.986× | 186/212 |
| Keys only | 2.386 | 2.153 | 1.108× | 0.962× | 846/900 |
| With queries | 3.327 | 3.029 | 1.098× | 0.969× | 816/1008 |
| All | 2.844 | 2.578 | 1.103× | 0.962× | 1662/1908 |
### W3L025. Flatten the NVFP4 sliced-K tile loader

The 16-row, 64K-per-warp tile contains exactly one
16-byte weight copy per CTA thread and one four-byte
scale copy per two threads. Today each warp loops
over rows and only the first 4–16 lanes issue the
weight copies. Give each lane its own complete copy
and half the lanes the scale task. Test row-major
and scale-tile-first ownership against the original
scatter schedule. No staging, order, cache or math
changes. Predict 1.08–1.25×, particularly for tiles
with few K partitions. Require ≥1.05× on a group,
no repeated loss over 2%, and exact guarded outputs.

Pilot decision: prefer scale-tile-first over row-major
on the dual-plane NVFP4 tiles. Check public shapes,
residual, paired and segmented outputs. Test the same
flattening separately on FP8 before assuming the idea
transfers. FP8 needs two full-width copies per lane
and has no four-byte scale plane, so it may gain less.
Do not change its staging barriers.

A broader holdout exposed a repeatable regression
on a long, two-stage dense tile and its residual add.
The same tile has a one-stage sibling that preserves
the K order. Compare it head to head, and test rolling
the 68-group loop in bounded blocks to control code
size. Reject the loader on affected schedules if a
portable correction fails the original gate.

On the 5090 a bounded unroll did not prevent losses.
A single stage with the new loader did, even against
the separate one-stage baseline. Use one stage for
all four-warp, 32-column schedules, collapsing the
split token ranges. Retain the other tilings. Compare
again to the shipped dispatch and time both old
stage counts on the modified two-stage ranges.

Decision: retain the flattened two-plane loader and
unify the four-warp 32-column schedules at one stage.
On 5070 Ti and 5090, all 348 active GPU/shape/layout
pairs matched exact bytes and guards. Two ABBA runs
using the median of nine warmed graph samples per leg
gave 1.095× over the shipped dispatch, minimum 0.999×.
An extra 40 direct checks against the old one-stage
loader averaged 1.061×. Taking the lower speedup at
each of these widths leaves 1.086× over all 348.
The public NVFP4 A16 linear test passed on 5070 Ti.
Plain FP8 has a different layout and its independent
loader transfer lost up to 20% on Ada. No FP8 change.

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

### CW313. Build GDN side-column masks from warp-resident parent positions

A side tree revisits every extra column at each chain step. Keep up to two parent IDs per lane
and ballot the matching children instead. Visit set bits in column order. Stage the four
adjacent value packets of each token together to avoid strided loads. The existing arithmetic,
grid counters, record layout and gate variants are retained. Apply this only to calls with side
metadata and at least twelve columns.

The harness compared every output and scratch plane, untouched bytes and counters after the
call. It varied one, three, half and all-but-one side columns, including calls with side
metadata but no children. Added public graph replays and cases straddling a warp. A failed trial
with two launches lost up to a quarter of the speed on short calls. A prototype that combined
reductions across siblings also regressed. Neither is included. The no-child row is a real
overhead control within the selected path. No inference-level claim.

Two warmed A/B/B/A CUDA Graph sweeps against be4cf0f8b. Each leg uses the median of seven
replays on generated BF16 projections, with FP16, FP32 or BF16 state. Both gate types, one to
eight sequences, Hqk=16 and Hv=32/48. Rows are per sweep. Tickets are synchronized and verified
zero before either kernel. Earlier pilot runs with asynchronous ticket initialization are
discarded. The short probe shows an unguarded candidate and is excluded from all target totals.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 68.853 | 53.332 | 1.291× | 1.043× | 508/520 |
| RTX 2080 Ti | 63.731 | 49.850 | 1.278× | 0.982× | 433/520 |
| RTX 3090 | 46.656 | 35.169 | 1.327× | 0.940× | 478/520 |
| RTX 4060 Ti | 64.365 | 46.037 | 1.398× | 1.010× | 492/520 |
| RTX 4070 Ti | 42.376 | 31.124 | 1.362× | 0.937× | 477/520 |
| RTX 4070 Ti SUPER | 39.659 | 28.245 | 1.404× | 0.936× | 498/520 |
| RTX 4090 | 26.168 | 19.382 | 1.350× | 0.955× | 493/520 |
| RTX 5070 Ti | 38.876 | 29.779 | 1.305× | 0.988× | 421/520 |
| RTX 5090 | 23.615 | 18.508 | 1.276× | 0.971× | 424/520 |
| All targets | 43.273 | 32.497 | 1.332× | 0.936× | 4224/4680 |
| No live children | 32.766 | 30.854 | 1.062× | 0.936× | 524/936 |
| Side tree up to 32 | 36.518 | 27.377 | 1.334× | 0.996× | 2548/2592 |
| Side tree over 32 | 79.469 | 49.856 | 1.594× | 1.055× | 1152/1152 |
| Excluded 9 to 11 | 28.139 | 23.528 | 1.196× | 0.942× | 1914/2160 |
### CW44. Share Qwen4 decode pool scores across head groups

Frozen 2026-12-27. Share each pool over its four heads. A lane owns one head dot, four per-pool
clamped FP32 partials written to shared memory, then sum in exactly the original order. Greater
parallelism at T1/2 with small context. Predict 0.65–0.93 on short grids. Require exact results
and at least 1.05× geometric speedup on two or more generations.

Only at one or two queries and a small grid, split a pool across the four heads and stage their
individual FP32 dot products. One lane still does the clamping, weighting and addition in the
original head order. At one query and 33–64 blocks use two heads per lane. Above 64 blocks or
above 32 for T2, use the parent variant. The unbounded four-way split lost up to 17.5% at T1,
and the two-way variant at T2 also lost. The T2 baseline is the faster row-distributed path.

Qwen4 QSA scores. Two paired CUDA graph ABBA sweeps per GPU against CW41. Each letter is the
median of seven replays after warmup. Speedup is (A1+A2)/(B1+B2) for the isolated scoring
kernel, excluding host overhead. Per-board rows cover active calls. Geometric means include both
sweeps. Minimum ratios are single comparisons. Compare every FP32 score and untouched padding
byte to the original code. Generated FP32 queries, BF16 pooled keys and shuffled pages.
513–32980 pools, 1, 2, 4 and 8 requests and 1–16 new tokens including invalid rows. Each replay
uses 24 calls through 200000 pool-row pairs and six above.

The combined build passed the extended ninferno_qwen4_qsa_test on nine GPUs, including FP64
reference, partial commits and short score tiles. No inference speed claim.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 8.048 | 5.138 | 1.566× | 1.317× | 72/72 |
| RTX 2080 Ti | 5.408 | 3.944 | 1.371× | 1.139× | 72/72 |
| RTX 3090 | 3.750 | 3.077 | 1.219× | 1.117× | 72/72 |
| RTX 4060 Ti | 2.794 | 2.375 | 1.176× | 1.060× | 72/72 |
| RTX 4070 Ti | 2.820 | 2.320 | 1.215× | 1.076× | 72/72 |
| RTX 4070 Ti SUPER | 2.903 | 2.375 | 1.222× | 1.095× | 72/72 |
| RTX 4090 | 2.938 | 2.401 | 1.224× | 1.096× | 72/72 |
| RTX 5070 Ti | 3.786 | 2.603 | 1.454× | 1.269× | 72/72 |
| RTX 5090 | 3.951 | 2.715 | 1.455× | 1.267× | 72/72 |
| Active | 3.797 | 2.885 | 1.316× | 1.060× | 648/648 |
| Control | 6.869 | 6.868 | 1.000× | 0.933× | 0/4248 |
| Active T1 | 3.977 | 2.858 | 1.391× | 1.085× | 432/432 |
| Active T2 | 3.462 | 2.940 | 1.177× | 1.060× | 216/216 |
### W3L026. Distribute paired K totals to output warps

The NVFP4 A16 sliced-K epilogue reduces odd/even
partners in a separate pass and then finishes all
columns in warp zero. Publish K fragments once and
let warps own independent eight-column strips,
loading partners in original pairwise order. Keep
the K order, accumulation and scale untouched.
Predict ≥1.05× for 32–64 output tokens if the
extra shared loads overlap arithmetic. Require no
repeated loss over 2% and byte-level agreement.
Try both this and the flattened loader separately.

Decision: reject. The pilot on 5070 Ti and 5090 gave
1.006× and 1.003× on 24 pairs each. One 16-column
tile repeatedly lost more than 2%.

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

### CW41. Spread short Qwen4 QSA queries over more warps

Frozen 2026-12-27. Assign a warp its own row for R4/8 and two each for R16. Keep all 64 staged
keys. Double the warps with half as many serial FMA chains per lane, saving up to 8 float
accumulators per lane. Predict 0.65–0.92 on R4/8, potentially a regression with 16 rows. Require
exact results and at least 1.05× geometric speedup on two or more generations.

Retain the 64-key staging layout and issue two warps of pools at two queries. For three or four
queries distribute rows over four warps when there are at most 64 blocks. Each lane maintains
only one row of dot products. The ordering of all FMAs stays unchanged. Two larger T4 grids
regressed by 3% without this bound. Wider tiles performed worse on several boards and stay
unchanged.

Qwen4 QSA scores. Two paired CUDA graph ABBA sweeps per GPU against be4cf0f8b. Each letter is
the median of seven replays after warmup. Speedup is (A1+A2)/(B1+B2) for the isolated scoring
kernel, excluding host overhead. Per-board rows cover active calls. Geometric means include both
sweeps. Minimum ratios are single comparisons. Compare every FP32 score and untouched padding
byte to the original code. Generated FP32 queries, BF16 pooled keys and shuffled pages.
513–32980 pools, 1, 2, 4 and 8 requests and 1–16 new tokens including invalid rows. Each replay
uses 24 calls through 200000 pool-row pairs and six above.

The combined build passed the extended ninferno_qwen4_qsa_test on nine GPUs, including FP64
reference, partial commits and short score tiles. No inference speed claim.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 10.602 | 8.050 | 1.317× | 1.179× | 220/220 |
| RTX 2080 Ti | 8.006 | 6.335 | 1.264× | 1.110× | 220/220 |
| RTX 3090 | 5.952 | 4.686 | 1.270× | 0.996× | 214/220 |
| RTX 4060 Ti | 5.582 | 4.278 | 1.305× | 1.048× | 218/220 |
| RTX 4070 Ti | 5.042 | 3.689 | 1.367× | 1.061× | 220/220 |
| RTX 4070 Ti SUPER | 4.984 | 3.581 | 1.392× | 1.076× | 220/220 |
| RTX 4090 | 4.759 | 3.299 | 1.442× | 1.085× | 220/220 |
| RTX 5070 Ti | 6.418 | 4.339 | 1.479× | 1.216× | 220/220 |
| RTX 5090 | 6.241 | 4.105 | 1.520× | 1.147× | 220/220 |
| Active | 6.198 | 4.524 | 1.370× | 0.996× | 1972/1980 |
| Control | 7.993 | 7.992 | 1.000× | 0.980× | 0/2916 |
| Active T2 | 7.197 | 5.147 | 1.398× | 0.996× | 1110/1116 |
| Active T3 | 5.016 | 3.794 | 1.322× | 1.048× | 430/432 |
| Active T4 | 5.208 | 3.865 | 1.347× | 1.059× | 432/432 |
### CW315. Keep Gemma 4 ring-copy parameters in the grid and walk each suffix once

The call owns a temporary K/V image when the prefill chunk is too wide for sliding attention.
Keep the two ring descriptors in grid constants. Copy one aligned packet per thread and have its
first chunk carry the scale. Compute the newest slot of each binding first. A backwards walk
wraps at most once because the wrapper checks that both images can hold every copied row. The
launch still reads the latest position on device and needs no host synchronization.

Compared every destination byte against the prior kernel, including untouched regions and both
scales. D=64/128/256/512 with two or eight KV heads, one-byte codes or BF16, image bindings and
unbound sources, unequal ring capacities, wraparound and truncated windows. Expanded the
independent public full-attention vs chunked comparison at the exact ring capacities. A trial
with eight packets per thread failed to cover all scales on narrow rows and was rejected.
Kernel-only measurement, excluding attention and cache creation.

Two warmed CUDA Graph A/B/B/A sweeps of generated bytes against be4cf0f8b on each device. Seven
replays per leg and 16 calls per replay. Inputs span one through 2100 tokens. The short controls
are legal calls to the operator. The target model uses the copy when prefill is wide, so the
separate T>256 row is the more relevant measurement.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 6.618 | 3.237 | 2.045× | 1.426× | 416/416 |
| RTX 2080 Ti | 6.089 | 2.739 | 2.223× | 1.424× | 416/416 |
| RTX 3090 | 4.674 | 2.382 | 1.962× | 1.407× | 416/416 |
| RTX 4060 Ti | 3.703 | 2.029 | 1.825× | 1.045× | 413/416 |
| RTX 4070 Ti | 3.173 | 1.698 | 1.869× | 1.362× | 416/416 |
| RTX 4070 Ti SUPER | 3.196 | 1.773 | 1.802× | 1.343× | 416/416 |
| RTX 4090 | 2.820 | 1.644 | 1.715× | 1.333× | 416/416 |
| RTX 5070 Ti | 3.083 | 1.716 | 1.796× | 1.339× | 416/416 |
| RTX 5090 | 2.629 | 1.528 | 1.721× | 1.336× | 416/416 |
| All targets | 3.791 | 2.019 | 1.878× | 1.045× | 3741/3744 |
| Short control | 2.142 | 1.309 | 1.636× | 1.333× | 1728/1728 |
| Over 256 tokens | 6.184 | 2.925 | 2.114× | 1.045× | 2013/2016 |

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

### CW30. Write the Qwen4 QSA all-pools bitmap directly

Frozen 2026-12-27. When all pools fit, no row can enter radix selection. Replace a score grid
returning immediately plus one 1024-thread CTA per row and 16 KiB shared memory with a direct
store of 1–17 words per row. One warp a row, four rows per CTA, zero invalid rows. Expect
0.1–0.7 of elapsed time. Compare to the selection kernel alone as a stricter lower bound. Keep
the existing path if the capacity exceeds 512 pools. Require exact results and at least 1.05×
geometric speedup on two or more generations.

No selection can discard a pool when the full key envelope contains at most 512 complete pools.
One warp writes a row directly, including the partial final pool, padding bits and inactive
rows. This also skips the empty score launch. The reference measures the old mask kernel alone,
so no credit is taken for the skipped score kernel. This regime is used for short Flash-Next
calls, including 24-head attention. No change to longer prefixes.

Qwen4 QSA. Synthetic row positions, valid lengths and scores on nine GPUs. Two paired CUDA graph
ABBA sweeps per GPU against be4cf0f8b and #1799 (identical all-pool path). Each letter is the
median of seven replays after warmup. Speedup is (A1+A2)/(B1+B2) for the isolated mask kernel,
excluding host overhead. Per-board rows cover active calls. Geometric means include both sweeps.
Minimum ratios are single comparisons. All words match both the predecessor and the CPU top-512
with a lower-index tie break. 0–512 pools. One and eight requests, 1–512 rows. 96 launches per
replay.

The combined build passed the extended ninferno_qwen4_qsa_test on nine GPUs. It includes the
FP64 reference, a partial commit, invalid tail rows and the mask transitions. No inference speed
claim.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 2.824 | 1.545 | 1.828× | 1.144× | 144/144 |
| RTX 2080 Ti | 2.588 | 1.289 | 2.007× | 1.245× | 144/144 |
| RTX 3090 | 2.186 | 1.179 | 1.854× | 1.159× | 144/144 |
| RTX 4060 Ti | 2.133 | 0.914 | 2.334× | 1.140× | 144/144 |
| RTX 4070 Ti | 1.783 | 0.898 | 1.985× | 1.137× | 144/144 |
| RTX 4070 Ti SUPER | 1.720 | 0.928 | 1.854× | 1.125× | 144/144 |
| RTX 4090 | 1.555 | 1.001 | 1.554× | 1.124× | 144/144 |
| RTX 5070 Ti | 1.973 | 0.867 | 2.275× | 1.246× | 144/144 |
| RTX 5090 | 1.659 | 0.888 | 1.868× | 1.268× | 144/144 |
| Active | 2.008 | 1.036 | 1.938× | 1.124× | 1296/1296 |
| T1 | 1.226 | 0.996 | 1.231× | 1.124× | 288/288 |
| T3 | 1.241 | 0.999 | 1.243× | 1.128× | 288/288 |
| T8 | 1.312 | 0.999 | 1.313× | 1.162× | 216/216 |
| T47 | 2.335 | 1.037 | 2.252× | 1.213× | 216/216 |
| T128 | 4.248 | 1.070 | 3.968× | 1.279× | 180/180 |
| T512 | 13.467 | 1.294 | 10.405× | 2.616× | 108/108 |
### CW323. Build packed vision attention descriptors with a warp scan

Replace the single-thread segment walk with one inclusive scan per 32 segments. Each lane holds
the bounds of one segment. Four warps stripe its descriptors, preserve the original order and
clear only the unused suffix. Invalid and empty segments produce no descriptors. The ordinary
and uniform attention routes still omit this launch.

All descriptor bytes were checked against the previous kernel, including inactive trailing
entries. An additional diagnostic included repeated, negative and out-of-range boundaries. Added
a public packed-attention test with 65 segments crossing two scan boundaries and an independent
FP64 oracle. The measured gain is for metadata preparation alone. It does not measure work in
the attention kernel.

Two warmed CUDA Graph A/B/B/A sweeps versus be4cf0f8b. Each leg uses the median of seven replays
of 32 calls. Generated contiguous and uneven segments span 16 to 2304 nominal tokens each,
capped at 65536 tokens per call. Times exclude host code.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 5.749 | 1.879 | 3.059× | 1.017× | 365/368 |
| RTX 2080 Ti | 4.423 | 1.419 | 3.116× | 1.026× | 364/368 |
| RTX 3090 | 4.213 | 1.372 | 3.070× | 1.026× | 364/368 |
| RTX 4060 Ti | 3.147 | 1.055 | 2.983× | 1.034× | 363/368 |
| RTX 4070 Ti | 3.141 | 1.043 | 3.011× | 1.007× | 361/368 |
| RTX 4070 Ti SUPER | 3.149 | 1.047 | 3.007× | 1.000× | 363/368 |
| RTX 4090 | 3.280 | 1.132 | 2.898× | 1.028× | 362/368 |
| RTX 5070 Ti | 3.340 | 1.049 | 3.183× | 1.000× | 366/368 |
| RTX 5090 | 3.310 | 1.029 | 3.216× | 1.028× | 367/368 |
| All targets | 3.670 | 1.200 | 3.059× | 1.000× | 3275/3312 |
| 2 to 4 segments | 1.460 | 1.057 | 1.380× | 1.000× | 719/756 |
| 5 to 32 segments | 3.031 | 1.049 | 2.890× | 1.185× | 1440/1440 |
| Over 32 segments | 8.778 | 1.556 | 5.643× | 2.735× | 1116/1116 |
### BD01–BD06. Remove redundant work in BF16 movement and depthwise convolution

- **Regime and cost.** The Qwen3.8 GDN and MTP calls in
  `src/models/qwen3_5/execution/{text,mtp}.cpp`, and the contiguous embedding and
  scatter operators. These are outside the generic projection gap map. Measure
  one Op, with no assumed share of request time. Candidate costs are one kernel
  instantiation per aligned map. No device or model names in the dispatch and no
  extra workspace. Test independent shapes, including tails and rare small calls.
- **Frozen 2026-12-27.** Use CUDA graphs and events in ABBA order against
  `be4cf0f8b` on idle local machines. For the bandwidth component, B bytes take
  at least B divided by peak DRAM bandwidth if cold. E.g. 8192 x 1024 BF16,
  read and write once, is 33.55 MB or 18.7/35.8/116.5 us at 1792/936/288 GB/s
  (RTX 5090/3090/4060 Ti, gpu_facts.json). Warm replays can reside in L2.
  Forecast time relative to the old kernel for each specified cell as follows.
  Accept a variant on a group if geometric mean throughput improves by >=1.05x
  on two different architectures, exact output and state checks pass, and there
  is no repeatable regression over 2% in the dispatched band. Test boundaries and
  unchanged controls. Reject misses or narrow by a physical condition, then retest.
  Retain FP32 operation order and each Op's validation and CUDA graph contracts.

| ID | Operation and measured cells | Counted change | Expected time ratio |
|---|---|---|---|
| BD01 | MTP split 6144+1024, 4096+512, T=1,6,48,512 | Replace a per-element 64-bit quotient and remainder by one token per grid row. One paired load for Q and Gate or K and V per eight elements in each tensor | 0.30–0.90 at T>=6, 0.6–1.2 at T=1 |
| BD02 | MTP concatenate 2048,5120, T=1,6,48,512 | Four 128-bit transactions instead of 32 halfword accesses, one eighth as many address calculations, same bytes | 0.45–0.94 at T>=48, 0.8–1.4 below |
| BD03 | Dense BF16 embedding D=2048,5120, T=1,6,48,512 | One indexed token per CTA row. Replace eight 64-bit quotient/remainder pairs, table gathers and stores by two vector transactions and an ID load | 0.25–0.85 at T>=6, 0.6–1.2 below |
| BD04 | Regroup Qwen3.8 value heads D=128, 16 key heads, 2/3 values, T=1,6,48,512 | Compute source and destination from token, group and key head instead of two 64-bit divisions and two 32-bit divisions per vector | 0.25–0.85 at T>=48, 0.65–1.15 below |
| BD05 | Packed and split convolution K=4, C=8192,10240, T=33,64,256,1024 | Four outputs per input tile take seven input pairs and four weight pairs vs 16+16 and four separate grid quotients. The first tile owns all three input state rows and can publish the final state without a second launch | 0.45–0.92 at T>=64, 0.6–1.1 at T=33 |
| BD06 | BF16 vision scatter D=2048,5120, T=6,48,512 | Spread the 2–5 serialized 128-vector copies per CTA across feature tiles. Same bytes, up to 5x parallelism | 0.45–0.94 up to 48 tokens, 0.85–1.1 above |

**BD01/04 transfer probe, frozen after initial ABBA.** At T=1 and 6 on 5090
BD01 lost 5%. Two independent 128-bit copies per lane expose too few warps.
Use one per thread, double the vector grid and select the half per chunk.
Expect 0.75–1.05 of baseline at T<=6 and 0.35–0.85 above. BD04 lost 3%
at 512x3 on 2080 Ti. Double the 128-thread tile up to one group's full
width to halve the block count. Expect 0.70–1.04 of baseline per original cell.
Also try D=3072, 4096, 6656, 32 and 128 tokens, odd T=47, and C=6144,
T=127,513. Same acceptance. If a band misses, keep the original small call
when fewer than one 128 KiB tile of input is available for BD01 or the original
flat map over 256 KiB for BD04. Check both sides of any cut.

**BD04/06 retest.** The 256-thread regroup still loses 3% on 2080 Ti at 512
tokens, as does scatter for 3072 channels there. The small-tensor fallback
proposed above avoids it but discards a 1.11–1.33x gain at T=128. Both kernels
are copy-only. When the original launch has more than 512 CTAs there is already
room for at least three CTAs on every SM of the largest board tested. Use
the divided grid through 512 original CTAs for regroup, through 128 columns for
scatter (the original work is serialized per column). For regroup keep 8 pairs
or more per head and pack at most 256 threads per block. For scatter, require a
second tile. Validate T=127/128/129, 170/171 and 255/256/257. Expect 0.75–1.04
of baseline in the tiled band and unchanged outside. Reject any repeatable loss
over 2%. For BD01 the one-vector variant fixed the Blackwell small calls
(0.94–1.00 of baseline), so no cut is needed.

**BD11 and BD12, short K=4 convolution.** A [32,T] CTA currently has T-1
warps idle until history and weights in shared memory are ready. Each
output then rereads the last three taps. For T=2,3,4,6,8 move one channel's
history into three registers and shift over T once. Count T+7 global input
loads per channel, no barrier instead of one per 32 channels. Try 64 threads,
unroll through eight. BD11 publishes only the final state including partially
shifted history for T<3 and must retain PDL for split calls. BD12 writes all
three already live values to each slot on each step. Include batch 1,4 and
masked runs as transfers, check the untouched slot bytes. Expect time
ratios 0.50–1.05 and 0.60–1.10 for C=6144,8192,10240. Same acceptance.

**BD11/12 failed as a dynamic loop.** T=8 takes up to twice baseline
despite lower traffic. A runtime break and valid length serialize the work.
Retest at static bounds 2,3,4,6,8, separately for masked and unmasked to
expose independent FP32 work. Keep identical criteria. Expect 0.6–0.95
of original for unmasked, 0.7–1.2 for masked.

**BD11/12 transfer.** Static bounds only held up consistently at T=2
for the ordinary and split call. Even static T=8 lost 45% on single
sequences. Test BD11 at T=2 on additional channel counts from 2048 to
16384 including a partial tile, keeping a single unrolled implementation.
BD12 is rejected including batched and masked (losses at full width).

**BD13 cooperative tap load.** At T=4–32 the first warp's seven serial
load instructions before the barrier can be shared across the first
four warps, at most two per warp. Keep token parallelism, same synchronized
shared data and update. Expect 0.8–1.04 of baseline for 4,6,8,16,32 at
6144,8192 and 10240 channels, packed and split. Same acceptance.

### Quantized embedding extensions, 2026-12-27

**BD14.** Gemma 4 widths 2816 and 5376, general Q8 G32 fallback.
Leave the dedicated 2048 and 5120 routes alone. Read a char4 per
thread, one scale for four codes, two BF16 pairs in one aligned store.
No flattening divide or row remainder. Forecast 0.3–0.80 of baseline at
T>=16, 0.5–1.05 at 1,6. Transfer D=3072,4096,6144 and padded 3076.

**BD15.** Q6 G64 on 5120, 4096 and the BD14 widths. Each quartet of
adjacent codes has one common high byte. Decode it once together with
two adjacent nibble bytes. No group lane shuffle, one scale per thread,
one 64-bit store, and a 2-D grid. Expect 0.5–0.92 at T>=16 and
0.7–1.10 below. Keep byte loads for misaligned scales. Both probes
use T=1,6,16,64,129,512,1024, include repeated and non-monotone row IDs,
keep current offsets and alignment fallbacks, same ABBA acceptance as BD01.

BD05 integration control. Retest with fully bounded addresses at tile edges against the CUDA 12.8 speculative-load risk in causal_conv1d.cuh.

#### Final measurements against be4cf0f8b

Each cell is one GPU, operation and shape. Times use CUDA events around
warm graph replays. A leg is the median of nine repetitions, 8/32/96
nodes for data movement and 24 for the two-token convolution.
A/B/B/A uses the mean for each side. Report the geometric mean across
distinct cells. BD05 uses the medians of three independent
ABBA runs per cell, including the first one. Controls on unchanged paths
are excluded from this table. Per-GPU columns show throughput ratios,
not times. CUDA 12.8 on SM70 and 13.4 otherwise.

| ID | Cells | GM before µs | GM after µs | GM speedup | Worst | ≥1.05x | GV100 | 2080 Ti | 3090 | 4060 Ti | 4070 Ti | 4070 Ti SUPER | 4090 | 5070 Ti | 5090 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BD01 | 189 | 3.181 | 1.877 | 1.694 | 1.001 | 179 | 1.547 | 1.812 | 1.552 | 2.088 | 1.862 | 1.755 | 1.521 | 1.727 | 1.475 |
| BD02 | 315 | 2.164 | 1.720 | 1.258 | 1.025 | 305 | 1.258 | 1.353 | 1.203 | 1.328 | 1.288 | 1.251 | 1.237 | 1.266 | 1.149 |
| BD03 | 315 | 2.918 | 1.474 | 1.980 | 1.103 | 315 | 2.018 | 2.102 | 1.866 | 2.528 | 2.101 | 1.944 | 1.688 | 2.019 | 1.680 |
| BD04 | 189 | 1.761 | 1.440 | 1.223 | 1.074 | 189 | 1.262 | 1.295 | 1.257 | 1.182 | 1.221 | 1.197 | 1.194 | 1.197 | 1.205 |
| BD05 | 486 | 9.593 | 5.815 | 1.650 | 0.992 | 484 | 1.528 | 1.588 | 1.509 | 1.834 | 1.775 | 1.747 | 1.646 | 1.758 | 1.501 |
| BD06 | 297 | 1.601 | 1.106 | 1.447 | 1.070 | 297 | 1.391 | 1.430 | 1.457 | 1.353 | 1.441 | 1.428 | 1.376 | 1.524 | 1.643 |
| BD11 | 108 | 1.635 | 1.438 | 1.137 | 1.002 | 103 | 1.189 | 1.141 | 1.130 | 1.191 | 1.136 | 1.126 | 1.143 | 1.109 | 1.074 |
| BD14 | 378 | 3.793 | 2.255 | 1.682 | 1.034 | 374 | 1.537 | 1.702 | 1.580 | 1.934 | 1.691 | 1.600 | 1.537 | 1.969 | 1.651 |
| BD15 | 441 | 3.842 | 2.235 | 1.719 | 1.007 | 422 | 1.530 | 1.687 | 1.607 | 2.085 | 1.842 | 1.757 | 1.614 | 1.732 | 1.676 |

- Final comparisons check every output byte, and for convolution the
  outgoing history too. Inputs are seeded, nonconstant and include indexed
  gathers. BD01/02/03 use the transfer grid. BD04/06 include held-back
  boundary probes. The regroup cutoff is on 512 original CTAs, not tokens.
- BD05 includes contiguous and three-way split outputs at C=6144,
  8192,10240, T=33–36,64,127,256,513,1024. The gain is smaller than
  projected on some large memory-bound calls, especially 4060 Ti.
- BD11 retains T=2 at C>=2048 only. BD12 and BD13 are not included.
  The latter lost up to 13% at 32 columns despite sharing the setup.
- Both quantized readers cover 2816,3072,3076 padded to 3200,
  4096,5376,6144, and Q6 also covers 5120. Strided padding, repeated
  indices and byte-offset scales are included. Other Q8 routes at
  2048/5120 remain in place. The majority of the gain is above T=16,
  short Q6 calls miss 1.05x in some cases.
### W3L028. Stream compressed FP8 panels through registers

Dense FP8 A16 MMA keeps both a compact and a BF16
weight tile in shared memory. Remove one of them.
Compare loading code vectors into registers across
the previous MMA before expanding them once into
the swizzled shared tile, with retaining only two
compact shared buffers and widening in the consumer
warps. Neither choice changes output arithmetic.
The tradeoff is register residency versus redundant
per-warp conversions. Expect 1.10–1.3× on K64 tiles
with a full 16-byte copy per lane and two activation
buffers. Demand ≥1.05× on a GPU group, no repeated
loss over 2%, and exact bytes with guards. Include
unbalanced and large vocabulary shapes as controls.

Track whether register streaming adds value over a
pure vector widening pass. Include that pass as a
separate challenger. Since register ingress no longer
touches the compact tile, remove exactly BM × BK bytes
from the dynamic shared request and compare residency
at identical K and warp schedules. Confirm vocabulary
and fused schedules separately before shipping.

In the initial sweep register staging was unreliable
when each lane owned only one code packet. Select it
only when the packet count exceeds the thread count,
where it removes multiple shared accesses per lane.
Test that rule including the 128-row vocabulary tail,
masked and full panels, segmented outputs, residual
and SwiGLU. Keep the existing route for any group
with an unresolved repeated regression.

The holdout rules out K64 fragments, including both
vocabulary tails, and schedules with fewer than two
whole packets per lane. A partly occupied last
packet round also lost on the software FMA fallback
below tensor mma.sync. Require complete packet rounds
there. Retest the retained K128 profiles against
stock and the vector-only shared-memory challenger.
Controls keep the original layout and byte count.

Decision: retain register staging for those profiles.
On nine GPU builds 510 active pairs gave 1.226× over
stock, minimum 1.003×. On each pair repeat against
a separate vector-only widening pass. That averaged
1.125×, minimum 0.964× (one 5070 Ti panel preferred
the vector-only variant in both runs). Taking the
lower speedup for every pair leaves 1.119×. The
246 unchanged controls averaged 1.001×, with identical
instruction encodings for 88 control specializations
across the five architecture builds. Two paired ABBA
runs of nine warmed graph medians per leg, exact
bytes and guards on deterministic finite operands.
The public FP8 A16 linear test passed on 5070 Ti.
No FP8 A8 or generic execution change.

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

### CW341. Stripe accepted Gemma 4 side-draft moves across batch rows

Each independent binding now has a share of the grid instead of waiting for earlier sequences in
its layer. Limit the grid to two blocks per SM across the group of layers where possible. Retain
one launch for up to 62 layers. Decode plane, head and packet with a comparison and power-of-two
shifts. Keep the existing helpers for image and page addressing.

Bitwise verification covers entire K/V and scale planes including inactive rows, mixed layers
and untouched padding. The public CPU reference crosses a page boundary and a ring wrap across
70 layers. Added a graph replay where all bindings decline to move a row. One block per binding
without a cap fell to 0.59× on all-idle calls, hence the grid limit. Even with this limit the
idle control can regress and is shown separately. No system throughput claim.

Two warmed CUDA Graph A/B/B/A sweeps against be4cf0f8b, 32 calls per replay and the median of
seven replays per leg. Generated planes of BF16 and one-byte codes, heads of 64 to 512
dimensions, batches one through eight and groups of 1, 17, 30, 42, 61 or 62 layers. A negative
source leaves a row alone. The table counts only cases with at least one active binding in the
aggregate.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 5.224 | 3.317 | 1.575× | 1.000× | 407/432 |
| RTX 2080 Ti | 4.159 | 2.683 | 1.550× | 1.032× | 420/432 |
| RTX 3090 | 4.043 | 2.392 | 1.690× | 1.021× | 413/432 |
| RTX 4060 Ti | 3.082 | 2.177 | 1.416× | 1.012× | 412/432 |
| RTX 4070 Ti | 3.039 | 1.982 | 1.534× | 1.024× | 418/432 |
| RTX 4070 Ti SUPER | 3.075 | 1.891 | 1.626× | 1.013× | 417/432 |
| RTX 4090 | 3.146 | 1.791 | 1.757× | 1.023× | 416/432 |
| RTX 5070 Ti | 3.169 | 1.807 | 1.754× | 1.096× | 432/432 |
| RTX 5090 | 3.251 | 1.662 | 1.956× | 1.107× | 432/432 |
| All targets | 3.516 | 2.138 | 1.644× | 1.000× | 3767/3888 |
| One request | 1.859 | 1.681 | 1.106× | 1.000× | 528/648 |
| All active, batch > 1 | 5.042 | 2.439 | 2.067× | 1.091× | 1620/1620 |
| Sparse, batch > 1 | 3.163 | 2.064 | 1.533× | 1.039× | 1619/1620 |
| No active binding | 1.097 | 1.017 | 1.078× | 0.930× | 1054/1944 |

### CW23. Partition DSA score keys across warps for a single query panel

Frozen 2026-12-27. For at most sixteen live query rows, let four warps own sixteen keys each,
reusing one query panel. Reduce each CTA's MMA count and accumulators to one quarter. Expect
0.4–0.85 times CW22. Require exact results and at least 1.05× geometric speedup on two or more
generations.

For up to 16 live query rows per sequence and a visible-key bound above top_k, load a single
16-row panel. Let each warp score 16 distinct keys with the same MMA and sum order as its
predecessor. Skip unused positions during the bound reduction. Keeping the original position
scan produced a small repeated loss in a padded control. H1 and H2 compare against dynamic
counts. H4 and H8 compare against the fixed-head kernel.

Mistral 5 NemoChonk DSA, D128. Generated BF16 inputs with ring and shuffled paged storage, two
paired CUDA graph ABBA sweeps per GPU against CW22. Each letter is the median of seven replays
after warmup. Speedup is (A1+A2)/(B1+B2) for the isolated kernel, excluding host overhead.
Per-board rows cover active calls. Geometric means include both sweeps. Minimum ratios are
single comparisons. Each replay uses 32 calls. Compare every FP32 score byte including untouched
stride padding and whole inactive columns. K2048, H1/2/4/8 with a 2017-key padded control.
Tested 1–16 columns through 65535 keys, including cutoff-crossing calls.

The combined build passed the extended ninferno_dsa_test on nine GPUs. It checks BF16 and coded
KV, FP64 key normalization, selection and attention. No inference speed claim.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 178.985 | 66.197 | 2.704× | 2.200× | 240/240 |
| RTX 2080 Ti | 123.106 | 34.526 | 3.566× | 2.530× | 240/240 |
| RTX 3090 | 44.018 | 26.845 | 1.640× | 1.311× | 240/240 |
| RTX 4060 Ti | 33.476 | 17.852 | 1.875× | 1.467× | 240/240 |
| RTX 4070 Ti | 33.826 | 17.828 | 1.897× | 1.458× | 240/240 |
| RTX 4070 Ti SUPER | 30.532 | 18.141 | 1.683× | 1.446× | 240/240 |
| RTX 4090 | 29.587 | 17.711 | 1.671× | 1.454× | 240/240 |
| RTX 5070 Ti | 26.897 | 14.056 | 1.914× | 1.354× | 240/240 |
| RTX 5090 | 26.336 | 14.108 | 1.867× | 1.340× | 240/240 |
| Active | 44.632 | 22.074 | 2.022× | 1.311× | 2160/2160 |
| Control | 1.176 | 1.102 | 1.067× | 0.967× | 267/720 |
### AU. Share the rotary coefficients between the two halves of a D256 head
- **Regime.** Fused text Q/K RMSNorm and RoPE, D = 256, R = 64, one-dimensional positions,
  theta 1e7 and epsilon 1e-6. Qwen's 24+4 and 16+2 heads, T = 1 to 256 on RTX 5090,
  5070 Ti and 3090. The dispatch and the three separate calls past its bound stay as they are.
- **Weight.** One warp a head in each full attention layer. The RTX 5090 sweep in
  `src/models/qwen3_5/execution/attention.cpp` puts the fused Op 22 to 52 % ahead to 256
  tokens and up to 22 % behind at 1024. This proposal concerns the fused Op alone.
- **Law.** A head reads and writes 1024 bytes besides the shared gain vector. In a warm graph
  the two lanes that rotate one pair of BF16x2 values each take both angles. That is 64
  `sincosf` evaluations for 32 angles, two constant reads of 16 distinct addresses apiece.
  The baseline `be4cf0f8b` (CUDA 13.1, sm_120a and sm_86, 24+4, `cuobjdump -sass`) has two
  separate range reductions, with the second constant read after the first reduction's join.
  Of about 220 warp instructions on the short reduction path, about 30 to 40 are the second
  reduction and polynomials. Issue and this dependency chain are the opportunity. The launch,
  norm and loads stay, and a narrow grid spends most of its time on them.
- **Variant.** Load a pair of frequencies together. The low lane computes sine and cosine of
  the first, the high lane of the second. Two warp exchanges give both lanes all four values.
  Same frequencies, `sincosf`, RMS reduction, BF16 rounding and rotation. No CTA barrier.
- **Prediction (frozen 2026-12-27).** Fused graph time over baseline at both geometries on each
  board, allowing for the fixed part of the call and two extra exchanges. T = 1, 4 and 16
  0.94–1.01, T = 64 0.89–1.01, T = 128 and 256 0.82–0.98. No change to D128 or split time.
- **Prototype.** ABBA on the same toolchain, `ninferno_rmsnorm_rope_bench --crossover
  --geometries 16+2,24+4 --tokens 1,4,16,64,128,256 --graph-reps 64 --warmup 20 --repeat 100`.
  Compare `fused_us` and report each cell, including the split control.
- **Cost.** Two shuffles, no additional kernel or scratch. Check registers and spills.
- **Acceptance / refutation (frozen).** Require at least 1.05x on the geometric mean of the
  T = 128 and 256 cells of the two target geometries on at least one board, at least half the
  minimum forecast gain in each of those cells there, and no repeatable regression over 2 %
  on any board. Require FP64 agreement and byte equality against the split calls in
  `ninferno_rmsnorm_rope_test`, including graph replay and the other head counts.
- **Method.** RTX cards, Release, CUDA 13.4, ABBA vs `be4cf0f8b`. Each time is the mean
  of two runs per build. Each run takes the minimum of three graph timings.
- **A/B.** Fused call in us per geometry, including launch. The geometric mean
  of split control speedups by board was 1.003, 1.004, 0.999 and 0.999.

| GPU | Shape | 1 | 4 | 16 | 64 | 128 | 256 |
|---|---|---:|---:|---:|---:|---:|---:|
| 3090 | 16+2 | 2.17 → 1.90 | 2.05 → 1.86 | 2.35 → 2.11 | 3.05 → 2.67 | 4.05 → 3.26 | 5.78 → 4.83 |
| 3090 | 24+4 | 2.09 → 1.89 | 2.10 → 1.90 | 2.42 → 2.18 | 3.62 → 3.13 | 4.89 → 3.93 | 10.22 → 9.41 |
| 4060 Ti | 16+2 | 1.58 → 1.38 | 1.59 → 1.39 | 1.91 → 1.66 | 3.08 → 2.42 | 4.65 → 3.84 | 7.45 → 5.98 |
| 4060 Ti | 24+4 | 1.53 → 1.39 | 1.63 → 1.47 | 2.09 → 1.86 | 4.04 → 3.35 | 6.30 → 5.08 | 11.06 → 8.70 |
| 5070 Ti | 16+2 | 1.50 → 1.37 | 1.50 → 1.37 | 1.61 → 1.43 | 2.04 → 1.82 | 2.87 → 2.36 | 4.33 → 3.79 |
| 5070 Ti | 24+4 | 1.53 → 1.40 | 1.53 → 1.37 | 1.76 → 1.53 | 2.65 → 2.23 | 4.54 → 3.46 | 5.82 → 5.29 |
| 5090 | 16+2 | 1.52 → 1.38 | 1.57 → 1.41 | 1.54 → 1.40 | 1.85 → 1.64 | 2.09 → 1.81 | 2.88 → 2.34 |
| 5090 | 24+4 | 1.57 → 1.41 | 1.60 → 1.44 | 1.67 → 1.41 | 2.15 → 1.80 | 2.60 → 2.28 | 3.62 → 3.14 |


Split control (same geometry, positions and token counts), us.

| GPU | Shape | 1 | 4 | 16 | 64 | 128 | 256 |
|---|---|---:|---:|---:|---:|---:|---:|
| 3090 | 16+2 | 4.03 → 4.03 | 4.08 → 4.08 | 4.66 → 4.66 | 5.12 → 5.12 | 5.69 → 5.66 | 6.53 → 6.51 |
| 3090 | 24+4 | 4.13 → 4.11 | 4.20 → 4.18 | 5.03 → 5.01 | 5.69 → 5.66 | 6.37 → 6.34 | 11.78 → 11.79 |
| 4060 Ti | 16+2 | 3.17 → 3.06 | 3.18 → 3.07 | 3.46 → 3.47 | 3.98 → 3.98 | 4.92 → 4.93 | 7.20 → 7.21 |
| 4060 Ti | 24+4 | 3.10 → 3.10 | 3.11 → 3.12 | 3.72 → 3.73 | 4.53 → 4.53 | 5.68 → 5.70 | 8.88 → 8.89 |
| 5070 Ti | 16+2 | 3.00 → 3.02 | 3.05 → 3.06 | 3.49 → 3.49 | 3.80 → 3.80 | 4.20 → 4.22 | 5.29 → 5.28 |
| 5070 Ti | 24+4 | 3.06 → 3.05 | 3.10 → 3.10 | 3.81 → 3.78 | 4.20 → 4.22 | 4.83 → 4.83 | 6.22 → 6.25 |
| 5090 | 16+2 | 2.99 → 3.01 | 3.11 → 3.11 | 3.62 → 3.62 | 3.97 → 3.97 | 4.15 → 4.13 | 4.66 → 4.68 |
| 5090 | 24+4 | 3.07 → 3.08 | 3.19 → 3.17 | 3.89 → 3.90 | 4.32 → 4.29 | 4.63 → 4.64 | 5.38 → 5.44 |

- **Decision.** Keep. Geometric mean speedups over the four T=128 and 256 cells
  were 1.190, 1.242, 1.190 and 1.170. The small calls gained more than predicted.
  The original estimate charged too much fixed cost. The code also avoids a redundant frequency fetch.
  The independent and byte
  checks passed. Nsight Systems confirmed the fused calls on Qwen4 35B (16+2)
  and Qwen3.8 27B (24+4).
### CW15. Static fan-in for the MoE slot combine

- Prediction frozen 2026-12-27. The separate combine after routed down
  projection tests every entry of an eight-element load batch twice.
  Most current calls have two, four, six or eight experts. Specialize
  these arities so each of the 2K predicates and the outer loop disappear.
  Preserve the 64-thread layout, K scalar weights, K 16-byte reads per
  thread and ordered FMAs, including optional shared expert and residual.
  Expect 0.75–0.94 times the old duration, strongest at low token counts.
- Test current H2048, 2816, 4096 and 5120 across 1–512 tokens and K2/4/6/8
  plus generic odd K. Compare output bytes with nontrivial slot order,
  mixed-sign weights, and all public epilogue kinds. Warm graph ABBA,
  seven replays per letter, two run orders. Require byte equivalence and
  geometric mean throughput ratio at least 1.05 on at least two generations
  with no repeatable losses over 2%. Check actual production launch also.
- Follow-up frozen before measurement. K=6/8 specialization alone gave
  regressions of up to 23%, concentrated at short calls. Pair slot numbers
  and weights to halve their load instruction count, before fetching the
  expert data. Restrict pairs to aligned bases. Expect 0.80–0.94x time.
  K=2/4 retain the original static experiment. Test additional widths,
  batch counts and the dynamic fallback on K=7 and K=12. Same acceptance.
- Pairing improved K6 on average but not on all devices and did not fix K8.
  K=2 and K=4 form a distinct regime where the unused suffix is at least
  half of every load batch. Keep specialization there alone. Expect the
  original targets in this range, no changes for dynamic fan-ins. Compare
  all of these paths in a separate build, including K1 and non-power-of-two
  widths and nearly empty last CTAs. Check repeated controls and a host
  reference before submission. No endpoint or fused-down claim.

The first static K8 variant fell to 0.771×. Pair loads did not fix that. An initial K1 control
fixture overread its host initializer in the optional shared input, so that entire trial was
discarded and repeated with bounded inputs and longer replays. Across nine devices no final case
lost 2% twice. Tested H520–5120 and T1–512. Replays use 96 calls through T16 and 48 above. A
focused build of the production launch passed all 28 ordered CPU FMA comparisons per card.
Generated inputs only. Some memory-bound larger batches gain less than 5%.

Synthetic CUDA graph ABBA against be4cf0f8b. Each letter is the median of seven replays after
warmup. Two runs reverse the order of the layouts or fan-ins. Speedup is (A1+A2)/(B1+B2) for the
isolated kernel, excluding host overhead. Per-board rows cover the active regime. Times and
ratios are geometric means across both runs. The minimum uses a single ABBA comparison.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 4.163 | 3.753 | 1.109× | 0.996× | 190/224 |
| RTX 2080 Ti | 3.582 | 3.235 | 1.107× | 0.996× | 162/224 |
| RTX 3090 | 3.003 | 2.551 | 1.177× | 0.990× | 187/224 |
| RTX 4060 Ti | 2.447 | 2.098 | 1.166× | 1.004× | 215/224 |
| RTX 4070 Ti | 2.076 | 1.765 | 1.176× | 1.051× | 224/224 |
| RTX 4070 Ti SUPER | 2.158 | 1.847 | 1.169× | 1.052× | 224/224 |
| RTX 4090 | 1.980 | 1.726 | 1.147× | 1.015× | 209/224 |
| RTX 5070 Ti | 1.924 | 1.682 | 1.144× | 0.995× | 196/224 |
| RTX 5090 | 1.749 | 1.551 | 1.127× | 0.976× | 203/224 |
| K2 and K4 | 2.458 | 2.143 | 1.147× | 0.976× | 1810/2016 |
| Dynamic fan-in | 2.967 | 2.967 | 1.000× | 0.969× | 0/6048 |
### WL31 through WL38. Two-warp Q4 and Q8 projections with a partial token tile

- **Regime.** Registered N1024 K5120 projections with BF16
  activations, Q4 G64 T2–3 and Q8 G32 T1–3. The original W2 SIMT
  path stages codes and scales through shared memory and predicates
  the columns within each phase. A four-column tile with fewer live
  tokens can instead instantiate the exact column count. Keep the two
  contiguous K halves and all arithmetic in order. With 256 values
  per warp per phase, unroll K / 512 phases, sharing only the right
  warp's reduced sums across one CTA barrier.
- **Discovery, frozen 27 Dec 2026.** WL31 predicted 0.62–0.91 of
  baseline time with direct loads, WL32 and WL33 tried two and one
  row per CTA (0.80–1.02 and 0.85–1.06 of WL31). Two rows won the
  RTX 4070 Ti pilot. The unrelated Q4 W2 LM head at T1 gave only
  1.001× and stays unchanged. Across nine GPUs WL32 gained 1.3175×
  overall but lost over 2% twice on 20 of 198 cases. A 1024-row
  launch supplies only 2048 warps, about 12 per SM on RTX 5090.
- **Second pilot.** WL34 unrolled four phases. WL35 used static K
  and unrolled every phase to expose more loads to the compiler.
  WL36 tiled by pairs of tokens to increase the CTA count. Forecast
  ratios to WL32 for up to four tokens were 0.80–1.00, 0.65–0.90
  and 0.70–0.95 when grid-limited. RTX 4070 Ti whole-sweep speedups
  against the original were 1.412×, 1.542× and 1.080×. WL35 reached
  1.3732× on nine boards, with nine repeatable regressions out of
  198. All nine occurred on complete or multiple tiles. Complete
  tiles already have an unpredicated path, and combining two tiles
  removes another source of parallel work.
- **WL38, frozen before fresh confirmation.** Retain WL35 for a
  single partial tile only. Predict 0.60–0.90 of time repeating a
  matrix and 0.65–1.00 cycling weights. Require 1.05× aggregate,
  no repeatable regression over 2%, and exact bytes with an intact
  output guard. Confirm the shared template on both formats.
- **Result.** Against `be4cf0f8b`, **1.3933×** over 90 changed cases.
  Two independent graph ABBA runs, ten event samples per arm with
  an untimed graph replay before each. Divide the mean of the two A
  medians by the mean of the two B medians. Aggregate geometrically.
  Columns below pair a repeating matrix with a rotation spanning at
  least 128 MiB of codes. Q4 gave 1.4404× repeating and 1.3248×
  rotating. Q8 gave 1.6120× and 1.2183×. For Q8 T1 on RTX 3090,
  10.22 to 5.35 us repeating and 11.54 to 8.18 us rotating.

| GPU | Q4 T2 | Q4 T3 | Q8 T1 | Q8 T2 | Q8 T3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GV100 | 1.671/1.716 | 1.560/1.617 | 2.108/1.652 | 1.790/1.673 | 1.624/1.641 |
| RTX 2080 Ti | 1.363/1.310 | 1.173/1.158 | 1.826/1.367 | 1.600/1.355 | 1.391/1.234 |
| RTX 3090 | 1.575/1.505 | 1.482/1.515 | 1.912/1.411 | 1.684/1.396 | 1.600/1.420 |
| RTX 4060 Ti | 1.548/1.110 | 1.511/1.178 | 1.889/1.045 | 1.739/1.053 | 1.615/1.057 |
| RTX 4070 Ti | 1.830/1.395 | 1.786/1.501 | 2.137/1.093 | 1.847/1.116 | 1.639/1.118 |
| RTX 4070 Ti SUPER | 1.440/1.183 | 1.376/1.297 | 1.961/1.273 | 1.714/1.313 | 1.570/1.318 |
| RTX 4090 | 1.297/1.226 | 1.303/1.336 | 1.532/1.047 | 1.145/1.054 | 1.071/1.057 |
| RTX 5070 Ti | 1.653/1.508 | 1.407/1.393 | 1.979/1.150 | 1.658/1.138 | 1.466/1.144 |
| RTX 5090 | 1.167/1.156 | 1.053/0.985 | 1.490/1.100 | 1.198/1.062 | 1.060/0.999 |

- **Scope.** The minimum was 0.9854× on RTX 5090 Q4 T3 rotating
  (5.317 to 5.396 us). Repeating this matrix gave 1.0531×.
  Across 180 unregistered cases including K3584 and padded rows,
  1.4297× with a minimum of 1.0188×. The 54 unchanged complete
  and multiple tile controls gave 1.0001×. All bytes and guards
  matched. The Q4 and Q8 A16 suites replay the partial widths with
  full CPU references and passed on RTX 4070 Ti.
- **Counters and decision.** Nsight Compute on RTX 4070 Ti shows
  Q8 T1 dropping from 3,211,264 to 1,167,360 warp instructions and
  78 to 40 registers per thread. Active warps rose from 42.9% to
  69.0% and DRAM throughput from 69.9% to 82.1% of peak. The
  instruction savings help more when the weight reads hit cache.
  Q4 T3 dropped from 3,043,328 to 2,084,864 instructions and
  4,352 to 24 static shared bytes per CTA. Transfer outside this
  board is based on paired time measurements. Keep the partial
  tile implementation, with existing shape routes and W1 kernels
  unchanged.
### W3L029. Remove one-slot expert job metadata traffic

When the R8 launch promises NT=1, each job's single
slot has the job's own ordinal. Both routing scans
assign slot and job prefixes in expert order. Preserve
the job_total guard because a width-one plan can
overlaunch, but derive begin and count directly after
that guard. Test prefilled and relocated banks with
realistic K widths, including short calls. Expect
1.05–1.15× if the dependency chain matters in decode.
Demand ≥1.05× on a group, exact bytes and guards, and
no repeated loss over 2%.

Pilot: direct slot ownership alone gave borderline
gains. The shipped one-token route has exactly top_k
jobs: top_k distinct expert IDs and top_k ≤ experts.
Optionally pass that host-known case through the
existing tokens field and skip the total read as
well. Keep a safe fallback for custom widths and
overlaunch. Compare gate/up and down separately,
including relocated planes and short-activation
work. The lane-geometry experiment was too small.

The pilot favored the fully static single-token
variant. Reserve NT=1 for T=1 explicitly at the
host calls, including a custom job_columns=1 plan,
so a multi-token call retains the general guard
and token lookup. Do not remove any checks when
the grid might contain extra jobs. Test direct
and relocated gate/down kernels plus the stronger
published short-down path.

A full schedule pilot produced modest gate/up gains
and a repeated loss on a 5070 Ti gate. Limit the
metadata change to the down projection. A 3090
short-down comparison was a one-event tick loss at
eight replays. Resolve it at higher timing precision,
including the separate four-lane short packer.
The general route still serves multiple tokens,
including custom one-column jobs.

Increasing replay counts confirmed a 2.5% loss
on one relocated Q4_K short pack. Check whether
retaining the total guard for all relocated banks
prevents it. If not, leave those banks entirely
unchanged. No codec or device-specific selection.

Keeping only the relocated total check did not fix the
3090 case. Reserve the shortcut for direct down banks
across the original device set. Retest against both
the existing and the faster published short pack.

The standalone path wins. The down kernel also has
a second mode for banks without a shared expert, when
the ticket grid fits. Test all direct down cases with
the real fused final-CTA sum and ticket reset, including
the stronger short pack, before accepting.

The fused pilot revealed repeat losses on Q4_0,
including short activation packs on Ada. This mode
still reloads job_total after the ticket atomic. Use
the exact same single-token grid guarantee for the
ticket target. Preserve all ticket ordering and reset
semantics. If the loss remains, leave the affected
family on its original route.

GridDim did not cure the fused short single-block
codec losses. Keep the original tail and constrain
the metadata shortcut to codecs that issue multiple
blocks in a single load, i.e. kSpan > 1. This covers
the K-quant branch, including Q3_K and the Q4_K
fragment layout. Recheck all five layouts in both
the standalone and fused modes with controls for
single-block codecs, relocated banks and gate/up.

Result. The direct multi-block down shortcut won
1.086× over stock across 630 GPU/shape pairs. The
standalone and fused groups averaged 1.089× and
1.083×. For K ≤ 512, also fold the W3L010 activation
packer into both sides. Under this stronger comparison
the overall gain is 1.074×, minimum 0.989×, and
every GPU's mean is at least 1.054×. No active pair
lost more than 2% twice. The stock comparison has
one 0.978× low. The 468 controls average 1.000×.
The low 0.976× Q4_0 control on a 2080 Ti had
identical machine instructions on both sides.

Tested Q3_K, Q4_K, Q4_K fragments, Q5_K and Q6_K,
K 256/512/768/1024/1536/2048/3072. Eight jobs
of one slot and 2048 output rows, four one-row
warps per CTA. Tested separate outputs and fused
ticket-combine outputs. Controls include relocated
banks, gate/up and the single-block Q4_0 and IQ4_NL
paths. Two ABBA runs of warm CUDA Graph replays,
nine samples per leg, on GV100, 2080 Ti, 3090,
4060 Ti, 4070 Ti, 4070 Ti Super, 4090, 5070 Ti,
5090. Byte identity and 64-byte end guards in all
1,278 pairs. Isolated kernel results only.

### W3L030. Resolve the expert lane geometry once

R8 uses row groups of 8, 16 or 32 lanes. Replace two
runtime integer divisions by a single bit position
and shifts, and use the same policy for an explicit
8/16/32 butterfly whose last three rounds are always
present. Keep the addition and store ordering. Compare
the individual and combined changes across weight
formats and slot counts. Predict 1.05–1.2× in short
expert projections. Require ≥1.05× for a GPU group,
byte equality, no repeated loss over 2%, and transfer
to the existing short down-projection optimization.

Result. Neither variant cleared the group gate.

### W3L031. Separate independent R8 integer accumulators

A single-scale R8 weight block performs eight dp4a
instructions against one dependent accumulator.
Compare two integer chains of four words with four
chains of two. Start the conversion bias exactly once
and join in integers before scaling. Even signed
eight-bit products of 32 values fit the available
range. No FP reordering. Predict ≥1.05× for long
single-scale projections if the dependency chain
dominates. Require exact bytes and guards, group
speed ≥1.05× and no repeated loss over 2%.

Result. Independent chains were flat. Rejected.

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

### CW14. Static plane strides for an accepted side draft

- Prediction frozen 2026-12-27 against be4cf0f8b. In a layer's move each
  participating thread divides its word index by a dynamic plane width and
  takes the remainder, for as many as four planes per batch row. A static
  plane stride folds these into shifts and masks. Count the same loads,
  stores, batches, heads and CTAs. Expect 0.6–0.9 times the original time
  for D256 (all current storage layouts) and D128 (BF16 and I8), keeping
  other layouts on the original loop. Preserve row order even when two
  batches have intersecting maps.
- Warm ABBA on the same buffers after a separate CPU copy check, seven
  replays per letter, two runs in reverse order. Include one and multiple
  batch rows, skipped rows, pages crossed and within-page copies, partial
  warps and more than a page of heads' worth of work. Require byte equality
  including guards. Aim for 1.05x geometric mean on at least two generations
  with no repeatable regression over 2% in the changed range.
- Follow-up frozen before a second trial. A fully suppressed row (one
  layer, one batch entry) had repeatable losses on several devices. Move
  the first negative check ahead of the layer index and skip the leading
  run of masked rows. Expect the same time or better on empty batches and
  preserve the original acceptance on active batches. Test all-masked
  batches of four and single entries on both small and wider layer sets.
- One more correction before validation. The generic D96 control measured
  a 3% loss at B1 after the second change. Restore that path exactly and
  keep the early exit on fixed widths alone. Expect unit ratio there.

The first prototype slowed down fully suppressed rows, and moving the early exit to the generic
case lost 3% on D96. The final version avoids both regressions. On nine GPUs the CPU oracle
matched every byte, including untargeted rows and guards, and the public operation tests passed
in a focused CUDA build. Tests include 115 layers, repeated graph replay, skipped rows, BF16 D96
and D128, and D128 I8. Each timed replay contains 96 launches. Individual short cases on
Blackwell gain less than 5%.

Synthetic CUDA graph ABBA against be4cf0f8b. Each letter is the median of seven replays after
warmup. Two runs reverse the order of the layouts or fan-ins. Speedup is (A1+A2)/(B1+B2) for the
isolated kernel, excluding host overhead. Per-board rows cover the active regime. Times and
ratios are geometric means across both runs. The minimum uses a single ABBA comparison.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 6.482 | 5.016 | 1.292× | 1.146× | 154/154 |
| RTX 2080 Ti | 5.011 | 3.833 | 1.307× | 1.161× | 154/154 |
| RTX 3090 | 4.872 | 3.755 | 1.298× | 1.130× | 154/154 |
| RTX 4060 Ti | 3.648 | 2.840 | 1.284× | 1.123× | 154/154 |
| RTX 4070 Ti | 3.607 | 2.807 | 1.285× | 1.128× | 154/154 |
| RTX 4070 Ti SUPER | 3.795 | 2.981 | 1.273× | 1.118× | 154/154 |
| RTX 4090 | 3.781 | 2.977 | 1.270× | 1.122× | 154/154 |
| RTX 5070 Ti | 3.394 | 3.094 | 1.097× | 1.014× | 127/154 |
| RTX 5090 | 3.520 | 3.222 | 1.092× | 1.013× | 125/154 |
| Active rows | 4.140 | 3.334 | 1.242× | 1.013× | 1330/1386 |
| Fully masked | 0.875 | 0.849 | 1.029× | 1.004× | 34/378 |
| Generic D96 | 2.478 | 2.478 | 1.000× | 0.992× | 0/252 |
### CW349. Stage only the fragments consumed by packed vision attention

Use the same Q/K/V staging schedule. Four passes stage 64 values per row and one extra pass
handles the D72 tail with its eight required zeros. D64 shared storage drops from 48 to 24 KiB
on a 64-row tile. D72 retains the original XOR addressing without copying unused packets. Padded
queries have no stores and their maxima are independent of real rows, so test only key validity
inside the score loop.

Compared every BF16 output byte with the parent on contiguous and interleaved QKV, plain and
uniform segments, including odd lengths and padded final query rows. Extended the public oracle
test for 15/31/63/65. A tighter 80-element D72 pitch and keeping all queries in registers were
inconsistent. Some short uniform launches are slower, including D64 with 32-row tiles on Volta.
Forced tile sizes include controls that the normal tile picker might not choose. No model
throughput claim.

Two warmed CUDA Graph A/B/B/A sweeps, median of seven replays per leg against the existing
packed attention kernel. Generated activations, 12 and 16 heads, one to 2304 tokens per segment.
Timing excludes segment preparation changed separately in CW323. The 16- and 32-row cases are
uniform. The 64-row cases include both ordinary and uniform attention.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 125.153 | 103.444 | 1.210× | 0.915× | 1153/1184 |
| RTX 2080 Ti | 98.852 | 66.281 | 1.491× | 1.017× | 1171/1184 |
| RTX 3090 | 17.891 | 14.622 | 1.224× | 1.003× | 1152/1184 |
| RTX 4060 Ti | 21.596 | 17.586 | 1.228× | 1.015× | 1161/1184 |
| RTX 4070 Ti | 15.248 | 12.508 | 1.219× | 0.990× | 1128/1184 |
| RTX 4070 Ti SUPER | 14.742 | 12.087 | 1.220× | 1.000× | 1134/1184 |
| RTX 4090 | 10.662 | 9.108 | 1.171× | 0.928× | 1052/1184 |
| RTX 5070 Ti | 12.348 | 10.335 | 1.195× | 0.993× | 1007/1184 |
| RTX 5090 | 7.872 | 7.010 | 1.123× | 0.914× | 901/1184 |
| All targets | 21.803 | 17.761 | 1.228× | 0.914× | 9859/10656 |
| D64, tile 16 | 16.475 | 10.787 | 1.527× | 1.000× | 1074/1080 |
| D64, tile 32 | 17.144 | 12.164 | 1.409× | 0.915× | 1028/1080 |
| D64, tile 64 | 23.436 | 18.791 | 1.247× | 0.998× | 3093/3168 |
| D72, tile 16 | 18.952 | 16.021 | 1.183× | 0.972× | 871/1080 |
| D72, tile 32 | 19.562 | 17.328 | 1.129× | 0.928× | 910/1080 |
| D72, tile 64 | 26.367 | 23.645 | 1.115× | 0.914× | 2883/3168 |

### CW22. Specialize four- and eight-head DSA score reductions

Frozen 2026-12-27. Specialize the power-of-two head count. The current kernel pays per-row
variable divides and a dynamic shuffle loop per pair of scores. Expect 0.55–0.9 times the
original time. Require exact results and at least 1.05× geometric speedup on two or more
generations.

Use the known head count to fold row division and the shuffle loop in the existing MMA kernel.
H1 showed a repeatable 3.7% loss and H2 repeated a 4% loss at 79 columns with 32775 keys on
GV100. Keep both dynamic. Other head counts retain the scalar fallback. The grid and dot product
order are unchanged.

Mistral 5 NemoChonk DSA, D128. Generated BF16 inputs with ring and shuffled paged storage, two
paired CUDA graph ABBA sweeps per GPU against be4cf0f8b. Each letter is the median of seven
replays after warmup. Speedup is (A1+A2)/(B1+B2) for the isolated kernel, excluding host
overhead. Per-board rows cover active calls. Geometric means include both sweeps. Minimum ratios
are single comparisons. Each replay uses 32 calls. Compare every FP32 score byte including
untouched stride padding and whole inactive columns. K2048, H1/2/4/8 with a 2017-key padded
control. Tested 1–79 columns and up to 32768 keys, with dynamic controls at H1 and H2.

The combined build passed the extended ninferno_dsa_test on nine GPUs. It checks BF16 and coded
KV, FP64 key normalization, selection and attention. No inference speed claim.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 197.845 | 187.649 | 1.054× | 1.011× | 162/200 |
| RTX 2080 Ti | 141.580 | 131.263 | 1.079× | 1.059× | 200/200 |
| RTX 3090 | 58.068 | 49.242 | 1.179× | 1.119× | 200/200 |
| RTX 4060 Ti | 45.935 | 38.528 | 1.192× | 1.155× | 200/200 |
| RTX 4070 Ti | 44.580 | 37.431 | 1.191× | 1.153× | 200/200 |
| RTX 4070 Ti SUPER | 43.088 | 36.484 | 1.181× | 1.149× | 200/200 |
| RTX 4090 | 40.992 | 34.719 | 1.181× | 1.149× | 200/200 |
| RTX 5070 Ti | 39.915 | 34.254 | 1.165× | 1.092× | 200/200 |
| RTX 5090 | 37.907 | 32.594 | 1.163× | 1.089× | 200/200 |
| Active | 59.178 | 51.330 | 1.153× | 1.011× | 1762/1800 |
| Control | 2.168 | 2.037 | 1.064× | 0.976× | 720/972 |
### WL69–84. Direct Q8 scale pairs and warp-owned code stripes

- Gap. Gemma 4 MTP verification uses a Q8G32 sliced-K contraction.
  At 16 warps, each warp stages one whole output row of codes but
  consumes a different 64-byte stripe across 16 rows. The block
  stages FP16 scale pairs separately and shuffles them inside each
  warp. The activations already belong to a single warp.
- Frozen on be4cf0f8b. Each warp copies its own striped codes, retaining
  the existing row XOR. Read aligned dword scales directly and use
  warp barriers between stages. Keep the CTA fence before the FP32
  reduction reuses the staging area. Preserve every dot and reduction
  order. Require exact output bytes and >=1.05x aggregate with no
  repeatable losses over 2% against both original pipeline depths.
- WL69–72. A single stage with shuffled or directly broadcast scale
  pairs averaged 1.073x or 1.085x locally. Four and eight warps and
  single-group calls missed the regression gate. Even for longer
  16-warp calls, K4096 cycling lost to the legal two-stage alternative
  on 4070 Ti (0.942x). The registered launcher uses one stage.
- WL73–83. Use two stages where they fit, one otherwise. This beat the
  registered kernel across all the tested multi-group calls but six
  cycling K4096 cases on 4060 Ti still lost to the alternative (0.978x).
  Restoring shared scale broadcasts, varying activation caching, dropping
  a warp fence and filling both slots up front did not resolve that loss.
- WL84. Restrict to at least three visits per double-buffer slot. Long
  16-warp registered RuntimeActive calls with complete weights take the
  new code. Smaller schedules, fused consumers and the SM70 SIMT bypass
  keep their existing paths. Predict 1.15–1.40x registered, 1.05–1.14x
  against two stages. The current calls have N1024, K8192 T5–16 and
  K16384 T7–8. This does not change policy selection.
- Results. Synthetic weights, reused or cycling at least 128 MiB. Two
  ABBA runs of warm CUDA graphs, ten replays per median. Geometric
  mean of per-run ratios. All 224 registered cases gave 1.2707x,
  minimum 1.0012x. Where two original stages fit, those 196 cases
  gave 1.1126x, minimum 0.9858x. Taking the lower ratio per case
  across both comparisons gives 1.1098x including 2080 Ti.

  | GPU | Reused | Cycling | Lower ratio | K8192 T16 cycling, us |
  | --- | ---: | ---: | ---: | ---: |
  | 2080 Ti | 1.1018 | 1.1010 | 1.1014 | 79.83 to 71.93 |
  | 3090 | 1.3343 | 1.3315 | 1.1494 | 21.87 to 15.85 |
  | 4060 Ti | 1.4417 | 1.0129 | 1.1138 | 35.07 to 34.58 |
  | 4070 Ti | 1.4097 | 1.1360 | 1.0785 | 29.12 to 24.97 |
  | 4070 Ti Super | 1.3887 | 1.0378 | 1.0877 | 17.13 to 16.08 |
  | 4090 | 1.5179 | 1.1644 | 1.1113 | 14.64 to 11.63 |
  | 5070 Ti | 1.3964 | 1.1595 | 1.0709 | 15.74 to 12.87 |
  | 5090 | 1.5430 | 1.4414 | 1.1694 | 14.01 to 8.58 |

- The 128 K4096 controls averaged 1.0004x. The 256 transfer cases at
  K6144, 7168, 10240 and 12288 averaged 1.2881x with minimum 1.0060x
  against a single original stage. Every output and guard matched.
  The public Gemma 4 Q8 shape suite passed on SM89 with FP64 checks,
  graph replays and injected corruptions. The K8192 T5/T16 probe
  passed synccheck and racecheck. At T16 reused, Nsight Compute
  measured barrier stalls of 17.86% for stock, 14.45% at two stages,
  and 1.53% for the new path. Dynamic shared memory rose from 50,176
  to 100,352 bytes at T16 where available.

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

### CW27. Normalize long DSA index key batches in independent warps

Frozen 2026-12-27. CW26 improved throughput for sustained writes but underfilled short grids and
regressed long paged writes on a fast device. Bundle four independent warp-columns per CTA and
test T512–32768 in both layouts. Amortize the CTA limit and the index loads, predict 0.6–0.9
times the original latency from T4096. Check partial CTAs. A failed trial stays out of dispatch.
Require exact results and at least 1.05× geometric speedup on two or more generations.

One warp normalizes a column in four 32-value slices. The four butterfly reductions and
left-to-right combination preserve the original order of floating point operations. Group four
independent columns per CTA. Shorter launches underfill the GPU. A single column per CTA lost on
paged keys and even the packed schedule lost at T1024, so retain the original layout for T below
2048.

Mistral 5 NemoChonk DSA, D128. Generated BF16 inputs with ring and shuffled paged storage, two
paired CUDA graph ABBA sweeps per GPU against be4cf0f8b. Each letter is the median of seven
replays after warmup. Speedup is (A1+A2)/(B1+B2) for the isolated kernel, excluding host
overhead. Per-board rows cover active calls. Geometric means include both sweeps. Minimum ratios
are single comparisons. All BF16 output buffers matched including untouched locations. Each
replay uses 96 calls, T from 1 to 32768, including 2047, 2048, 2049 and partial CTAs. Active
calls start at T2048.

The combined build passed the extended ninferno_dsa_test on nine GPUs. It checks BF16 and coded
KV, FP64 key normalization, selection and attention. No inference speed claim.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 11.874 | 6.551 | 1.813× | 1.575× | 40/40 |
| RTX 2080 Ti | 13.206 | 7.413 | 1.781× | 1.557× | 40/40 |
| RTX 3090 | 8.661 | 5.675 | 1.526× | 1.349× | 40/40 |
| RTX 4060 Ti | 12.277 | 7.733 | 1.588× | 1.475× | 40/40 |
| RTX 4070 Ti | 7.689 | 4.965 | 1.549× | 1.388× | 40/40 |
| RTX 4070 Ti SUPER | 7.321 | 4.687 | 1.562× | 1.475× | 40/40 |
| RTX 4090 | 4.777 | 3.194 | 1.495× | 1.349× | 40/40 |
| RTX 5070 Ti | 6.946 | 4.177 | 1.663× | 1.548× | 40/40 |
| RTX 5090 | 3.926 | 2.678 | 1.466× | 1.159× | 40/40 |
| Active | 7.918 | 4.946 | 1.601× | 1.159× | 360/360 |
| Control | 1.990 | 1.990 | 1.000× | 0.982× | 0/252 |
### CW359. Reuse each far-query FOLD phase over eight heads

The far-query transform in DFlash uses the same FP64 angle for all 32 heads of a row. A two-warp
CTA now computes each of the 64 phases once and applies it to eight heads. Four CTAs cover the
row. The launch, input and output buffers remain separate from the window and far attention
branches.

Compared every BF16 output byte against the production kernel for all 16 token counts, mixed
live widths, windows of 64, 512 and 4096 and positions up to 262140. Added a public mixed-length
seven-token FOLD case. An unqualified multiply-add contraction changed BF16 bits on SM120.
Forcing that order everywhere changed bits on earlier devices. The explicit second-coordinate
rounding follows the original code generation on the tested toolchains. Other compilers and
untested device generations need verification. Generated queries, no throughput extrapolation.

Two CUDA Graph A/B/B/A sweeps on nine GPUs against be4cf0f8b. Each leg is the median of seven
replays with 32 invocations per replay. Batches 1, 2, 4, 8, 16. Times cover the entire query
rotation, excluding the two attention branches and their merge.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 7.729 | 2.873 | 2.690× | 2.299× | 480/480 |
| RTX 2080 Ti | 7.463 | 2.328 | 3.206× | 2.594× | 480/480 |
| RTX 3090 | 6.981 | 2.055 | 3.397× | 2.844× | 480/480 |
| RTX 4060 Ti | 6.188 | 1.851 | 3.342× | 2.794× | 480/480 |
| RTX 4070 Ti | 5.395 | 1.639 | 3.291× | 2.758× | 480/480 |
| RTX 4070 Ti SUPER | 5.423 | 1.694 | 3.202× | 2.592× | 480/480 |
| RTX 4090 | 5.054 | 1.611 | 3.137× | 2.295× | 480/480 |
| RTX 5070 Ti | 5.338 | 1.637 | 3.261× | 2.743× | 480/480 |
| RTX 5090 | 5.076 | 1.529 | 3.319× | 2.709× | 480/480 |
| All targets | 5.994 | 1.874 | 3.198× | 2.295× | 4320/4320 |
| T1–4 | 5.415 | 1.637 | 3.308× | 2.409× | 1080/1080 |
| T5–8 | 5.724 | 1.797 | 3.186× | 2.299× | 1080/1080 |
| T9–16 | 6.453 | 2.048 | 3.151× | 2.295× | 2160/2160 |
### Scoring and numeric checks, 2026-12-27

Keep the FP32 update order, check every result bitwise and time CUDA graph
replays in ABBA order. Require at least 1.05x geometric mean throughput on
two architectures with no repeatable regression beyond 2% in the dispatched
band. Keep the original launch for unsupported geometry.

| ID | Regime | Counted change | Frozen time relative to current |
|---|---|---|---|
| BD07 | Qwen numeric checks H=2048,5120,8192 and padded logits 202048, 1,8,64 columns | Split the H/256-iteration serial scan across 256-word tiles. One vote per warp replaces the CTA barrier, at the same read volume. Check both lengths and all three exponent masks. | 0.1–0.80 at C<=8, 0.35–1.2 at C=64 |
| BD08 | Qwen, Gemma and dense target logprob, 131072, 202048, 262144 valid rows, C=1,8,32 | Unroll eight updates of the single-CTA online recurrence. Expose eight independent loads and the prefix of maxima, retain exact FP32 accumulation order. Amortize eight loop back edges and avoid 7/8 load waits. | 0.38–0.86 |
| BD09 | Qwen4 packed GDN gate, 16,32,48,64 heads, T=1,6,48,256,1024 | Map heads and tokens to thread and block coordinates to remove a runtime divide and multiply per pair of gates. Four transcendentals and bytes unchanged. | 0.75–1.03 |

**Transfer after the initial scoring study.** The finite scan confirmed
underfill at C=1,8 but lost up to 18% on 64 columns at H=8192. Try loading
four coalesced words per lane before voting. That cuts block and control
traffic fourfold. Predict 0.4–0.95 when at least four tiles are available.
For a single tile test 256 threads with one word each up to 16 total columns.
GDN lost 9% at 48 heads x 1024 tokens. Use the row grid only within 4096
elements at 16,32,48,64 heads, since above this point the original grid has
16 or more full blocks. Expect 0.90–1.02 in that band. Recheck boundaries.

**BD10 (scoring, same grid as BD08).** Each lane can compare a tile maximum
once to the prior maximum. For random inputs the chance of any new record in
a tile after j equal tiles is 1/(j+1). On a stable tile eliminate seven
control dependencies and evaluate all eight exponentials independently.
Retain BD08's exact update loop on changing maxima. Predict an additional
1.10–1.5x for the 131k–262k vocabs above. Include uniform and strictly
increasing segments as adversarial controls against baseline. Same acceptance.

**BD10 rejected.** Increasing logits lost 6–9% in early ABBA and random
cells did not improve over BD08. Recheck BD08 alone on all distributions,
and four words per lane for BD07 at all column counts including masked
boundaries. Predict 0.6–0.95 across distributions and 0.3–0.92 for H>=2048.

**BD07/09 integration controls.** For BD07 use device-scope relaxed stores from all
threads publishing a sticky 1, never a read-modify-write to mapped host
memory. Check valid, masked and multi-failure words in host-mapped
storage. Compare BD09 production template to the old gate on both sides
of 4096 elements and on untouched head counts. Keep previous acceptance
and predicted time bands.

#### Final measurements against be4cf0f8b

Each cell is one GPU, operation and shape. Times use CUDA events around
warm graph replays. A leg is the median of nine repetitions, 96
nodes for finite checks and the gate and three for scoring the full vocabulary.
A/B/B/A uses the mean for each side. Report the geometric mean across
distinct cells. BD07 and BD09 use the medians of three independent
ABBA runs per cell, including the first one. Controls on unchanged paths
are excluded from this table. Per-GPU columns show throughput ratios,
not times. CUDA 12.8 on SM70 and 13.4 otherwise.

| ID | Cells | GM before µs | GM after µs | GM speedup | Worst | ≥1.05x | GV100 | 2080 Ti | 3090 | 4060 Ti | 4070 Ti | 4070 Ti SUPER | 4090 | 5070 Ti | 5090 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BD07 | 405 | 6.844 | 1.797 | 3.809 | 1.013 | 404 | 3.571 | 3.381 | 3.733 | 2.956 | 3.597 | 3.657 | 3.975 | 4.539 | 5.331 |
| BD08 | 324 | 43.604 | 36.209 | 1.204 | 1.004 | 238 | 1.241 | 1.213 | 1.215 | 1.188 | 1.193 | 1.196 | 1.199 | 1.196 | 1.197 |
| BD09 | 252 | 1.053 | 0.990 | 1.063 | 1.003 | 187 | 1.059 | 1.099 | 1.071 | 1.064 | 1.075 | 1.064 | 1.063 | 1.040 | 1.035 |

- BD07 includes all three exponent masks with H=2048,3073,5120,8192,
  202048, C=1,8,64 and two rows. Four words per lane. Verify pending
  flags on mapped memory after stream sync, including simultaneous bad
  values and masked tails. The first fixture erroneously poisoned the
  first instead of the last word of the masked row. It was corrected
  before any results were used. At 202048x1 the original single block
  serialized 790 rounds. Its extreme ratio is not representative of
  ordinary hidden checks.
- BD08 uses random, flat and increasing segments and 17 padding rows.
  Every output matches the original bits. Random inputs averaged 1.25x
  and rising segments only 1.05x. BD10 was rejected.
- BD09 covers 16,32,48,64 heads including the 4096-element edge.
  24 heads and larger grids stay on the old algorithm. At 48x85 the
  first 2080 Ti run measured 0.876x with original legs 1.840/1.316 us.
  Independent repeats measured 1.048x and 1.042x. The speedup is modest
  and several cells fall short of the prediction or the 5% target.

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

### CW34. Bound Qwen4 QSA register tiles by the visible pool count

Frozen 2026-12-27. At up to 1024 visible pools, one thread can retain exactly one key. Use it
for all digits and ties. This cuts the unrolled 16-key register array and the extra tied-row
loads. Predict 0.65–0.9 of latency. Require exact results and at least 1.05× geometric speedup
on two or more generations.

Use the host-visible upper bound on the number of pools to reserve one or two register values
per thread in place of sixteen. Other envelopes use the existing kernel. The exploratory version
with four or eight values also improved the average but regressed repeated calls, including
0.944× at 4096 pools. It is excluded. No change to radix digits, histogram updates, stable tie
order, bitmap shape or the streaming implementation in #1799.

Qwen4 QSA. Synthetic row positions, valid lengths and scores on nine GPUs. Two paired CUDA graph
ABBA sweeps per GPU against #1799 (6bd6b3474e). Each letter is the median of seven replays after
warmup. Speedup is (A1+A2)/(B1+B2) for the isolated mask kernel, excluding host overhead.
Per-board rows cover active calls. Geometric means include both sweeps. Minimum ratios are
single comparisons. All words match both the predecessor and the CPU top-512 with a lower-index
tie break. 512–9137 pools. One and four requests. One, eight and 66 rows. Random, eight-valued,
all-zero, close and sparse scores. 20 launches per replay through 16 rows and six above. The
unchanged T66 N512 control on RTX 5090 reached 0.902× in a single measurement, despite identical
dispatch on both sides. There is no speed claim for controls.

The combined build passed the extended ninferno_qwen4_qsa_test on nine GPUs. It includes the
FP64 reference, a partial commit, invalid tail rows and the mask transitions. No inference speed
claim.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 10.196 | 8.919 | 1.143× | 1.052× | 330/330 |
| RTX 2080 Ti | 8.708 | 7.169 | 1.215× | 1.048× | 329/330 |
| RTX 3090 | 6.924 | 5.601 | 1.236× | 1.162× | 330/330 |
| RTX 4060 Ti | 6.050 | 4.893 | 1.236× | 1.172× | 330/330 |
| RTX 4070 Ti | 6.063 | 4.887 | 1.241× | 1.164× | 330/330 |
| RTX 4070 Ti SUPER | 5.153 | 4.203 | 1.226× | 1.136× | 330/330 |
| RTX 4090 | 5.142 | 4.192 | 1.227× | 1.138× | 330/330 |
| RTX 5070 Ti | 4.528 | 4.102 | 1.104× | 0.999× | 320/330 |
| RTX 5090 | 4.546 | 4.124 | 1.102× | 1.031× | 323/330 |
| Active | 6.134 | 5.151 | 1.191× | 0.999× | 2952/2970 |
| Control | 5.331 | 5.330 | 1.000× | 0.902× | 4/810 |
### CW395. Stage the split denominator and weights once for DFlash context attention

Use one warp to read up to two panels of split statistics for plain and window context
attention. Pair splits i and i+32 before the warp tree, round the products individually, and
publish the weights and denominator at a single block barrier. Keep the numerator FMA chain in
split order. The existing strided path remains available if a plan ever has more than 64 live
splits.

All BF16 output bytes compared against the original reducer before timing. Added public
fragmented cases either side of the panel boundary with sparse backing for a large envelope. The
plain and window calls use the same helper. These CUDA timings use the plain wrapper with
generated partials, outside the paged K/V reads. Direct attention without splits does not enter
the reducer. No end-to-end claim.

Two A/B/B/A CUDA Graph sweeps. Each leg takes the median of seven replays with 2 to 32 launches
depending on rows. Compared to be4cf0f8b at D64 Q64 and D128 Q32. Token counts 1, 2, 4, 7, 8, 9,
12, 16, batches 1, 2, 8. Covers short, extended and underfilled plans, including live lengths
smaller than the envelope. Timing includes count resolution and output stores.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 9.125 | 6.565 | 1.390× | 1.083× | 1632/1632 |
| RTX 2080 Ti | 10.646 | 6.659 | 1.599× | 1.088× | 1632/1632 |
| RTX 3090 | 7.346 | 4.872 | 1.508× | 1.060× | 1632/1632 |
| RTX 4060 Ti | 8.195 | 4.890 | 1.676× | 0.954× | 1621/1632 |
| RTX 4070 Ti | 5.956 | 3.707 | 1.607× | 1.231× | 1632/1632 |
| RTX 4070 Ti SUPER | 5.889 | 3.853 | 1.528× | 1.091× | 1632/1632 |
| RTX 4090 | 4.766 | 3.408 | 1.399× | 1.055× | 1632/1632 |
| RTX 5070 Ti | 5.516 | 3.722 | 1.482× | 0.999× | 1617/1632 |
| RTX 5090 | 4.303 | 3.179 | 1.354× | 0.993× | 1607/1632 |
| All targets | 6.583 | 4.385 | 1.501× | 0.954× | 14637/14688 |
| D64 Q64 | 7.272 | 4.669 | 1.558× | 0.978× | 7335/7344 |
| D128 Q32 | 5.959 | 4.119 | 1.447× | 0.954× | 7302/7344 |
### AV. Reduce an exact BF16 vocabulary winner as one word

- **Regime.** Tiled `ops::argmax` after the draft or greedy verification head (Gemma 4 MTP,
  Qwen4 and Qwen3.8). Full 248077/248320 rows and shortlist 131072, 1 to 16 columns.
  An Op after the head, outside the linear gap map. One use per proposed token on the
  Gemma 4 draft path (`src/models/gemma4/mtp_round.cu`), no assumed share of serving time.
- **Law.** A first warp reduction takes ten shuffles in five dependent rounds, each comparing
  floats and ids. The first warp repeats it over the warp winners. In the baseline
  `be4cf0f8b` tiled kernel (CUDA 13.2, -O3, cuobjdump), the first CTA barrier is at 0x590
  on sm_86 and sm_89 and 0x680 on sm_120a, 89 and 104 instruction slots from entry.
  `isa_facts.json` puts a dependent shuffle at 26, 27 and 31 clocks. At 485 CTAs of 16
  warps per full column, four schedulers per SM and the boost clocks in `gpu_facts.json`,
  the issue estimate to the barrier alone is 1.24 us on 3090, 2.00 on 4060 Ti, 1.18 on
  5070 Ti and 0.49 on 5090. The 496154 logit bytes at peak cost 0.53, 1.72, 0.55 and
  0.28 us when cold. No change to those bytes, launch cost, the barrier or the inter-CTA
  competition. A short call can be limited by the launch and the incumbent load.
- **Variant.** BF16 occupies the high 16 bits of the ordered score. Put the inverted tile
  offset below it. A single unsigned warp maximum replaces each reduction on sm_80 and up,
  five shuffle/max pairs on older devices. Keep the existing tiles and compare full ids at
  the atomic update. No extra storage or launch.
- **Prediction, frozen 2026-12-27.** Budget 25-40 slots to the barrier. Allow most of the
  saved issue to overlap memory and fixed costs. Ratios of new to old median Op time, both
  heads, with the shortest calls most exposed to launch cost:
  | Board | C=1,2 | C=4,8 | C=9,16 |
  |---|---|---|---|
  | 3090, 5070 Ti | 0.80-1.00 | 0.65-0.90 | 0.65-0.93 |
  | 4060 Ti | 0.85-1.00 | 0.80-0.95 | 0.80-0.95 |
  | 5090 | 0.88-1.00 | 0.75-0.95 | 0.72-0.95 |
- **A/B and gates, frozen.** ABBA, same compiler and flags, `ninferno_argmax_bench --shape
  full --cols 4`, both shapes and all columns above. Check aggregate 128/120 as controls.
  Require 1.05x or more on the geometric mean of full C=4,8,9,16 per board, at least half the
  minimum predicted saving per band with a positive lower bound, no repeatable regression
  over 2% elsewhere. Check misses against memory traffic, launch cost and the atomic tail.
  Require exact ids from `ninferno_argmax_test`, including NaN, signed zeros, infinities,
  ties across tiles, padded rows, stale cells and CUDA Graph replay. No serving speed claim.
- **Method.** RTX cards, Release, CUDA 13.4, ABBA vs `be4cf0f8b`. Each time is the mean
  of two runs per build. Each run reports its median. AY repeats this protocol.
- **A/B.** Op medians, us as in AY.

| GPU | Shape | 1 | 2 | 4 | 8 | 9 | 16 | max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3090 | full | 4.97 → 4.26 | 7.49 → 5.92 | 12.72 → 9.81 | 23.35 → 17.77 | 25.68 → 20.32 | 43.73 → 33.68 | 334.29 → 250.37 |
| 3090 | shortlist | 4.65 → 4.02 | 5.70 → 4.93 | 8.63 → 7.05 | 14.69 → 11.52 | 15.38 → 11.87 | 25.57 → 19.07 | 178.12 → 124.60 |
| 4060 Ti | full | 6.38 → 4.79 | 10.96 → 7.91 | 20.10 → 14.13 | 38.48 → 26.68 | 39.69 → 28.94 | 69.19 → 49.88 | 543.25 → 388.74 |
| 4060 Ti | shortlist | 4.35 → 3.52 | 6.82 → 5.33 | 11.82 → 8.98 | 21.77 → 16.23 | 22.49 → 17.44 | 38.51 → 29.58 | 276.42 → 210.40 |
| 5070 Ti | full | 4.41 → 3.85 | 6.96 → 5.59 | 12.22 → 9.79 | 22.79 → 18.28 | 24.13 → 19.80 | 41.52 → 33.76 | 320.11 → 258.68 |
| 5070 Ti | shortlist | 3.82 → 3.58 | 4.82 → 4.22 | 7.86 → 6.65 | 13.97 → 11.54 | 14.96 → 12.23 | 25.10 → 20.33 | 176.69 → 140.12 |
| 5090 | full | 3.67 → 3.33 | 4.13 → 3.81 | 6.62 → 5.58 | 11.93 → 9.72 | 15.57 → 15.50 | 25.48 → 26.61 | 187.26 → 207.52 |
| 5090 | shortlist | 3.45 → 2.81 | 3.51 → 3.22 | 4.70 → 4.22 | 7.03 → 6.08 | 8.15 → 7.73 | 12.12 → 11.70 | 73.55 → 75.53 |

- **Decision.** Keep the packed reduction only, supersede the grid by AY.
  Full C=4,8,9,16 geometric mean speedups were 1.293, 1.406, 1.236 and 1.088.
  Even so the 5090 lost at full C=16 (25.48 → 26.61 us) and C=128
  (187.25 → 207.52 us). The switch to 128 threads exposed too many competing tiles.

### AY. One 512-row tile for every multi-CTA argmax

- **Regime.** AV's BF16 reduction at every column count. Keep the same direct kernel at
  512 valid rows or fewer. Compare to `be4cf0f8b` and report AV separately.
- **Evidence.** AV failed its controls. In `ninferno_argmax_bench` ABBA on RTX 5090 the
  full head at C=8 took 11.93 to 9.72 us, but C=16 took 25.48 to 26.61, C=128 took
  187.26 to 207.52, and shortlist C=120 took 73.55 to 75.53. The corresponding wide
  calls gained on 3090 and 4060 Ti. The static counts to AV's barrier were 32 slots on
  sm_86 and sm_89, 42 on sm_120a (two above the estimate).
- **Law.** At C=9 the inherited rule quadruples the full head's CTA count per column
  from 485 to 1939 and doubles the shortlist's from 256 to 512. The warp reductions
  over logits cost the same. The second reductions, the contenders and their dependent
  reads of the incumbent multiply. On 5090 the time per extra full column in AV rose
  from 1.04 us (C=4 to 8) to 1.61 us (C=9 to 128). Check this explanation by changing
  only the tile count in that band.
- **Variant.** Remove both vocabulary exceptions. Keep the measured 512 threads, one BF16
  each. Four items per thread with 256 threads leaves 128 CTAs on the 170-SM 5090 for a
  single shortlist column. Four with 128 threads preserves the CTA count but leaves
  only six warps per SM on average there. No additional buffer or launch.
- **Prediction, frozen 2026-12-27.** At C<=8 expect AV's times within 3%. Extend its C=4
  to 8 slope at fixed tile size, allowing 15% for the grid tail, clock and cache. Median
  us, centers for C=9/16/128 full and C=9/16/120 shortlist:
  | Board | Full | Shortlist |
  |---|---|---|
  | RTX 3090 | 19.8 / 33.7 / 257 | 12.6 / 20.5 / 137 |
  | RTX 4060 Ti | 29.8 / 51.8 / 403 | 18.0 / 30.7 / 219 |
  | RTX 5090 | 10.8 / 18.0 / 134 | 6.5 / 9.8 / 58 |
  - For transfer to RTX 5070 Ti, allow the 5090's 2x bandwidth and 2.4x SM issue
    advantage (`gpu_facts.json`), 1.5-2.4x its times once launch is included.
- **Acceptance and refutation, frozen.** Same ABBA, columns, exact-id tests and
  per-board speed gates as AV against the original baseline. Require at least half the
  predicted saving at full C=16 and 128 on 5090. A repeatable regression over 2% in
  either head against baseline rejects the rule. Report any loss against AV too.
- **A/B.** Mean of Op medians, us. The last column is 128 for full, 120 for shortlist.

| GPU | Shape | 1 | 2 | 4 | 8 | 9 | 16 | max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3090 | full | 5.08 → 4.26 | 7.51 → 5.89 | 12.73 → 9.75 | 23.36 → 17.66 | 25.60 → 19.50 | 43.82 → 33.15 | 333.83 → 248.49 |
| 3090 | shortlist | 4.65 → 4.01 | 5.70 → 4.91 | 8.63 → 7.02 | 14.69 → 11.45 | 15.38 → 12.56 | 25.58 → 20.52 | 178.20 → 138.76 |
| 4060 Ti | full | 6.57 → 4.75 | 10.98 → 7.86 | 20.18 → 14.03 | 38.56 → 26.48 | 39.78 → 29.52 | 69.56 → 51.20 | 544.77 → 399.45 |
| 4060 Ti | shortlist | 4.35 → 3.50 | 6.83 → 5.30 | 11.83 → 8.93 | 21.81 → 16.15 | 22.53 → 17.98 | 38.55 → 30.64 | 276.75 → 218.79 |
| 5070 Ti | full | 4.41 → 3.87 | 6.96 → 5.56 | 12.22 → 9.76 | 22.77 → 18.22 | 24.18 → 20.39 | 41.53 → 35.05 | 320.17 → 269.98 |
| 5070 Ti | shortlist | 3.81 → 3.53 | 4.82 → 4.22 | 7.86 → 6.64 | 13.98 → 11.52 | 14.96 → 12.83 | 25.11 → 21.38 | 176.89 → 150.86 |
| 5090 | full | 3.67 → 3.28 | 4.15 → 3.81 | 6.63 → 5.59 | 11.96 → 9.72 | 15.60 → 10.80 | 25.52 → 17.82 | 187.76 → 129.80 |
| 5090 | shortlist | 3.45 → 2.81 | 3.52 → 3.21 | 4.71 → 4.22 | 7.05 → 6.09 | 8.16 → 6.67 | 12.17 → 9.80 | 73.86 → 57.05 |

- **Decision.** Keep vs the shipping baseline. Full C=4,8,9,16 geometric mean
  speedups were 1.316, 1.399, 1.218 and 1.319. Versus the rejected AV, the
  fixed tile gives back some aggregate speed on smaller boards, e.g. 3090 shortlist
  C=120 goes from 124.6 to 138.8 us, still below the original 178.2. No board or
  vocabulary lookup. NaN, signed-zero and cross-tile tie tests passed. Nsight
  Systems counted 71 tiled argmax launches on a Qwen3.8 27B MTP trace on 3090.

One sample on the 3090 during AY flagged software thermal slowdown at 55 C.
No sample flagged hardware thermal slowdown. The shuffle fallback below sm_80
has not been timed.

### BT01. Narrow the projected head's 1,024-way local top sixteen

- **Regime.** Qwen speculative top sixteen after a BF16 projection (linear_topk's
  projected route, draft.cpp). No projection-gap-map row for the selection. One
  CTA of 256 lanes for each 1,024 logits. The DFlash2 block uses 7–15 columns.
- **Law.** In 7cb3dbc3d CUB BlockMergeSort sorts all 1,024 64-bit keys to keep 16.
  Eight levels cross threads, each level handling all the discarded keys. A local
  ID takes ten bits and the score takes sixteen. A lane can sort four 16-lane
  lists in parallel and discard half of each pair after comparing against a
  reversed list. Ten shuffle rounds for the lists plus two bitonic merges of
  four rounds each and four more shared-memory levels of four rounds. At the
  26–31 clocks a shuffle in isa_facts.json, this gives 884–1054 shuffle clocks
  before overlap, plus four barriers. Shared scratch below 2 KiB. No new launch.
- **Prediction, frozen 2026-12-27.** At 202048 or 248320 rows and 8–15
  columns expect 0.30–0.80 times the original producer duration on the
  GA10x, AD10x and GB20x boards. The launch dominates 16 and 1,024 row controls.
- **Gate.** ABBA graph replays against 7cb3dbc3d, require at least 1.05x per target
  geometry and board and no repeatable regression over 2% elsewhere. Require exact
  64-bit keys against CPU ranking, including NaNs, signed zero, padding and ties.
  Report only the local producer and the reduction after projection.

### BT02. Merge the head's sorted candidate lists without a full sort

- **Regime.** The Qwen speculative selector merges groups of 32 lists of 16 scores.
  Q4 sliced-K writes an unordered list, other producers and merges write sorted ones.
  No linear gap-map row covers the shared selection epilogue.
- **Law.** The original 256-thread CUB block merge-sort sorts 512 keys on every
  pass and again on the final CTA, even with 2 live lists. Given two descending lists,
  the best sixteen are the pairwise maxima against the second in reverse order.
  Sort the bitonic result with four 16-lane exchanges, then merge up to four more
  levels. Each level drops half the keys. A 64-bit exchange needs two shuffles,
  20 pairs of them on the critical path, versus eight full-block rounds that
  include rank searches. For unordered input add ten comparison rounds in parallel
  per list. The last CTA takes the groups' sorted lists and can skip empty levels.
  No new memory outside the CTA, unchanged ticket and launch count.
- **Prediction, frozen 2026-12-27.** Relative to 7cb3dbc3d at 8 and 15 columns
  on GA10x, AD10x and GB20x, expect 0.30–0.80 times the original merge time for
  sorted inputs at 128/198/243, 1,940 and 3,880 lists, and 0.45–0.95 for
  unordered inputs at 8,192 lists. Include the ticket reset in both.
- **Gate.** As BT01, over the complete merge, exact FP32 values and ids against an
  independent partial sort. Test unsorted Q4, partial groups, and zero-filled tails.

### BT03. Rescan only colliding stripes of a DFlash2 logit column

- **Regime.** logits_top16 over Muse Glimmer's 202048 rows at 7–15 columns
  (proposal AL, #1626) and 248077 live rows over 248320 at T=3.
- **Law.** AL's variant 6 costs 116 instructions a row and 147 us at 202048 × 15.
  Instead take one winner and one upper bound per 512-way stripe. At most 15
  stripes can have a second row ahead of the sixteenth winner. With distinct
  uniformly distributed rows the expected number of collisions is at most
  120/512. Even the worst case rereads at most 15/512 of the rows. One warp
  assigned to each of 16 stripe winners can recover the sixteen best of the
  colliding stripe in order. A block-wide bitonic reduction finishes the call.
  Allow 15–40 instructions per row for two maxima and address generation, plus
  the two reductions and rescans. No extra launch or arena allocation.
- **Prediction, frozen 2026-12-27.** Warm graph runs, GA10x, AD10x and GB20x.
  Expect 0.20–0.70 of 7cb3dbc3d at the two long shapes (30–103 us for AL's 5090
  fixture). At 16 to 1,024 rows, expect 0.15–0.60 of the 16 × 8 barrier selection.
- **Gate.** ABBA as BT01. At least 1.05x on long shapes and no repeatable loss
  above 2% on 16, 997, 4000, 131072 or adversarial peaks at stride 512. Require
  exact ids and returned score bits against a CPU ranking. Include signed zeros,
  infinity, all ties, padding and unaligned columns. No serving speed claim.

### BT04. Direct argmax within one tile

- **Regime.** Up to 512 BF16 rows, including reduced candidate heads. This is
  the direct route left unchanged in AY. No claim that every head reaches it.
- **Law.** Ten CTA barriers over two 512-element shared arrays reduce a single
  full tile even for short columns. Use AY's one packed key, two warp reductions
  and one barrier. Sixteen shared words replace 1,024. The removed nine barriers
  cost at least 9 × 512 / 16 = 288 clocks at 16 threads per SM clock, before the
  dependent loads and comparisons. Expect 0.45–0.90 of 7cb3dbc3d at 16, 128 and
  512 rows on GA10x, AD10x and GB20x (frozen 2026-12-27).
- **Gate.** As BT01, for the direct kernel at one and 16 columns. Exact ids
  against CPU ordering and unchanged route above 512.

### BT05. Finish top-k on the stream, without a ticket

- **Regime.** The same partial lists as BT02. Launch the reduction to one list
  with one more kernel in place of the ticket reset, keeping graph node count.
  Save the ticket allocation, fences, atomic and broadcast on the tail CTA.
- **Law.** BT02's smallest tested case still needs a memset node, a device
  fence from each writing warp and an atomic round trip on the winning CTA.
  For up to 32 lists no intermediate store is needed. Above this, the last
  level reads the same number of lists as BT02 and the graph still has one
  dependent node. A fourth merge level can be needed for more than 32,768
  producer groups. Use the existing two buffers alternately.
- **Prediction, frozen 2026-12-27.** At 128/198/243 groups expect 0.6–0.95
  times BT02's time, 0.8–1.05 at 1940/3880/8192 on all five architectures.
  Require BT02's original gate and at least 1.05x vs BT02 on the geometric
  mean at 128/198/243 groups without a repeatable regression over 2%.
  Compare all IDs and scores to the host partial sort, ABBA, T=8 and 15.

### BT06. Compress a stripe's best two scores

- **Regime.** BT03's BF16 scan. The Turing strided fixture kept only a 5%
  gain versus AL. Ties are common in this fixture.
- **Law.** The 64-bit max/min/max chain takes at least two compare and two
  select instructions per operation. Within one stripe of 512-way interleaving,
  16-bit offsets cover columns up to 33,554,432 rows. Pack a BF16 score and
  the inverted offset into one unsigned word, reconstruct the full ID only
  before the first top-sixteen merge. Keep the wide scan beyond this range.
- **Prediction, frozen 2026-12-27.** ABBA vs BT03 at 202048 × 15 (random,
  strided) and 248077 × 3. Expect 0.60–0.90 of its time on sm_70 to sm_89,
  0.80–1.02 on sm_120. Require at least 5% gain at the former architectures
  on the geometric mean of these three calls and no repeatable regression
  over 2% elsewhere. BT03's controls and byte tests still apply.

### BT07. Two logits per lane for the tiled argmax

- **Regime.** AY's 512-row BF16 tile. The score transform and tie rule stay.
  Pack aligned pairs of consecutive rows for columns with an even physical
  stride. Keep the scalar single-tail load, and AY for unaligned columns.
- **Law.** Half as many warps consume the same bytes and only one of every two
  values reaches the warp max. One load per two logits cuts the load and
  address issue in half, but data conversion still processes both and the
  grid has the same number of CTA winners. No new scratch or launches.
- **Prediction, frozen 2026-12-27.** ABBA vs AY, rows 131072, 202048 and
  248077/248320. At C=1,2 expect 0.90–1.15 of AY, at C=8,16 and 128
  0.75–0.98. Require exact ID on ties and tails, 1.05x or better on the
  latter widths and no repeatable loss over 2% on either head, GA10x,
  AD10x and GB20x. Reject the rule if the smaller grid loses the short case.

### BT08. Fold the single-stripe top sixteen into the same reduction

- **Regime.** Up to 512 rows, where BT06 loses up to 9% of BT03. Each lane
  has at most one key. There can be no collision.
- **Law.** Bypass the second maximum, the two shared arrays for runners and
  finalists, and the two block barriers for detecting collisions. The same
  sort and five half-warp merges suffice. Above one stripe keep BT06.
- **Prediction, frozen 2026-12-27.** At 16, 128 and 512 rows by T=1 and 16,
  expect 0.80–0.98 times BT06 on Volta through Blackwell. Require a geometric
  mean speedup of 1.05x over BT06 on the six cases and no repeatable regression
  over 2% on long heads. Exact scores and IDs, ABBA as BT03.

### BT09. Four consecutive logits per lane for tiled argmax

- **Regime.** BT07's even, aligned BF16 columns, where the head stride
  allows a single 8-byte load. At C=1, latency can dominate issue rate.
- **Law.** Halve the warp count and load instructions again. Four logits
  still need four score transforms, and halving the block to four warps can
  expose load latency. Keep the two-wide route as a control.
- **Prediction, frozen 2026-12-27.** At C=8–128, 0.70–0.95 times BT07 on
  GA10x, AD10x and GB20x. At C=1–2, 0.90–1.25. Require at least 1.05x over
  BT07 on the wide cases and no repeatable loss over 2% at C=1–2 to
  replace the latter there. ABBA, exact IDs, same three heads as BT07.

### BT10. Direct argmax with only active warps

- **Regime.** BT04's single tile up to 512 rows. With 16 rows, 15 of the
  16 warps contribute only the empty key.
- **Law.** With at most 32 logits, one warp max suffices. Through 128 logits,
  four warps suffice. This saves the whole barrier on the first path and
  three quarters of its warp issue on the second.
- **Prediction, frozen 2026-12-27.** At C=1,16 expect 0.70–0.95 of BT04 at
  16 rows, 0.85–1.0 at 128 and unchanged at 512, Volta through Blackwell.
  Require a 1.05x geometric mean speedup on the changed cases and no
  repeatable loss over 2%. Exact IDs and ABBA as BT04.

### BT11. An aligned 16-byte argmax load

- **Regime.** BT09's four-wide CTA can issue half as many loads with
  eight-wide vectors, leaving two warps per tile. The physical stride
  must be divisible by eight BF16 elements. The scalar tail stays.
- **Law.** A 128-bit load fills a cache line with eight threads. Only
  two warps reduce 512 scores, against four in BT09. The extra local
  comparisons can lengthen the path of a single column.
- **Prediction, frozen 2026-12-27.** At C=8–128, 0.80–1.05 times BT09 on
  GA10x, AD10x and GB20x. At C=1–2, 0.95–1.30. Keep only with 1.05x
  over BT09 on the wide cases and no repeatable regression over 2%.
  ABBA and bitwise ID checks as BT09.

### BT12. Striped tiled argmax without an alignment requirement

- **Regime.** The odd physical stride control fell up to 12% behind AY when
  lowering to one item with an atomic initial load. Pair and quad loads need
  alignment. Four rounds with 128 threads cover the same 512 rows regardless
  of the base address and column stride. Neighboring lanes read neighbors.
- **Law.** A single tile issues four times as many warp loads as BT09 but
  reduces the same number of warp winners. At fewer than 256 tiles retain
  the scalar route. At one column keep the shorter two-wide reduction on
  aligned heads because BT09 lost 3–5% on some one-column heads.
- **Prediction, frozen 2026-12-27.** At 131069 live rows over 131073,
  T=3–16, expect 0.60–0.90 of AY. Require 1.05x or better and exact IDs.
  Check the 1–2 column controls and the 8–128 column cases of BT09 by ABBA.

### BT13–15. M64 producer reductions

- **Regime.** BT13 Q4 with a row-to-global-ID map, BT14 Q8 including its
  two 64-row passes over 128 rows, BT15 row-scale FP8. Each producer warp
  reduces 64 floats from the shared score tile, with up to 16 previous
  winners in the Q8 case. Compare against 7cb3dbc3d, excluding the merge.
- **Law.** Per warp, form four independent lists of 16 keys and reduce with
  two bitonic merges followed by one optional merge with the previous
  winners. About 10 + 4 + 5 (+ 4) compare rounds versus full warp sorting.
  Removing the sort scratch shrinks the shared union only when its reduction
  storage dominates. At K=5120 a short epilogue may not move the full time.
- **Prediction, frozen 2026-12-27.** Q4, Q8 and FP8 at T=32,64,96,128,
  AD10x and GB20x. Expect 0.88–1.02 times baseline per whole producer.
  Require the geometric mean at least 1.05x on each changed type and no
  repeatable loss over 2%. Check every partial key, including mapped IDs,
  ties and masked rows, with paired graph timings. Reject arithmetic-only
  savings if the full producer misses this gate.

### BT16. Select the epilogue for M64 from tile geometry

- **Regime.** BT13–15 lost up to 17% at Q8's 112 × 64 schedule and 3–4%
  in the many-warp, small-column schedules. Keep the existing CUB epilogue
  with a BF16 activation tile smaller than 16 KiB, or a two-pass producer.
  Above that boundary, 64 or more columns share eight reducer warps. Issue
  one pair of adjacent scores per lane and publish from sixteen lanes.
- **Law.** With at least eight output columns per reducer warp, the cost of
  sorting instead of pruning repeats eight or more times. Avoid extending the
  already long critical path of small tiles. Use the same rule for all formats
  and all architectures. The key and scratch type are selected at compile time.
- **Prediction, frozen 2026-12-27.** At T=64,80,96,128 and T=88 (FP8) expect
  0.80–0.99 times baseline on Ampere/Ada, 0.89–1.02 on Blackwell. Require
  1.05x per changed format on the geometric mean across devices and no
  repeatable loss over 2%. ABBA as BT13, with unchanged schedules as controls.

### BT17. Overlap the atomic incumbent read with the tile reduction

- **Regime.** BT12's low-grid control and one-column comparisons still
  vary by 2–8% around AY. The final warp waits for the incumbent cell
  after its block has already finished the maximum.
- **Law.** Read the incumbent from lane zero before the local maximum.
  One relaxed atomic load per block as before. A compare-exchange validates
  the incumbent or returns a newer winner. The intervening tile reads and
  warp reductions can overlap that first round trip. A stale incumbent can
  cause an extra compare-exchange on the first launch.
- **Prediction, frozen 2026-12-27.** At 997 × 3, 4000 × 8 and long heads
  with one column, expect 0.80–1.02 times AY. Require exact IDs with stale
  cells, at least 1.05x on long single-column heads and no repeatable loss
  over 2% elsewhere against AY. Same ABBA controls as BT12.

### BT18. Reuse Q4's mapped row IDs across reducer columns

- **Regime.** BT16's Q4 at 80 columns lost 3.4% on a 5070 Ti, in line
  with BT13. The short head has exactly 131072 rows, a multiple of 64.
  Each reducer warp consumes the same two IDs per lane for every column.
- **Law.** Read two consecutive warp spans of mapped IDs once before the
  loop. With 8–16 columns per warp this saves 14–30 loads if the compiler
  did not hoist the bounds-checked reads and eliminates the row predicate.
  Apply only to the single-pass tiled reduction from BT16.
- **Prediction, frozen 2026-12-27.** At T=64,80,96,128 expect 0.85–1.02
  times the original Q4 producer on Ampere/Ada/Blackwell. Require BT16's
  gate on this producer, including no repeatable regression over 2%.

### BT19. Restrict BT16 to complete 32-column groups

- **Regime.** BT18 left a repeatable 3% loss in Q4 at 80 columns. The
  80-column schedule has ten lists per reducer warp, between groups of
  four. Retain the old sort on partial groups for all formats, and on
  architectures without native BF16 MMA, where BT16 averaged 1–3%.
- **Law.** Keep BT16 where each reducer warp has two to four complete
  groups of four lists. This restriction is an empirical guard from the
  schedule sweep, not a causal account of the regression. Keep the
  original Q4 addressing. No runtime host or model name is consulted.
- **Prediction, frozen 2026-12-27.** At T=64,96,128 (88 instead of 96
  for FP8's 96 × 128 schedule), expect 0.80–0.99 times baseline on native
  BF16 MMA. Require 1.05x per changed format on the geometric mean across
  devices and no repeatable loss over 2%. Check BT16 controls unchanged.

### BT20. Scalar control for an unpaired single column

- **Regime.** BT17 lost 8% on an odd-stride alternating single column
  and 12% at 202048 × 1 on a V100, both repeated. With multiple columns
  both the vector path and striped scan were substantially faster.
- **Law.** A dependent local comparison plus the software warp max leaves
  little room to hide the extra atomic retries. For one column use the
  paired load only with a hardware warp max and an even physical stride.
  Otherwise use the scalar route with the earlier read.
- **Prediction, frozen 2026-12-27.** At 131069, 131072, 202048 and 248077
  rows with one column, expect 0.85–1.02 times AY. Require no repeatable
  loss over 2% in the controls, exact IDs on changing winners, and BT17's
  speedup on long multi-column heads.

### BT21. Test one-column quad loads with overlapped incumbent reads

- **Regime.** BT20's scalar fallback still lost 4–9% against AY on
  unpaired heads. A single column has no next column to misalign.
- **Law.** BT09's four-wide control at one column predated the relaxed
  atomic read overlap. BT17 may hide its longer dependency chain. Select
  solely on the start pointer, the spacing between columns if any, and
  the grid size. No generation test.
- **Prediction, frozen 2026-12-27.** At one column expect 0.75–1.05
  times AY on 131069, 131072, 202048, 248077. Require exact IDs with both
  stable and changing winners and no repeatable regression over 2%.

### BT01–21. A/B and decisions, 2026-12-27

**Method.** Same GPU, same process and stream, baseline 7cb3dbc3d including
AY. Compile the two production CUDA kernel and launcher bodies into separate
namespaces. A small tensor adapter supplies the device addresses and extents
for the isolated calls. ABBA, CUDA events, one warm graph replay per arm,
then the median of seven replays of 12 calls each. For M64 the corresponding
counts were five and two. Speedup is the sum of the two A medians divided
by the sum of the two B medians. Inputs are synthetic at production dimensions.
Each reported cell is a GPU, fixture and shape, not a separate optimization.

**What survived.**

- BT01 averaged 5.27× on the long 8–15-column fixtures, faster than the
  1.25–3.33× forecast. Shared scratch is exactly 2 KiB. Each final key was
  checked against an independent host partial sort.
- BT02 averaged 2.45× on the 12 merge fixtures. BT05 added 1.36× over BT02
  at 128–243 lists, including four cells below 1.05×. Keep BT05 and remove
  the ticket, its reset and the workspace counter. At 32,769 groups the
  old two-level limit cannot represent every finalist. Test the new path
  against the CPU sort alone there, including a partial final list.
- BT03 averaged 3.33× on heads with 202048 or more live rows. Its strided
  2080 Ti case was only 1.051×. BT06 improved long scans but regressed
  below 513 rows. BT08 restored that regime, averaging 1.135× over BT06.
  Retain the wide scan beyond 33,554,432 rows, where a 16-bit stripe offset
  no longer suffices. Test the 16 largest scores at the end of a 33,554,592-row column.
- BT04 averaged 1.61×. At eight or more columns on long heads, BT07
  averaged 1.69× over AY and BT09 added 1.40× over BT07. Keep the two-wide
  path for a 4-byte alignment, the four-wide path for an 8-byte alignment,
  BT12's striped loads otherwise. Keep the scalar path for fewer than 256
  CTAs. BT10 gained only 4.2% on the short head geometric mean. BT11 lost
  5.6% at 131072 × 1 on Ada. Both removed.
- BT17 overlaps a relaxed atomic read with the reduction. A test alternating
  the winning row on every launch exposed an 11% loss on GV100 at 202048 × 1
  with two-wide loads. BT20's late-read scalar fallback still lost up to 9%.
  BT21 removes the generation test: when there is no second column the stride
  cannot misalign it. Include both stable and alternating inputs in the table.
- BT13–15 removed full sorts but cost up to 17% on an entire Q8 producer.
  BT16 removed the small tile regression. BT18 failed to fix Q4 at 80
  columns on the 5070 Ti (0.970× and 0.973×). Reject BT18. BT19 changes
  only native BF16 MMA, single-pass schedules with complete 32-column
  groups and at least 16 KiB of BF16 activation tile. Keep the original
  sort elsewhere, including the two-pass 128-row Q8 schedule. This is a
  measured boundary. The 80-column regression has no proven cause.

**Final speedups.** Geometric mean of individual comparisons per card.
Projected is the 1,024-way selector after projection. Merge includes all
levels, including the baseline reset. Logits is the entire DFlash2
`logits_top16` kernel. Direct and tiled max are separate `argmax` regimes.
Q4, Q8 and FP8 are the entire 5120-wide M64 producers, excluding the
subsequent merge. Their changed schedules are 64, 96 and 128 columns
(88 columns in the 96 × 128 FP8 schedule). A dash denotes no measured
change in that cell.

| GPU | Projected | Merge | Logits | Direct max | Tiled max | Q4 | Q8 | FP8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Quadro GV100 | 3.52 | 2.77 | 4.36 | 1.56 | 1.40 | — | — | — |
| 2080 Ti | 6.02 | 2.92 | 4.49 | 1.58 | 2.09 | — | — | — |
| 3090 | 3.94 | 3.00 | 4.83 | 1.67 | 1.67 | 1.15 | 1.13 | 1.15 |
| 4060 Ti | 4.19 | 3.25 | 4.77 | 1.65 | 1.91 | 1.13 | 1.10 | 1.11 |
| 4070 Ti | 4.06 | 3.10 | 4.88 | 1.64 | 1.69 | 1.13 | 1.18 | 1.14 |
| 4070 Ti SUPER | 3.92 | 3.06 | 4.59 | 1.63 | 1.67 | 1.13 | 1.19 | 1.16 |
| 4090 | 3.63 | 2.79 | 4.77 | 1.58 | 1.38 | 1.15 | 1.17 | 1.15 |
| 5070 Ti | 4.16 | 3.54 | 12.86 | 1.52 | 2.00 | 1.05 | 1.07 | 1.05 |
| 5090 | 3.73 | 3.37 | 12.89 | 1.62 | 1.39 | 1.06 | 1.08 | 1.06 |

**Examples on RTX 5090, microseconds per call.** The 202048 × 15 random
BF16 fixtures took 39.535 → 7.864 for projected selection, 276.951 → 18.099
for logits top sixteen and 8.368 → 4.123 for tiled argmax. At 128 columns
the mapped Q4 producer took 1206.832 → 1118.752, Q8 2164.176 → 2013.664 and
FP8 2059.752 → 1886.760. These scopes overlap: do not add them or infer
end-to-end generation speed.

Of 1,179 paired comparisons, 1,160 reached 1.05×. The projected selector
passed 270/270, merge 108/108, logits 270/270, direct argmax 54/54 and
tiled argmax 400/414. The latter includes 155/162 when the winning row
changes at every replayed node. M64 passed 20/21 for Q4, 20/21 for Q8
and 18/21 for FP8. All 63 changed M64 cells were faster. The two measured
losses over 2% were the 4090's odd 131069-row head at one column, 0.978×
stable and 0.975× alternating. A separate ABBA repeat returned 1.000×
and 0.983×. The table keeps the first run. Treat this case as unresolved
below the 5% improvement threshold.

**Checks.** CPU partial sorting covers NaNs ranking with negative infinity,
signed zero, tied IDs, padding, a single winning stripe, odd column strides,
the 513-row boundary, sorted and unsorted partial lists, and tails. The M64
timing harness compares all partial keys to the previous implementation.
The correctness tests use the separate host oracles in `ninferno_argmax_test`,
`ninferno_logits_top16_test`, `ninferno_dflash2_generic_routes_test` and
`ninferno_linear_topk_test`. The latter also checks zero ties over 3, 64
and 128 columns including mapped Q4 IDs. No timings are taken at dispatch.
### WL03. Native integer reductions for GGML q8_1 vector activations

- Gap: Family::GgmlVec, the 32-value group quantized before a vector
  product. Both its absolute maximum and sum take five shuffle and
  arithmetic pairs. On sm_80+ reduce nonnegative float encodings as
  unsigned integers, and signed int8 codes as integers. All partial
  sums are exact integers below 4096. Preserve NaN handling, d,
  roundf, clipping, zero groups, PDL and layout. Earlier SMs keep
  their existing reduction.
- Frozen 2026-12-27. Expect time ratio 0.65–0.95 across K2048–16384,
  T1–8. Require exact codes and half2 scales and sums, >=1.05x
  geometric mean with no repeatable loss >2% where changed. Compare
  against be4cf0f8b via warm graph ABBA.
- Result 2026-12-27. The SM80+ branch was timed on 3090, 4060 Ti,
  4070 Ti, 4070 Ti Super, 4090, 5070 Ti and 5090. Each GPU ran 51
  shapes twice. Each A or B is the median of ten warm graphs of 32
  launches. Geometric mean 1.097x (time ratio 0.912), 713/714 above
  1.05x, minimum 1.049x on 4090 K11008 T8, worst individual pair
  1.047x. On 5090 K5120 T4 the first run took 1.024 versus 0.896
  microseconds. The 204 GV100 and 2080 Ti controls averaged 1.002x.
  These are standalone quantizations using synthetic BF16 values.
- The first harness aligned the scale base to 128 bytes. This changed
  the offset in nine small, odd-width cases. The results above use the
  corrected second series with the kernel's 16-byte layout. The code
  and scale planes agreed in all comparisons.
  The independent test includes strided input, half-way ties, entirely
  zero blocks and both signs of a sum exceeding the binary16 range.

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

### CW402. Prepare both FOLD branch weights in parallel

Stacked on CW359. During the final merge of the window and far memories, one warp prepares each
set of split statistics. Share both sets across the 128 output channels after one barrier. Each
branch retains the original log normalization and numerator and denominator FMA order. The plan
selects 32 or 64 keys per tile and at most 64 splits per branch.

All BF16 output bytes compared against the parent. Synthetic partials include entirely empty far
rows and interleaved empty splits, mixed valid columns, alpha 2 and 1.625. Added public BF16 and
INT8 FOLD cases. An earlier warp-per-output-group version slowed 257-entry lists down to 0.675×.
The new implementation gives each branch its own warp instead. Very short or empty controls can
still be slower. This measures the merge only.

Two CUDA Graph A/B/B/A sweeps on nine GPUs. Median of seven replays per leg, 2 to 32 launches
depending on rows. Token counts 1, 4, 7, 8, 9, 12, 16, batches 1, 2, 8 and windows 64, 256,
1024. Lengths are nominal first-row lengths. Other rows include ragged and near-empty cases. The
largest envelope is 262144.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 12.961 | 9.316 | 1.391× | 1.000× | 1382/1386 |
| RTX 2080 Ti | 12.401 | 9.113 | 1.361× | 1.076× | 1386/1386 |
| RTX 3090 | 8.401 | 6.628 | 1.268× | 1.009× | 1363/1386 |
| RTX 4060 Ti | 9.474 | 6.424 | 1.475× | 0.977× | 1370/1386 |
| RTX 4070 Ti | 6.896 | 4.902 | 1.407× | 1.000× | 1374/1386 |
| RTX 4070 Ti SUPER | 6.836 | 5.010 | 1.364× | 0.991× | 1376/1386 |
| RTX 4090 | 5.609 | 4.412 | 1.271× | 1.000× | 1339/1386 |
| RTX 5070 Ti | 6.838 | 4.852 | 1.409× | 0.953× | 1223/1386 |
| RTX 5090 | 5.930 | 4.043 | 1.467× | 0.906× | 1249/1386 |
| All targets | 8.019 | 5.822 | 1.377× | 0.906× | 12062/12474 |
| 0 or 33 | 4.949 | 4.239 | 1.167× | 0.906× | 3064/3402 |
| 257 boundary | 6.802 | 5.005 | 1.359× | 1.008× | 1133/1134 |
| Other 255–513 | 7.108 | 5.196 | 1.368× | 0.949× | 3360/3402 |
| Over 513 | 13.139 | 8.353 | 1.573× | 0.977× | 4505/4536 |

### CW28. Use two key tiles per block for small DSA score grids

Frozen 2026-12-27. At decode or when groups are scarce, the 8-key-tile CTA results in only 5–64
blocks. Try scheduling just one key tile per block up to N65K and reusing no data across tiles.
Predict latency 0.3–0.9 times CW23 for short calls in the small grid, before saturation, higher
on long calls. Decide the grid threshold using the first sweep and run a separate validation on
new lengths. Require exact results and at least 1.05× geometric speedup on two or more
generations.

The multi-tile kernel can leave most of the machine idle at decode. For small grids only, issue
one block per 128 keys when the original grid has at most 16 blocks, using the same MMA, head
reduction, slots and output order. The initial unguarded experiment regressed at 65535 keys. At
32 blocks the single-tile version also slowed padded controls by up to 33%. Exit before the
first barrier if all positions in the panel are inactive. Padded cases in the final changed path
were within 2% across both trials. The unchanged larger-grid control showed up to 3.3% movement
across paired ratios. Retain the eight-tile kernel for larger grids and calls beyond one query
panel.

Mistral 5 NemoChonk DSA, D128. Generated BF16 inputs with ring and shuffled paged storage, two
paired CUDA graph ABBA sweeps per GPU against CW23. Each letter is the median of seven replays
after warmup. Speedup is (A1+A2)/(B1+B2) for the isolated kernel, excluding host overhead.
Per-board rows cover active calls. Geometric means include both sweeps. Minimum ratios are
single comparisons. Each replay uses 32 calls. Compare every FP32 score byte including untouched
stride padding and whole inactive columns. K2048, H1/2/4/8 with a 2017-key padded control.
Tested 1, 2, 4 and 8 sequences at new lengths up to 13849. The two sweeps use opposite cache
layouts.

The combined build passed the extended ninferno_dsa_test on nine GPUs. It checks BF16 and coded
KV, FP64 key normalization, selection and attention. No inference speed claim.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 57.529 | 17.053 | 3.373× | 3.051× | 224/224 |
| RTX 2080 Ti | 30.138 | 9.479 | 3.179× | 2.792× | 224/224 |
| RTX 3090 | 22.950 | 7.596 | 3.022× | 2.707× | 224/224 |
| RTX 4060 Ti | 16.873 | 5.848 | 2.885× | 2.427× | 224/224 |
| RTX 4070 Ti | 17.159 | 5.710 | 3.005× | 2.562× | 224/224 |
| RTX 4070 Ti SUPER | 17.740 | 5.829 | 3.043× | 2.788× | 224/224 |
| RTX 4090 | 17.593 | 5.829 | 3.018× | 2.771× | 224/224 |
| RTX 5070 Ti | 13.544 | 4.755 | 2.849× | 2.376× | 224/224 |
| RTX 5090 | 13.944 | 4.937 | 2.824× | 2.354× | 224/224 |
| Active | 20.637 | 6.838 | 3.018× | 2.354× | 2016/2016 |
| Control | 14.973 | 14.934 | 1.003× | 0.968× | 113/4464 |
### WL54–67. Keep each BF16 selector warp's K slice private

- Gap. The BF16 selector at N256 K5120 T1–76 stages 16 disjoint
  64-value slices. Every warp copies other warps' operands. The CTA
  waits twice per group. Original depth two takes 96 KiB, so a device
  below this opt-in limit uses a single stage.
- Frozen on be4cf0f8b. Preserve the FP32 partial order, BF16 MMA order
  and exact output. Require >=1.05x aggregate with no repeatable losses
  over 2% against the registered schedule and its legal one-stage
  alternative. Initial hypotheses covered both 8- and 16-warp slices.
- WL54–56. Direct fragment loads, unrolled or plain, were predicted to
  need 0.65–1.00 of stock time. These made too many partial transactions
  (0.67–0.76x local). Retain vectorized asynchronous copies.
- WL57–61. Give each warp its own copies and ring, with warp barriers.
  A CTA barrier before overwriting stages with partials remains. Try
  one or two K64 buffers, also two K32 buffers to raise occupancy. The
  smaller pair with parity unrolled reached 1.222x at 16 warps. Eight
  warps missed the no-regression gate, so retain that path. WL62's full
  loop unroll gave little further benefit.
- WL63–66. Using only two K32 buffers averaged 1.233x across 1,368
  cases but repeatedly lost at T55–56 with reused weights on 5090
  (0.976x). A transposed launch order aimed at weight locality reached
  1.159x in a partial three-board screen. Retain the original grid.
- WL67. When all blocks already fit in a single wave and two K64
  buffers fit, halving storage cannot buy another resident CTA.
  Keep both K64 buffers there, use K32 pairs elsewhere. Prediction
  1.10–1.28x in one wave, 1.11–1.40x beyond it, no chip identifiers.
- Results. Synthetic weights, same address or cycling at least 128 MiB.
  Two runs of ABBA CUDA graphs, each letter the median of ten warmed
  replays. Geometric mean of the per-run A/B ratios. All 76 widths
  and both weight patterns on nine boards gave 1.2180x across 1,368
  cases (reused 1.2237x, cycling 1.2124x, worst case 0.9933x).
  Cycling T64 took 37.39 to 23.38 us on 2080 Ti and 6.90 to 6.46 us
  on 5090. The secondary baseline on eight boards gave 1.3096x across
  1,216 cases, minimum 0.9890x. On 2080 Ti it is the stock depth.

  | GPU | Reused | Cycling |
  | --- | ---: | ---: |
  | GV100 | 1.3655 | 1.3143 |
  | 2080 Ti | 1.5948 | 1.5006 |
  | 3090 | 1.1808 | 1.2277 |
  | 4060 Ti | 1.2400 | 1.2601 |
  | 4070 Ti | 1.1654 | 1.1534 |
  | 4070 Ti Super | 1.2008 | 1.1348 |
  | 4090 | 1.1288 | 1.1340 |
  | 5070 Ti | 1.1142 | 1.1220 |
  | 5090 | 1.0966 | 1.1138 |

- The 162 eight-warp controls averaged 1.0000x. The 216 additional
  N128 K4096 and N512 K6144 experiments averaged 1.2000x, with one
  repeatable loss at N128 K4096 T32 reused on 4070 Ti (0.9384x).
  Neither geometry is registered for this BF16 schedule.
- Every per-case comparison matched the output and guard bytes. On
  4070 Ti the public BF16 linear test passed its FP64 and CUDA graph
  checks. The T1/8/32/64 kernel probe passed synccheck and racecheck.
  Nsight Compute at T64, reused, reported 96 to 48 KiB dynamic shared
  memory, 32.91 to 58.35% active warps, 17.74 to 4.04% barrier stalls,
  and 2,647,936 to 1,055,616 executed warp instructions.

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

### CW412. Hold the FOLD window base angle across rows of each key tile

Stacked on CW402. Partition the row walk by frequency. When the warp count is odd, two passes
cover complementary halves of a 64-pair row. Each thread keeps its FP64-reduced base phase for a
whole stripe, preserving the existing row-angle composition and shared-memory swizzle. Neither
the far-query rotation nor the final merge is timed here.

Compared every BF16 accumulator bit and FP32 maximum and denominator bit with the original
partial kernel. Both BF16/FP16 and G64 INT8 pages are covered, with physical pages deliberately
reused in the largest logical tables. The ordinary Qwen full DFlash cache uses INT8. Added paged
BF16 and INT8 FOLD cases covering the four warp counts. Extremely short rows can lose time, and
even-warp grids on SM120 gain less. No change in precision or model selection.

Two A/B/B/A CUDA Graph sweeps. Seven replays per leg. Timing covers the complete 32-key window
partial kernel with generated query, cache and page table data. T1,4,5,8,9,12,13,16, batches
1,2,8, windows 64 to 2048. Nominal length 1 includes zero-length rows. Large positions reach
261729. One measurement per full block of split outputs.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 112.781 | 101.102 | 1.116× | 0.974× | 2457/3072 |
| RTX 2080 Ti | 66.825 | 53.619 | 1.246× | 0.886× | 2575/3072 |
| RTX 3090 | 35.103 | 22.120 | 1.587× | 0.923× | 2688/3072 |
| RTX 4060 Ti | 33.397 | 20.994 | 1.591× | 0.935× | 2689/3072 |
| RTX 4070 Ti | 27.929 | 17.694 | 1.578× | 0.928× | 2688/3072 |
| RTX 4070 Ti SUPER | 26.577 | 16.964 | 1.567× | 0.928× | 2689/3072 |
| RTX 4090 | 22.974 | 14.765 | 1.556× | 0.919× | 2689/3072 |
| RTX 5070 Ti | 18.930 | 14.639 | 1.293× | 0.860× | 1919/3072 |
| RTX 5090 | 16.003 | 12.412 | 1.289× | 0.913× | 2031/3072 |
| All targets | 32.939 | 23.304 | 1.413× | 0.860× | 22425/27648 |
| BF16, nominal length ≥17 | 36.626 | 24.118 | 1.519× | 0.939× | 11250/12096 |
| G64, nominal length ≥17 | 41.756 | 28.637 | 1.458× | 0.957× | 11164/12096 |
| Nominal length 1, both formats | 9.906 | 10.046 | 0.986× | 0.860× | 11/3456 |
### WL07. Compile the segments of the separate MMQ output scatter

- Gap: Family::GgmlMmq multi-output linear calls, including a Q/K/V
  projection. The kernel walks the segment list per lane, indexes
  the resulting pointer and stride at runtime and carries gate and
  residual branches, even for an ungated store. The fused store
  experiment in origin/feat/617i-mmq-epilogue still requires a
  separate epilogue for segmented calls.
- A fixed segment count lets the compiler select output locations
  from constant offsets in the launch parameters. Eliminate token
  strides for slices within grid Y and schedule two or four elements
  per lane at 128 threads. Keep PDL and the existing arithmetic.
- Frozen 2026-12-27. Expect time ratio 0.6–0.9 vs the existing separate
  epilogue at 2–4 segments, T17–512. Compare equal padded and tight
  segment pitches, uneven Q/K/V splits and whole BF16 outputs against
  be4cf0f8b in warm ABBA graphs. Require >=1.05x geometric mean,
  bit agreement and no repeatable losses over 2%.

### WL08. Short segmented MMQ stores

- The WL07 kernels lost on larger bandwidth-limited calls, including
  a 0.874x minimum for four-value stores with 256 threads. Keep that
  store geometry only where the actual grid has at most 128 CTAs:
  the original also has up to 128 CTAs there, and segment lookup
  latency dominates on short grids. No device or model names.
- Frozen 2026-12-27. Predict 0.75–0.9 of be4cf0f8b time for this
  short regime. Test verified-token widths T5–16, slice tails down
  to T1, and prefill sizes up to the exact grid boundary and beyond.
  Include held-out splits, unequal token strides, 2–4 segments;
  exact output and >=1.05x geometric mean, no repeatable losses >2%.
- Result 2026-12-27. The unrestricted WL07 variants averaged 1.092x
  (128 threads, four values), 0.951x (128, two) and 1.101x (256,
  four) on eight boards. All regressed at some large shapes.
- The short regime ran on GV100, 2080 Ti, 3090, 4060 Ti, 4070 Ti,
  4070 Ti Super, 4090, 5070 Ti and 5090. Each GPU ran 244 changed
  cases and 116 unchanged controls twice. Warm synthetic plane,
  ten CUDA graph times per median, 32 calls per graph for the
  changed path. All 4,392 changed comparisons and every individual
  pair exceeded 1.05x, geometric mean 1.236x (time ratio 0.809),
  minimum 1.077x. Outputs and pitch padding matched byte for byte.
  The first 5090 run at T8 with a 4096/1024/1024 split went from
  1.088 to 0.830 microseconds.
- The 2,088 unchanged controls averaged 1.006x with a 0.974x
  minimum. 124 unchanged comparisons exceeded 1.05x, so the
  threshold alone can hide noise. The production test computes
  BF16 output words independently and checks padding and guards.
  The measurements isolate the separate epilogue and do not price
  the product, its fixup or the cost of host dispatch.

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

### CW36. Resolve short QSA boundary ties in bitmap order

Frozen 2026-12-27. On ties, only a contiguous suffix of the key range is affected. For one or
two groups of 1024 keys convert the tied flags to ballots, scan the population counts for
consecutive words, and form the tie suffix with a lane prefix. Replace 512 atomic operations and
duplicate key reads. Predict 0.75–0.92 on rows with a partial winning bin. Require exact results
and at least 1.05× geometric speedup on two or more generations.

When the final digit leaves more equal keys than available slots, each warp ballots one bitmap
word per register. Scan both populations as two 16-bit integers. Each count is bounded by 1024,
so the low half cannot carry into the high half. Count equals in earlier words and earlier lanes
to keep precisely the first k. No score reread or per-key shared atomic is needed on this path.
At 66 rows an earlier variant lost up to 3.6% on broadly distributed scores. Limit the
specialization to at most 32 blocks and keep the previous instantiation thereafter. Rows without
boundary ties are controls.

Qwen4 QSA. Synthetic row positions, valid lengths and scores on nine GPUs. Two paired CUDA graph
ABBA sweeps per GPU against CW34. Each letter is the median of seven replays after warmup.
Speedup is (A1+A2)/(B1+B2) for the isolated mask kernel, excluding host overhead. Per-board rows
cover active calls. Geometric means include both sweeps. Minimum ratios are single comparisons.
All words match both the predecessor and the CPU top-512 with a lower-index tie break. The
active group covers 513–2048 visible pools with 1–32 rows across all requests. Tie-heavy scores
are measured separately from broadly distributed values. This is a stress distribution, not an
estimate of tie frequency in a model. Test 1, 8, 16, 32, 33 and 66 rows per request, one or four
requests. Each replay uses 48 launches through width 32 or 32 above that. At 512 pools and 66
rows on RTX 5070 Ti, controls moved by 4.1% even with identical code on both sides. The earlier
all-pools bypass in #1871 supersedes that case.

The combined build passed the extended ninferno_qwen4_qsa_test on nine GPUs. It includes the
FP64 reference, a partial commit, invalid tail rows and the mask transitions. No inference speed
claim.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 9.132 | 7.612 | 1.200× | 1.000× | 254/256 |
| RTX 2080 Ti | 6.887 | 5.899 | 1.168× | 0.992× | 254/256 |
| RTX 3090 | 5.551 | 4.671 | 1.189× | 0.996× | 254/256 |
| RTX 4060 Ti | 4.062 | 3.404 | 1.193× | 0.998× | 254/256 |
| RTX 4070 Ti | 4.078 | 3.409 | 1.196× | 0.996× | 254/256 |
| RTX 4070 Ti SUPER | 4.118 | 3.440 | 1.197× | 1.000× | 254/256 |
| RTX 4090 | 4.166 | 3.494 | 1.192× | 0.998× | 254/256 |
| RTX 5070 Ti | 4.105 | 3.466 | 1.184× | 1.000× | 254/256 |
| RTX 5090 | 4.148 | 3.498 | 1.186× | 0.996× | 254/256 |
| Active | 4.920 | 4.137 | 1.189× | 0.992× | 2286/2304 |
| Control | 3.973 | 3.971 | 1.000× | 0.958× | 9/3096 |
### CW421. Trim fully masked tile suffixes from FOLD far-memory splits

Stacked on CW395. Count the visible tiles only after assigning the original split bounds. Stop
before the first fully masked key tile. If the entire split belongs to the local window, write
its empty FP32 statistics and zero BF16 accumulator directly. An adjacent partially visible tile
still uses the original mask. This preserves the partition of live inputs, including the
assignment of the final partial row.

All partial outputs checked bit for bit before timing, including inactive split sentinels. Added
mixed public calls across the window boundary and beyond 32 tiles. Long contexts with a small
window can be neutral or slower. The worst RTX 2080 Ti comparison is 0.792× at T4 B8, W64 and
nominal length 257 with BF16 pages. A separate 64-key pilot with 65603 and 131069 tokens
recovered little time, so 64-key calls retain the original path. No extrapolation to throughput.

Two A/B/B/A CUDA Graph sweeps on generated D128 Q32 K8 inputs with BF16/FP16 and G64 INT8 pages.
Median of seven replays per leg of the complete far partial kernel. Sliding windows of 64, 256,
1024 and 2048. Batches 1, 2 and 8. Physical pages reused for long logical tables. The 32-key
path is identical to the parent for the other attention policies.

| GPU or regime | A µs | B µs | Geom. A/B | Lowest | ≥1.05× |
|---|---:|---:|---:|---:|---:|
| Quadro GV100 | 108.377 | 23.887 | 4.537× | 0.962× | 2564/3072 |
| RTX 2080 Ti | 54.227 | 15.077 | 3.597× | 0.792× | 2455/3072 |
| RTX 3090 | 18.805 | 8.416 | 2.234× | 0.962× | 2633/3072 |
| RTX 4060 Ti | 19.703 | 8.474 | 2.325× | 0.960× | 2680/3072 |
| RTX 4070 Ti | 15.457 | 6.748 | 2.291× | 0.938× | 2679/3072 |
| RTX 4070 Ti SUPER | 14.960 | 6.856 | 2.182× | 0.969× | 2560/3072 |
| RTX 4090 | 11.833 | 5.711 | 2.072× | 0.967× | 2471/3072 |
| RTX 5070 Ti | 12.073 | 5.919 | 2.040× | 0.976× | 2519/3072 |
| RTX 5090 | 9.082 | 4.674 | 1.943× | 0.954× | 2539/3072 |
| All targets | 20.549 | 8.304 | 2.475× | 0.792× | 23100/27648 |
| Length ≤ window | 8.807 | 2.172 | 4.056× | 1.482× | 15552/15552 |
| Length up to four windows | 25.022 | 12.553 | 1.993× | 0.805× | 2918/3456 |
| Length over four windows | 87.275 | 78.714 | 1.109× | 0.792× | 4630/8640 |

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

## WFI02 — Inkling 2 controller input pair

- **Regime and cost, frozen before A/B.** Two 256-thread blocks per column at H=2304. The running
  square sum serializes nine iterations, each value is named twice across the barrier. Issue those
  nine loads together into a bounded register array and preserve both reduction orders. Predict
  1.25–3x from breaking the serial load chain, 1–4 us at T=1,8, 1–9 us at T=64,256 on Ada. Keep a
  streaming path above the register bound.

## WFI04 — Inkling 2 depth mix, chunk sums

- **Regime and cost, frozen before A/B.** Per 256-channel block the first kernel reduces 60
  scalars per lane even for 1 query with 1–6 states (2–12 live sums). Specialize by a state bound
  and query count, keeping scratch offsets. Expect the first stage at T=64,256 to take 1.6–4x less
  time for a single query (2–12 us and 6–35 us on Ada). Preserve the full-capacity path.

## WFI05 — Inkling 2 depth mix, output weights

- **Regime and cost, frozen before A/B.** The second kernel uses one thread per query to form all
  12 inverse scales, scores and softmax exponentials in sequence after reading nine chunks at
  H=2304. Let lanes process states in parallel and keep the denominator sum in state order. At
  2–12 states predict 1.15–2.5x for this stage at T=1,8,64 (2–7 us below 9 columns, 3–20 us at 64
  on Ada).

## WFI03 — Inkling 2 short convolution

- **Regime and cost, frozen before A/B.** C=1024,2304. Four or nine blocks a sequence serialize T
  read/write rounds. Unroll across eight tokens and issue independent loads before the in-place
  stores. Keep the three history values per channel, optionally four lag weights per head and
  token. At T=64,256 the critical path loses up to seven of eight exposed input latencies. Predict
  1.5–5x at both lengths (2–12 us and 5–32 us on Ada), parity at T=1.
  Shapes and weights of use follow [the Inkling 2 pass](inkling2-model.md) and
  `src/models/inkling2/pass.cu`. No isolated price in the gap map yet. The bracket
  uses the issue count in `src/ops/inkling2/inkling2.cu` at be4cf0f8b and the
  34–128 SM, 32–72 MiB L2 Ada boards in `src/core/data/gpu_facts.json`.
- **Acceptance.** Against be4cf0f8b, paired CUDA graph ABBA on RTX 4060 Ti, then
  repeat on other available Volta through Blackwell boards. Require byte-exact
  results, >=1.05x in the target regime on multiple boards, and investigate
  repeatable losses over 3% elsewhere. Reject if the gain disappears across boards.
- **Extension after the first RTX 4060 Ti run.** The 16-value register tile cost 2.056 us at
  H=1032, T=64 versus 1.941 us streaming (0.944x). It issues eleven inactive steps.
  Trial an eight-value tile across H=1024..2048, leave narrower columns streaming.
  Expect 1.05–1.5x in this band at T=64. The same 3% loss limit applies.
- **Observed.** H=2304. The minimum includes H=1024, 1032, 1536, 2048, 2056, 3072, 4096 and 4104 controls at T=64.
  Two independent A/B/B/A sweeps on each board. A and B are the means of each side's
  four leg medians in microseconds (nine CUDA graph replays per leg). A is be4cf0f8b.
  The last column is the minimum ratio of means across all 12 timed cells
- **Observed.** H=2304, five states and one query. The minimum includes full-capacity cases.
- **Observed.** H=2304, five states and one query. Scratch is generated by the unmodified first stage.
  Two independent A/B/B/A sweeps on each board. A and B are the means of each side's
  four leg medians in microseconds (nine CUDA graph replays per leg). A is be4cf0f8b.
  The last column is the minimum ratio of means across all 48 timed cells
  for that GPU, including the other shapes. Repeated buffers, isolated kernels,
  deterministic generated inputs, no model-level throughput claim.

| GPU | T=1 (μs) | A/B | T=256 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.797 → 2.459 | 1.544× | 8.432 → 6.912 | 1.220× | 1.000× |
| RTX 2080 Ti | 3.618 → 2.327 | 1.554× | 9.537 → 6.826 | 1.397× | 0.998× |
| RTX 3090 | 2.832 → 1.504 | 1.883× | 6.320 → 4.302 | 1.469× | 1.001× |
| RTX 4060 Ti | 2.122 → 1.130 | 1.878× | 7.632 → 5.481 | 1.393× | 1.000× |
| RTX 4070 Ti | 2.141 → 1.114 | 1.921× | 5.223 → 3.660 | 1.427× | 1.000× |
| RTX 4070 Ti SUPER | 2.245 → 1.168 | 1.923× | 5.237 → 3.507 | 1.493× | 0.999× |
| RTX 4090 | 2.403 → 1.269 | 1.893× | 3.719 → 2.448 | 1.519× | 1.000× |
| RTX 5070 Ti | 2.213 → 1.163 | 1.903× | 4.691 → 3.232 | 1.452× | 1.000× |
| RTX 5090 | 2.243 → 1.159 | 1.936× | 3.108 → 2.028 | 1.533× | 1.001× |

- **Decision.** A lane loads 8 or 16 strided values. The previous block reduction and rounding boundaries are unchanged. Widths outside 1024–4096 stream as before. Exact A/B checks passed. The harness also checked FP64 norms, non-multiple widths, register tile transitions and streaming fallback.
| Quadro GV100 | 4.437 → 1.920 | 2.311× | 85.024 → 18.032 | 4.715× | 0.998× |
| RTX 2080 Ti | 4.472 → 1.884 | 2.374× | 109.840 → 26.700 | 4.114× | 0.999× |
| RTX 3090 | 4.277 → 1.725 | 2.480× | 91.216 → 20.768 | 4.392× | 0.999× |
| RTX 4060 Ti | 3.123 → 1.296 | 2.410× | 149.094 → 33.146 | 4.498× | 1.000× |
| RTX 4070 Ti | 3.104 → 1.269 | 2.446× | 87.018 → 19.579 | 4.444× | 0.999× |
| RTX 4070 Ti SUPER | 3.165 → 1.312 | 2.413× | 78.875 → 17.948 | 4.395× | 1.000× |
| RTX 4090 | 3.212 → 1.364 | 2.355× | 41.245 → 9.942 | 4.149× | 0.999× |
| RTX 5070 Ti | 3.088 → 1.228 | 2.514× | 71.850 → 16.213 | 4.432× | 0.998× |
| RTX 5090 | 3.113 → 1.260 | 2.471× | 31.163 → 7.407 | 4.207× | 0.998× |

- **Decision.** Only the first kernel is timed here. The dispatch specializes a half or full state bound and one or all queries. The scratch pitch, inactive zeros and downstream consumer are unchanged. The full-capacity case is a control. Exact A/B checks passed. The harness also checked every FP32 scratch byte against the original, including skipped slots, and composed BF16 outputs against FP64.
| Quadro GV100 | 4.592 → 2.880 | 1.594× | 32.800 → 20.832 | 1.575× | 1.399× |
| RTX 2080 Ti | 3.379 → 2.352 | 1.437× | 30.639 → 22.690 | 1.350× | 1.129× |
| RTX 3090 | 2.951 → 2.170 | 1.360× | 20.877 → 14.694 | 1.421× | 1.090× |
| RTX 4060 Ti | 2.184 → 1.620 | 1.348× | 26.239 → 15.936 | 1.647× | 1.119× |
| RTX 4070 Ti | 2.173 → 1.601 | 1.357× | 15.580 → 9.768 | 1.595× | 1.119× |
| RTX 4070 Ti SUPER | 2.224 → 1.637 | 1.358× | 14.553 → 9.148 | 1.591× | 1.114× |
| RTX 4090 | 2.267 → 1.688 | 1.343× | 8.535 → 5.439 | 1.569× | 1.058× |
| RTX 5070 Ti | 2.492 → 1.658 | 1.503× | 16.194 → 9.261 | 1.748× | 1.219× |
| RTX 5090 | 2.539 → 1.710 | 1.485× | 7.710 → 4.980 | 1.548× | 1.163× |

- **Decision.** Only the second kernel is timed here, with the original first kernel preparing scratch before timing. A warp works on one query. Every lane accumulates the denominator in the previous state order. Exact A/B checks passed. The harness also checked FP64 final outputs, 1–12 states, 1–4 queries and a partial last chunk.
- **Revision after the first sweep.** Static taps improved, but the dynamic sequence still
  serialized tap loads. At T=256 on RTX 5070 Ti and 5090 it fell to about 0.76x. Preload
  all four tap values in each step, and keep the original loop at T<8. Expect 1.1–2x
  at T=64,256 with dynamic taps, parity for the short calls.
- **Revision after splitting tap modes.** Eight-way tap prefetch still lost on Blackwell
  (0.848x, 0.851x for C=1024, T=256). Limit only dynamic rows to the single-step
  specialization, eliminating 32 intermediates. Expect 1.0–1.25x there, and retain
  the tiled static gains. No chip-specific dispatch.
- **Observed.** T=256, B=1. Each call updates the state and overwrites its BF16 input. The first case has eight dynamic heads.
  Two independent A/B/B/A sweeps on each board. A and B are the means of each side's
  four leg medians in microseconds (nine CUDA graph replays per leg). A is be4cf0f8b.
  The last column is the minimum ratio of means across all 12 timed cells
  for that GPU, including the other shapes. Repeated buffers, isolated kernels,
  deterministic generated inputs, no model-level throughput claim.

| GPU | 1024 dynamic (μs) | A/B | 2304 static (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 109.200 → 64.848 | 1.684× | 62.304 → 36.240 | 1.719× | 1.029× |
| RTX 2080 Ti | 104.244 → 59.422 | 1.754× | 47.368 → 23.550 | 2.011× | 1.040× |
| RTX 3090 | 85.936 → 45.344 | 1.895× | 42.464 → 20.160 | 2.106× | 1.148× |
| RTX 4060 Ti | 63.246 → 33.644 | 1.880× | 33.844 → 15.520 | 2.181× | 1.149× |
| RTX 4070 Ti | 65.296 → 34.624 | 1.886× | 33.838 → 15.744 | 2.149× | 1.150× |
| RTX 4070 Ti SUPER | 70.509 → 37.632 | 1.874× | 35.712 → 16.096 | 2.219× | 1.156× |
| RTX 4090 | 69.098 → 36.480 | 1.894× | 35.673 → 16.237 | 2.197× | 1.149× |
| RTX 5070 Ti | 40.448 → 40.704 | 0.994× | 37.632 → 14.976 | 2.513× | 0.994× |
| RTX 5090 | 41.979 → 42.112 | 0.997× | 40.023 → 15.232 | 2.628× | 0.997× |

- **Decision.** One thread still owns the history for a channel. It reads a tile before stores, preserving the permitted in-place call. A single-step loop handles dynamic taps and static rows shorter than eight tokens. Static and dynamic taps have separate specializations. Exact A/B checks passed. The harness also checked FP64 outputs and updated histories, including nonempty state, permuted slots, exact input aliasing, independent output and partial tiles.

## WFM01 — Mamba2 four-tap prefill convolution

- **Frozen regime and law.** The NemotronH mixer at H=64, P=64, N=128, G=8 has 6144 channels, a
  10304-value input stride and only 48 independent 128-thread blocks at batch one. The baseline
  serializes L steps on each block. Let disjoint blocks read tiles of eight raw columns, with
  three prior columns as a halo. Only the initial tile accesses persistent history. Its owner
  reads the last three projected inputs of the entire row when committing. At L=64,256 expect
  1.5–5x (2–8 μs and 5–25 μs on Ada), limited by 11 input loads per eight outputs and repeated
  weights. L<16 retains the previous code.

## WFM03 — Mamba2 recurrent scan, static subdivision

- **Frozen regime and law.** For a supported power-of-two state above eight, the existing launch
  rule chooses exactly eight lanes per output row. Every lane still derives its group via runtime
  division, computes dynamic stage strides, and takes a variable-trip shuffle loop. Deduce those
  constants directly from EPT, preserving the lane assignment and floating-point reduction order.
  At H=64, P=64, N=128, G=8 expect 1.08–1.5x for T=1,64,256 (3–18, 30–150, 100–560 μs on Ada).
  Retain the runtime subdivision at EPT=1.
  Inputs follow the NemotronH geometry in tests/ops/test_mamba2.cpp and
  src/models/nemotron_h/pass.cu. No isolated gap-map price yet. Brackets from
  src/ops/mamba2/mamba2.cu and the 34–128 SM Ada range in src/core/data/gpu_facts.json.

## WFP01 — Qwen4 PLE staged gather

- **Frozen regime and law.** In the staged input form every row index is already on device. One
  warp per 160-value table row takes two passes, with 8 active lanes on the second. Map adjacent
  four-value packets to adjacent threads, specializing the 128- and 160-wide row strides and
  bypassing token-form work. Predict 1.15–1.6× at width 160, 1.04–1.2× at 128, BF16 output,
  T=64,256 (1–6 and 2–15 μs on Ada). Retain the general variant for other widths and output types.

## WFP03 — Qwen4 PLE post aggregation

- **Frozen regime and law.** Each 256-channel block recomputes up to four ordered stream
  reductions, each over H/256 partial sums and 4H/256 value shares. At H=2048,2560 that is 8+32 or
  10+40 serial additions per row before a gate. Unroll groups of eight inputs to overlap
  independent loads without changing sum order. Keep the existing cooperative launch and history
  ownership. Predict 1.25–2.5× at T=1,8,64,256 (3–15 μs below 9 columns, 10–220 μs otherwise on
  Ada).
  Inputs follow the Qwen4 and Qwen3.8-Flash-Next geometry in tests/ops/test_qwen4_ple.cpp
  and src/models/qwen3_5/execution/text.cpp. No isolated gap-map price yet. Brackets from
  src/ops/qwen4_ple/qwen4_ple.cu and the 34–128 SM Ada range in src/core/data/gpu_facts.json.
- **Acceptance.** Against be4cf0f8b require byte-exact results including state,
  at least 1.05× on multiple boards and no repeatable losses over 3% elsewhere.
  Screen on RTX 4070 Ti, then validate on Volta through Blackwell. Use paired
  ABBA with repeated CUDA graphs and isolated kernel timings.
- **Observed.** H=64, P=64, G=8, N=128, B=1. The minimum includes controls at L=1 and 8, tail lengths and B=3. Timings use a plain producer-free launch.
  Two independent A/B/B/A sweeps on each board. A and B are the means of each side's
  four leg medians in microseconds (nine CUDA graph replays per leg). A is be4cf0f8b.
  The last column is the minimum ratio of means across all 10 timed cells
  for that GPU, including the other shapes. Repeated buffers, isolated kernels,
  deterministic generated inputs, no model-level throughput claim.

| GPU | L=64 (μs) | A/B | L=256 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 20.416 → 5.220 | 3.911× | 107.120 → 18.576 | 5.767× | 0.999× |
| RTX 2080 Ti | 17.332 → 4.785 | 3.622× | 98.935 → 17.412 | 5.682× | 1.005× |
| RTX 3090 | 13.864 → 3.295 | 4.208× | 75.360 → 8.496 | 8.870× | 1.000× |
| RTX 4060 Ti | 11.135 → 3.403 | 3.272× | 41.328 → 9.712 | 4.255× | 1.000× |
| RTX 4070 Ti | 10.810 → 2.616 | 4.132× | 40.304 → 6.640 | 6.070× | 0.980× |
| RTX 4070 Ti SUPER | 11.436 → 2.720 | 4.204× | 42.656 → 6.158 | 6.927× | 0.994× |
| RTX 4090 | 11.738 → 2.732 | 4.297× | 43.503 → 4.412 | 9.860× | 1.000× |
| RTX 5070 Ti | 12.192 → 2.752 | 4.430× | 45.723 → 5.806 | 7.874× | 0.974× |
| RTX 5090 | 12.679 → 2.812 | 4.508× | 47.725 → 3.663 | 13.031× | 0.976× |

- **Decision.** The first tile alone touches persistent history. Other tiles use the preceding three immutable projection columns. The owner commits the last three projected inputs of the full row. Rows shorter than 16 or too long for the CUDA grid keep a sequential loop. The convolution still waits for the producer before reading its inputs. A conservative overlap guard includes the entire projection stride. All timed buffers are separate. The guard was added after timing and exercised by the standalone test suite. Exact A/B checks passed. The harness also checked FP64 convolution outputs and state, permuted slots, strided input, no bias, partial tiles and raw input recording without committing state.
- **Revision.** Static subdivision alone gave 0.823x and 0.805x on RTX 4070 Ti at
  L=1 and 128 states, FP32 and BF16 respectively. Reject the general change.
  A decode step has no next tile. For one-token rows of 128-state cells, eliminate
  both shared-memory barriers and the staged loops. Keep eight lanes per output,
  three reduction shuffles and 16 FP32 FMAs in order. The cost is repeated reads
  of B, C and dt. Expect 1.1–1.5x for the 64-head, 64-value example, FP32 and BF16,
  with other sequence lengths and folded passes unaffected.
- **Observed.** L=1, H=64, P=64, N=128, G=8, B=1. Mode 0 denotes FP32 state and 1 BF16. The minimum includes unchanged longer calls and different state sizes.
  Two independent A/B/B/A sweeps on each board. A and B are the means of each side's
  four leg medians in microseconds (nine CUDA graph replays per leg). A is be4cf0f8b.
  The last column is the minimum ratio of means across all 16 timed cells
  for that GPU, including the other shapes. Repeated buffers, isolated kernels,
  deterministic generated inputs, no model-level throughput claim.

| GPU | FP32 (μs) | A/B | BF16 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 7.957 → 5.952 | 1.337× | 9.515 → 7.829 | 1.215× | 0.996× |
| RTX 2080 Ti | 7.632 → 6.043 | 1.263× | 9.385 → 7.272 | 1.291× | 0.991× |
| RTX 3090 | 4.427 → 3.477 | 1.273× | 5.291 → 4.416 | 1.198× | 0.994× |
| RTX 4060 Ti | 6.528 → 5.013 | 1.302× | 7.969 → 6.299 | 1.265× | 0.999× |
| RTX 4070 Ti | 4.395 → 3.968 | 1.108× | 5.333 → 4.789 | 1.114× | 0.950× |
| RTX 4070 Ti SUPER | 4.136 → 3.584 | 1.154× | 5.163 → 4.733 | 1.091× | 0.992× |
| RTX 4090 | 3.371 → 2.816 | 1.197× | 4.267 → 3.637 | 1.173× | 0.997× |
| RTX 5070 Ti | 4.690 → 3.260 | 1.438× | 4.775 → 3.338 | 1.430× | 0.997× |
| RTX 5090 | 2.557 → 2.379 | 1.075× | 2.724 → 2.301 | 1.184× | 0.997× |

- **Decision.** For 128-state cells, a one-column update consumes B and C directly, preserving the original eight lanes per output and accumulation order. Multi-token, record-only and folded calls retain the tiled path. RTX 4070 Ti N=16 controls initially gave 0.950× and 0.968× at L=1 and 65. Four additional ABBA sweeps brought the six-run ratios to 0.983× and 0.986×. The table keeps the first two sweeps. Exact A/B checks passed. The harness also checked byte-exact FP32 and BF16 updates and output against the original scan, including permuted slots and unchanged tiled controls.
- **Revision.** Indexed flattening at 160 values lost on mapped host tables
  (0.703× on RTX 5070 Ti at T=64). The disk stage always produces exactly the
  needed rows in output order. Eliminate the identity array and load contiguous
  staged rows directly. Keep generic indexed and mapped table dispatch intact.
  Predict 1.15–1.8× on the device-resident staged buffers at both widths.
- **Observed.** IQ4_NL staged decode, 16 heads, T=256.
  Two A/B/B/A sweeps per GPU, six on RTX 4070 Ti after single-leg spikes.
  Each leg uses the median of nine CUDA graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is be4cf0f8b. Last column
  is the minimum ratio across all 32 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | D=128 (μs) | A/B | D=160 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 4.736 → 3.808 | 1.244× | 5.984 → 4.128 | 1.450× | 1.131× |
| RTX 2080 Ti | 4.155 → 3.333 | 1.246× | 5.787 → 3.716 | 1.557× | 1.203× |
| RTX 3090 | 2.432 → 1.901 | 1.280× | 4.256 → 2.158 | 1.972× | 1.157× |
| RTX 4060 Ti | 2.958 → 2.144 | 1.380× | 5.804 → 2.524 | 2.300× | 1.145× |
| RTX 4070 Ti | 2.078 → 1.620 | 1.283× | 3.606 → 1.867 | 1.931× | 1.116× |
| RTX 4070 Ti SUPER | 2.173 → 1.721 | 1.262× | 3.504 → 1.888 | 1.856× | 1.125× |
| RTX 4090 | 1.776 → 1.536 | 1.156× | 2.549 → 1.635 | 1.559× | 1.097× |
| RTX 5070 Ti | 1.841 → 1.461 | 1.260× | 2.835 → 1.594 | 1.779× | 1.171× |
| RTX 5090 | 1.360 → 1.085 | 1.253× | 1.934 → 1.206 | 1.605× | 1.231× |

- **Decision.** The host disk stage already arranges requested rows in output order. Treat its device copy as a stream of 32-value blocks, with a separate address calculation for padded Q8. This deletes the identity index, its upload and its memory budget. The general indexed gather and host-mapped path stay unchanged. All measured numbers here are staged device decodes, excluding disk I/O, host preprocessing and H2D copies. Checked independent FP64 decoding, guard words, all four table encodings, dimensions 32 through 512 and padded Q8 rows.
- **Revision.** Unrolling eight partial loads gave 0.953–1.014× on RTX 4070 Ti.
  The row sum is repeated more often than needed. Compute each stream's gate
  once per token, store it in the consumed x/y fields of the first partial,
  keep every shared w read-only, then reuse the pair after a grid barrier.
  Expect 1.5–4× beyond 64 columns, parity to 1.2× at 1,8. Retain the same
  scratch size, cooperative capacity contract and bit-exact ordered reductions.
- **Narrowing.** Reuse gained 1.15–1.39× at T=256 but a grid barrier costs more
  than repeated reductions on short calls (0.826×, RTX 4090, T=8, B=3, tree).
  Keep the original kernel where there are fewer than 4096 independent 256-channel
  chunks. That is at least four waves even with 170 SMs and six resident blocks
  per SM. Check T=128 and 512 as well and require at least 1.05× on long calls.
- **Observed.** Single sequence, T=256. Short calls and verify trees are included in the minimum.
  Two A/B/B/A sweeps per GPU, six on RTX 4070 Ti after single-leg spikes.
  Each leg uses the median of nine CUDA graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is be4cf0f8b. Last column
  is the minimum ratio across all 24 timed cells for that GPU.

## WFH02 — Qwen4 HC combined stream average

- **Frozen regime and law.** A layer tap only needs the four streams' mean, yet two kernels
  materialize the full intermediate (32 bytes of extra traffic per output).
  Fuse in FP32, retaining ordered additions and fmaf. Predict 1.3–2.5×
  against even a direct-coordinate combine followed by mean at H=2048,2560,
  T=1,8,64,256 (0.8–25 μs on Ada).

## WFH03 — Qwen4 HC entry normalization

- **Frozen regime and law.** Every lane produces four or eight FP32 residual values, then rereads
  them after the reduction. Keep these across the barrier for one or two
  rounds. Predict 1.08–1.4× at H=2048,2560 for each entry type, T=1,8,64,256
  (1–50 μs on Ada). Keep ordered FP32 reductions and streaming above 4096.

## WFH04 — Qwen4 HC down activation

- **Frozen regime and law.** Row decoding does a 64-bit division on every BF16 SiLU. For a
  down projection without merged inject rows, linear addressing already
  matches output. With merged rows, give each column a CTA and separate its
  final four rows. Predict 1.08–1.4× for ranks 256,320 and T=1,8,64,256
  (0.8–5 μs on Ada).
  Model shapes from include/ninferno/ops/qwen4_hc.h and
  src/models/qwen3_5/execution/text.cpp. Brackets from the launch sizes and
  traffic in src/ops/qwen4_hc/qwen4_hc.cu and the 34–128 SM Ada range in

## WFX01 — Qwen4 MTP carried combine

- **Frozen regime and law.** An MTP step materializes an FP32 residual then converts it
  to BF16. Compute the same fmaf and round in registers. This removes
  one launch and 8 bytes per carried channel. Expect 1.4–2.4× at
  H=2048,2560, T=1,8,64,256 (0.8–30 μs on Ada) against the better
  of be4cf0f8b and a stream-sharing combine plus a separate cast.

## WFX05 — Qwen4 synchronization of state planes

- **Frozen regime and law.** One block per sequence moves the token and all
  layer tails. Give each layer's 1 KiB transfer a block and leave
  the first block responsible for the token history. Expect 1.5–4×
  for 8–16 trunk layers at B=1,2,4,8 and both directions, parity
  for a single MTP tail (0.8–6 μs on Ada).
  Model shapes and traffic from src/models/qwen3_5/execution/qwen4_kernels.cu
  and text.cpp. Brackets from the 34–128 SM Ada range in
  src/core/data/gpu_facts.json. No isolated gap-map price.
- **Acceptance.** Byte-exact against be4cf0f8b, 1.05× or better on multiple
  boards and no repeatable losses over 3% elsewhere. A/B/B/A CUDA graphs,
  initial screen on RTX 4070 Ti then Volta through Blackwell.
- **Observed.** T=64 against the separate WFH01 combine followed by the baseline stream mean. The minimum includes this and the original two-launch baseline.
  Two A/B/B/A sweeps per GPU, six on RTX 4070 Ti after single-leg spikes.
  Each leg uses the median of nine CUDA graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the indicated two-launch baseline. Last column
  is the minimum ratio across all 16 timed cells for that GPU.
- **Revision.** Register caching alone lost at 2560 hidden (0.87× at Init, T=64,
  RTX 4070 Ti). Pull the gamma vector alongside each retained packet, and
  specialize the entry type so both predicated passes do less work. Expect
  1.1–1.5× for both widths.
- **Revision.** Two retained packets with weights improved every short entry
  by at least 6% on RTX 4070 Ti but cost up to 30% at long Init. Limit
  to small calls where the grid contains at most 64 blocks. Retain the
  original kernel elsewhere. Test the transition at 16/17 as well.
- **Revision.** Two rounds of Init and Widen missed the 3% limit at T=16
  on RTX 4060 Ti. Restrict retained packets to one wave of CTAs, with
  the existing absolute limit of 64. Predict 1.08–1.3× on short calls.
- **Observed.** Combine entry at T=8. Minimum includes all entry types and fallback widths.
  Two A/B/B/A sweeps per GPU, six on RTX 4070 Ti after single-leg spikes.
  Each leg uses the median of nine CUDA graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is be4cf0f8b. Last column
  is the minimum ratio across all 48 timed cells for that GPU.
- **Observed.** T=8 against the WFH01 stream-sharing combine and a separate cast. The minimum includes this and the original two-launch baseline.
  Two A/B/B/A sweeps per GPU, six on RTX 4070 Ti after single-leg spikes.
  Each leg uses the median of nine CUDA graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the indicated two-launch baseline. Last column
  is the minimum ratio across all 20 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H=2048 (μs) | A/B | H=2560 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 156.288 → 125.056 | 1.250× | 206.656 → 150.722 | 1.371× | 0.993× |
| RTX 2080 Ti | 140.038 → 120.556 | 1.162× | 189.076 → 149.394 | 1.266× | 0.996× |
| RTX 3090 | 109.056 → 88.320 | 1.235× | 144.576 → 106.240 | 1.361× | 0.987× |
| RTX 4060 Ti | 169.462 → 132.464 | 1.279× | 228.480 → 164.074 | 1.393× | 0.996× |
| RTX 4070 Ti | 99.264 → 78.144 | 1.270× | 132.032 → 97.396 | 1.356× | 0.998× |
| RTX 4070 Ti SUPER | 95.806 → 76.286 | 1.256× | 127.424 → 91.648 | 1.390× | 0.996× |
| RTX 4090 | 54.778 → 48.632 | 1.126× | 72.316 → 56.576 | 1.278× | 0.987× |
| RTX 5070 Ti | 104.960 → 83.968 | 1.250× | 142.336 → 102.912 | 1.383× | 0.995× |
| RTX 5090 | 51.840 → 45.568 | 1.138× | 68.800 → 55.296 | 1.244× | 0.999× |

- **Decision.** One lane per stream computes the ordered gate reduction and records both factors in consumed scratch. Other streams only read the fourth component, which stays immutable. A grid barrier publishes the factors for convolution and history writes. Dispatch retains the original schedule below 4096 channel chunks. Scratch size is unchanged. The cooperative launch checks residency of the selected specialization. Checked byte-exact FP32 residuals and state, permuted slots, aliased and distinct outputs, tree parents, normalized values and unchanged verify histories.
| Quadro GV100 | 6.378 → 3.180 | 2.006× | 7.168 → 3.521 | 2.036× | 1.877× |
| RTX 2080 Ti | 6.619 → 3.291 | 2.011× | 10.329 → 3.715 | 2.780× | 2.011× |
| RTX 3090 | 4.968 → 2.543 | 1.953× | 5.691 → 2.731 | 2.084× | 1.904× |
| RTX 4060 Ti | 6.133 → 2.847 | 2.154× | 7.337 → 3.285 | 2.233× | 1.933× |
| RTX 4070 Ti | 4.755 → 2.283 | 2.083× | 5.516 → 2.489 | 2.216× | 1.875× |
| RTX 4070 Ti SUPER | 4.667 → 2.046 | 2.281× | 5.222 → 2.302 | 2.268× | 1.913× |
| RTX 4090 | 3.925 → 1.792 | 2.190× | 4.381 → 1.949 | 2.248× | 1.925× |
| RTX 5070 Ti | 4.147 → 2.101 | 1.974× | 4.792 → 2.405 | 1.993× | 1.520× |
| RTX 5090 | 3.029 → 1.569 | 1.931× | 3.418 → 1.715 | 1.993× | 1.508× |

- **Decision.** Each tap consumer needs only the stream mean. Compute the four FP32 updates and sum in the existing order inside one kernel. This eliminates the write and read of four FP32 intermediates per output. The general combine and standalone mean remain available. No change to model weights or other layers. Checked FP64 results, guard words and exact comparison with both two-launch baselines including partial blocks.
| Quadro GV100 | 4.048 → 3.416 | 1.185× | 5.112 → 4.140 | 1.235× | 0.996× |
| RTX 2080 Ti | 2.641 → 2.192 | 1.205× | 3.165 → 2.873 | 1.102× | 0.991× |
| RTX 3090 | 2.303 → 1.907 | 1.207× | 2.835 → 2.278 | 1.244× | 0.992× |
| RTX 4060 Ti | 1.776 → 1.475 | 1.204× | 2.205 → 1.730 | 1.274× | 0.997× |
| RTX 4070 Ti | 1.820 → 1.571 | 1.159× | 2.179 → 1.758 | 1.239× | 0.982× |
| RTX 4070 Ti SUPER | 1.852 → 1.520 | 1.218× | 2.171 → 1.709 | 1.270× | 0.996× |
| RTX 4090 | 1.848 → 1.536 | 1.203× | 2.181 → 1.763 | 1.237× | 0.980× |
| RTX 5070 Ti | 1.788 → 1.434 | 1.247× | 2.169 → 1.760 | 1.232× | 0.985× |
| RTX 5090 | 1.523 → 1.154 | 1.320× | 1.849 → 1.459 | 1.267× | 0.982× |

- **Decision.** Specialize by entry type and retain up to eight channels and weights across the reduction for short grids of up to 64 CTAs and one CTA per SM. The same ordered dot products, reduction tree and BF16 rounding remain. Larger grids or widths above 4096 stream as before. Checked FP64 normalized outputs, FP32 residual updates and inverse RMS, all four entry forms, hidden widths 512–4608 and the 16/17-column transition.
- **Revision.** An extra partly filled block at rank 320 and a divergent load
  at merged rank 256 cost up to 5%. At separate rank the storage is already
  contiguous, use a flat launch there. For merged rows use one CTA per
  column with a dedicated tail warp. Expect 1.05–1.2×.
- **Revision.** A dedicated tail warp at 260 rows and T=256 lost 7% on
  RTX 2080 Ti. Use the joined launch only when two CTA waves suffice,
  leaving the flat separate launch intact. Expect 1.06–1.2×.
- **Observed.** T=8. Qwen4 uses rank 256 with joined inject rows and Flash-Next rank 320 with separate rows.
  Two A/B/B/A sweeps per GPU, six on RTX 4070 Ti after single-leg spikes.
  Each leg uses the median of nine CUDA graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is be4cf0f8b. Last column
  is the minimum ratio across all 16 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | R=256 joined (μs) | A/B | R=320 separate (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 1.456 → 1.344 | 1.083× | 1.492 → 1.344 | 1.110× | 1.000× |
| RTX 2080 Ti | 1.116 → 1.023 | 1.091× | 1.120 → 0.997 | 1.123× | 1.035× |
| RTX 3090 | 1.088 → 1.006 | 1.081× | 1.088 → 0.983 | 1.107× | 1.000× |
| RTX 4060 Ti | 0.832 → 0.752 | 1.106× | 0.842 → 0.762 | 1.105× | 1.000× |
| RTX 4070 Ti | 0.868 → 0.820 | 1.059× | 0.865 → 0.795 | 1.089× | 1.007× |
| RTX 4070 Ti SUPER | 0.848 → 0.784 | 1.082× | 0.848 → 0.768 | 1.104× | 1.000× |
| RTX 4090 | 0.899 → 0.832 | 1.081× | 0.905 → 0.831 | 1.089× | 1.072× |
| RTX 5070 Ti | 0.609 → 0.517 | 1.179× | 0.554 → 0.510 | 1.087× | 1.000× |
| RTX 5090 | 0.616 → 0.519 | 1.186× | 0.584 → 0.519 | 1.123× | 1.063× |

- **Decision.** Rows without merged inject data already map directly to the low-rank output. Merged rows of at most 512 values use one CTA per column on grids of up to two blocks per SM, with lanes at the end writing inject values. The previous kernel handles wider merged rows and longer joined grids. Checked BF16 SiLU, FP32 inject rows, FP64 values, guard words, separate and joined rows, and additional ranks 1,127,255,257,511,769.
| Quadro GV100 | 4.476 → 2.448 | 1.828× | 4.208 → 2.256 | 1.865× | 1.504× |
| RTX 2080 Ti | 3.843 → 1.990 | 1.931× | 4.297 → 1.999 | 2.150× | 1.631× |
| RTX 3090 | 2.770 → 1.624 | 1.705× | 2.851 → 1.644 | 1.734× | 1.453× |
| RTX 4060 Ti | 2.528 → 1.277 | 1.980× | 2.342 → 1.296 | 1.807× | 1.491× |
| RTX 4070 Ti | 2.064 → 1.184 | 1.743× | 2.173 → 1.215 | 1.788× | 1.446× |
| RTX 4070 Ti SUPER | 2.179 → 1.295 | 1.682× | 2.279 → 1.287 | 1.771× | 1.434× |
| RTX 4090 | 2.234 → 1.351 | 1.654× | 2.328 → 1.395 | 1.669× | 1.460× |
| RTX 5070 Ti | 1.967 → 1.267 | 1.552× | 2.126 → 1.301 | 1.634× | 1.365× |
| RTX 5090 | 1.894 → 1.333 | 1.421× | 1.957 → 1.333 | 1.468× | 1.365× |

- **Decision.** The last MTP update consumes the residual only as BF16. Perform the same FP32 fused multiply-add, then convert in registers. This eliminates the intermediate FP32 write/read and a second launch. The head mix and trunk transfers stay unchanged. Checked independent FP64 updates, guard words, bitwise BF16 comparison with both the original and the WFH01 two-launch chains, and partial channel blocks.
- **Revision.** With a single MTP tail the layer dimension measured 0.969×
  twice on RTX 2080 Ti at B=8. Keep the original one-dimensional
  launch for zero and one layers. Expect parity there and 2–5×
  on the 8–16-layer trunk.
- **Observed.** Ten trunk layers, one sequence, three axes. Minimum includes one-layer MTP controls.
  Two A/B/B/A sweeps per GPU, six on RTX 4070 Ti after single-leg spikes.
  Each leg uses the median of nine CUDA graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is be4cf0f8b. Last column
  is the minimum ratio across all 42 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | Load (μs) | A/B | Store (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 5.920 → 2.072 | 2.857× | 6.124 → 2.040 | 3.002× | 1.000× |
| RTX 2080 Ti | 4.582 → 1.681 | 2.726× | 4.738 → 1.661 | 2.852× | 0.978× |
| RTX 3090 | 4.534 → 1.571 | 2.886× | 4.710 → 1.543 | 3.053× | 1.000× |
| RTX 4060 Ti | 3.383 → 1.210 | 2.796× | 3.512 → 1.168 | 3.007× | 0.998× |
| RTX 4070 Ti | 3.296 → 1.166 | 2.827× | 3.469 → 1.136 | 3.054× | 1.001× |
| RTX 4070 Ti SUPER | 3.379 → 1.191 | 2.838× | 3.539 → 1.167 | 3.031× | 1.000× |
| RTX 4090 | 3.625 → 1.302 | 2.785× | 3.816 → 1.288 | 2.963× | 1.000× |
| RTX 5070 Ti | 3.833 → 1.272 | 3.012× | 4.410 → 1.242 | 3.551× | 1.000× |
| RTX 5090 | 3.835 → 1.284 | 2.987× | 4.420 → 1.248 | 3.541× | 0.996× |

- **Decision.** Separate layers own disjoint key and position ranges. Allocate a block to each layer and sequence, keeping a single writer for token history. Use the original schedule when a call has no layer tails or just one. Trunk and MTP storage, inactive mappings and axis semantics stay unchanged. Checked an independent host reconstruction of every moved byte, token-only history, inactive slots and rows, permuted row mappings, MTP-only tails and one-axis position expansion.

### WFN04. NemoChonk GDP step expansion
- **Regime.** Packed GDP projection and convolution to padded GDN steps, step-major decode, token-major prefill, speculative fold. 24 heads, 3 Householder steps, Dv=64.
- **Law.** One CTA per token and head currently serializes three 128-lane copies and three scalar sigmoid stores behind the first decay. Grid the independent steps separately, exposing 72 instead of 24 blocks at T=1, and remove integer divmod per thread. The 2304 output vector bytes per token/head remain.
- **Frozen prediction.** 1.20–1.65× at T=1–8 with a smaller gain if dominated by bytes.
- **Acceptance.** Compare against `be4cf0f8b` in identical CUDA Graphs, ABBA medians.
  Require byte-identical outputs, ≥1.05× on multiple GPU generations for short GDP calls, and no
  repeatable loss over 3% elsewhere. Report misses and any fallback cases.
- **Follow-up frozen after local A/B.** Step-split blocks reached 1.56× at T=1 and 0.93× at T=512. Consecutive CTAs now walk heads with adjacent rows and step groups local to each token. Predict 1.25–1.55× short and at least parity on prefill.
- **Second follow-up frozen after local A/B.** Keeping steps adjacent in the grid lost 25% on prefill. Reuse the token/head CTA for all steps once there are 256 token/head pairs and retain split steps on narrower grids. Predict 1.20–1.50× when underfilled, at least parity on large grids.
- **Follow-up frozen after cross-GPU A/B.** The reordered token/head grid regressed long calls by up to 34% when sparse writes spilled L2. Retain the original flattened grid for wide calls. Split only calls with fewer than 256 token-heads into independent steps. Expect parity wide, 1.20–1.50× short.
- **Follow-up after the second cross-GPU A/B.** Dynamic step strides retained a 16% prefill loss on one Blackwell. Make the split a compile-time choice with the exact original loop for the wide grid and one step per block below 256 token-heads. Expect the same short-grid gains and wide-grid parity.
- **Observed.** 24 heads, three steps, one-token step-major decode and four-column verify fold.
  Two A/B/B/A sweeps per GPU.

### WFN06. NemoChonk GDP slot transfer
- **Regime.** Device-selected recurrent state copied in and out per verify or prefill row. 128×128 FP32 per head.
- **Law.** One 24-head slot costs 1.5 MiB read plus 1.5 MiB written per copy. Four aligned FP32 lanes per thread cut scalar instructions and dynamic slot lookups by four, leaving 384 blocks, enough for at least two blocks per SM on the lab cards.
- **Frozen prediction.** 1.10–1.30× while the state fits L2, closer to parity from DRAM.
- **Acceptance.** Compare against `be4cf0f8b` in identical CUDA Graphs, ABBA medians.
  Require byte-identical outputs, ≥1.05× on multiple GPU generations for warm state transfers, and no
  repeatable loss over 3% elsewhere. Report misses and any fallback cases.
- **Observed.** 24 heads, 1.5 MiB per slot.
  Two A/B/B/A sweeps per GPU, four on RTX 4070 Ti.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is be4cf0f8b. Last column
  is the minimum ratio across all 12 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | Decode (μs) | A/B | Fold (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.108 → 2.080 | 1.494× | 3.256 → 2.336 | 1.394× | 0.999× |
| RTX 2080 Ti | 2.410 → 1.690 | 1.426× | 2.515 → 1.835 | 1.371× | 0.998× |
| RTX 3090 | 2.592 → 1.632 | 1.588× | 2.630 → 1.792 | 1.468× | 0.996× |
| RTX 4060 Ti | 1.888 → 1.264 | 1.494× | 2.064 → 1.573 | 1.312× | 0.999× |
| RTX 4070 Ti | 2.016 → 1.326 | 1.520× | 2.127 → 1.488 | 1.430× | 0.998× |
| RTX 4070 Ti SUPER | 2.096 → 1.354 | 1.548× | 2.179 → 1.520 | 1.434× | 0.998× |
| RTX 4090 | 2.208 → 1.447 | 1.525× | 2.300 → 1.575 | 1.460× | 1.000× |
| RTX 5070 Ti | 2.043 → 1.336 | 1.529× | 2.183 → 1.371 | 1.592× | 0.997× |
| RTX 5090 | 2.181 → 1.381 | 1.579× | 2.212 → 1.380 | 1.603× | 1.001× |

- **Decision.** Below 256 token-heads, expose each independent Householder step as a block. Wider calls keep the old loop. The decay remains on step zero and the query on the last step. Verify-fold still consumes committed columns in the original order. Checked host-generated q/k/v, FP64 beta and decay, step-major, token-major, recorded folds, value widths 8/64/72/128 and one to four steps.
| GPU | Load (μs) | A/B | Store (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 4.976 → 3.008 | 1.655× | 4.992 → 3.008 | 1.660× | 1.163× |
| RTX 2080 Ti | 4.330 → 2.359 | 1.836× | 4.380 → 2.379 | 1.841× | 1.065× |
| RTX 3090 | 3.520 → 2.112 | 1.667× | 3.520 → 2.112 | 1.667× | 1.216× |
| RTX 4060 Ti | 4.921 → 2.571 | 1.914× | 4.950 → 2.569 | 1.927× | 1.525× |
| RTX 4070 Ti | 3.484 → 2.221 | 1.569× | 3.514 → 2.228 | 1.577× | 1.300× |
| RTX 4070 Ti SUPER | 3.255 → 2.199 | 1.480× | 3.264 → 2.240 | 1.457× | 1.273× |
| RTX 4090 | 2.400 → 1.817 | 1.321× | 2.409 → 1.824 | 1.321× | 1.136× |
| RTX 5070 Ti | 2.918 → 1.909 | 1.529× | 2.920 → 2.021 | 1.444× | 1.304× |
| RTX 5090 | 1.881 → 1.555 | 1.210× | 1.817 → 1.530 | 1.187× | 1.068× |

- **Decision.** Transfer one aligned float4 per thread. The state pool and scratch arena both have 256-byte alignment, and every slot consists of complete 128×128 FP32 planes. The device slot lookup remains on the stream. This change only touches the GDP state staging around verify and prefill. Checked a host copy oracle, a nonzero device-selected slot, untouched slots and both copy directions from 8 to 64 heads.
### WFI06. Emit Inkling 2 convolution residuals directly
- **Regime.** Inkling 2 FFN and intermediate attention output, C=2304,
  one or several tokens per sequence. No dynamic coefficients at these sites.
- **Law.** In-place convolution, copy of the old stream and residual addition
  cost three operations and 14 bytes per value outside weights and history.
  A direct store loads the raw input and residual once, rounds the convolution
  to BF16, adds the residual, and writes the new stream (six bytes per value).
- **Frozen prediction.** At T=1–8 expect 1.6–2.4× versus WFI03, a plain
  device copy and the optimized pack-eight residual in 37ef88e3e. Also compare
  to convolution and add without charging the copy.
- **Acceptance.** Compare all output and state bits with the established
  kernels, including slot permutations and aliasing. Require ≥1.05× on
  multiple generations with no repeated loss beyond 3% on enabled shapes.
- **Follow-up after SM89 timing.** A serial residual load reduced throughput at T≥8 (0.44–1.00× against a copy-free control, C=2304). Load the residual with each raw input. For distinct x and out use independent four-token tiles with three input columns of halo. Only tile zero reads and publishes history. Retain the serial path for in-place callers. Expect 1.5–3× over the copy-free control at T≥8.
- **Observed.** C=2304 and B=1. The table uses the stronger copy-free control, writing the convolution directly to its destination and adding the residual with the optimized packed kernel.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is WFI03 (ecf9f3d3a) plus the packed residual (37ef88e3e). Last column
  is the minimum ratio across all 72 timed cells for that GPU.

### WFG03. Combine Gemma 4 GGUF input scale and first RMSNorm
- **Regime.** A preserved quantized token table has no folded square-root
  scale. The pass needs both its scaled BF16 residual and first normalized
  input. Text and per-layer-embedding models use this branch. Already scaled
  rows and externally supplied image embeddings must stay untouched.
- **Law.** One fused pass reads the gathered plane, rounds the scaled values,
  writes the scaled residual and computes the first normalized input with the
  same per-row order. It avoids a launch and one BF16 read per feature.
- **Frozen prediction.** 1.3–1.8× at T=1–8 against scale_bf16 plus RMSNorm,
  1.05–1.2× at long prefill. The embedding gather is unchanged.
- **Acceptance.** Require identical scaled and normalized BF16 outputs for
  actual width classes 1536,2560,2816,5376 and controls, preserving all
  rounding. Require ≥1.05× on multiple generations with no repeated losses
  over 3% on enabled geometries.
- **After the first sweep.** At D=2816 and T=512, two BF16 planes
  fill the RTX 2080 Ti L2 and the fused path measured 0.928× and 0.853×.
  Keep separate scale and normalization where the simultaneous outputs
  together consume at least the reported L2. Expect parity for those rows.
  Expand the token grid around the working set transition.
- **Expanded sweep.** At 5376 × 1536 on RTX 4060 Ti, the output planes
  fill 98% of L2. Both repeats were 0.893×. Leave cache space for one
  more input-sized plane when selecting the fusion. Expect parity at
  the new boundary and gains on smaller grids.
- **Wide-row pass count.** D=5376 at one token on GV100 measured
  0.964×. Six pair rounds cover up to D=6144 at 512 threads. Remove the
  last two unused passes on those wide rows while preserving the original
  reduction order. Predict 1.0–1.2× at D=5376.
- **Observed.** Width 2816. Timings include the scaled residual and normalized output, excluding the token gather.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is scale_bf16 plus the selected RMSNorm. Last column
  is the minimum ratio across all 50 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | T=1 (μs) | A/B | T=128 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.436 → 1.856 | 1.851× | 22.669 → 4.403 | 5.148× | 1.354× |
| RTX 2080 Ti | 2.634 → 1.375 | 1.915× | 14.938 → 3.754 | 3.979× | 1.511× |
| RTX 3090 | 2.228 → 1.328 | 1.678× | 12.403 → 2.714 | 4.571× | 1.458× |
| RTX 4060 Ti | 1.687 → 1.024 | 1.647× | 9.626 → 3.021 | 3.186× | 1.251× |
| RTX 4070 Ti | 1.712 → 1.028 | 1.665× | 9.485 → 2.470 | 3.839× | 1.450× |
| RTX 4070 Ti SUPER | 1.712 → 1.040 | 1.647× | 9.625 → 2.355 | 4.087× | 1.309× |
| RTX 4090 | 1.824 → 1.104 | 1.652× | 9.370 → 1.945 | 4.818× | 1.555× |
| RTX 5070 Ti | 1.816 → 1.056 | 1.720× | 9.216 → 2.150 | 4.286× | 1.350× |
| RTX 5090 | 1.856 → 1.120 | 1.657× | 9.216 → 1.736 | 5.309× | 1.449× |

- **Decision.** Keep the convolution's BF16 rounding before adding its residual. Select the destination plane before filtering. The attention observer still gets an unmodified branch. FFN visits and unobserved, noninitial attention visits write directly to the destination. For disjoint input and output on longer sequences, tile the sequence in groups of four. The first tile owns the history and each other tile reads its halo from the input. This change builds on WFI03. Checked whole BF16 outputs against both the existing path and a stronger control, untouched inputs and guard regions, exact FP32 history including permuted slots, and in-place static convolution.

### WFI07. Run Inkling 2 key and value temporal filters in one grid
- **Regime.** Every Inkling 2 visit convolves two disjoint KV planes,
  C=1024, both with dynamic taps in full layers and neither in local layers.
- **Law.** At batch one the two launches expose just four blocks each.
  An extra grid dimension lets one launch run all eight blocks, preserving
  each plane's own taps, in-place update and permuted state history.
- **Frozen prediction.** 1.45–1.95× at T=1–8 over two WFI03 convolutions.
  Long sequences or batched visits may saturate the GPU before pairing.
- **Acceptance.** Require identical K/V results and untouched slot regions for
  both dynamic and static taps. Target ≥1.05× on multiple generations,
  no repeatable losses over 3% in active use.
- **Observed.** C=1024, T=1, B=1. Each comparison includes both K and V histories and planes.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the independent WFI06 convolutions. Last column
  is the minimum ratio across all 72 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | Static (μs) | A/B | Dynamic (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.600 → 1.904 | 1.891× | 3.852 → 1.988 | 1.938× | 0.976× |
| RTX 2080 Ti | 2.719 → 1.415 | 1.922× | 2.930 → 1.517 | 1.931× | 1.180× |
| RTX 3090 | 2.324 → 1.248 | 1.862× | 2.640 → 1.412 | 1.870× | 1.227× |
| RTX 4060 Ti | 1.746 → 0.946 | 1.845× | 1.964 → 1.072 | 1.832× | 1.181× |
| RTX 4070 Ti | 1.752 → 0.976 | 1.795× | 1.975 → 1.088 | 1.816× | 1.425× |
| RTX 4070 Ti SUPER | 1.808 → 0.976 | 1.853× | 2.032 → 1.099 | 1.849× | 1.422× |
| RTX 4090 | 1.887 → 1.024 | 1.843× | 2.112 → 1.152 | 1.833× | 1.665× |
| RTX 5070 Ti | 2.032 → 1.056 | 1.924× | 2.048 → 1.088 | 1.882× | 1.483× |
| RTX 5090 | 2.080 → 1.120 | 1.857× | 2.112 → 1.184 | 1.784× | 1.784× |

- **Decision.** Use a second plane in the convolution grid for the two disjoint in-place temporal filters. Each plane keeps its own weights, taps, slot mapping and three-column history. Full and local layers share the same arithmetic with the serial convolution. This change builds on WFI06. The heaviest static control C=4096, T=256, B=4 measured 0.976× on Quadro GV100. The other eight GPUs improved for this cell. This single repeatable loss is below the predeclared 3% threshold. Checked both in-place BF16 planes and the complete FP32 history, including reversed slot indices, guard regions, short and long sequences, with and without dynamic taps.

### WFD01. Prepare DFlash2 filter inputs in channel groups
- **Regime.** Decomposed DFlash2 preparation at H=2048,5120,6656,
  W=2–16, B=1–8 after the coefficient projection. This covers Qwen4
  35B-A3B and the 6656-wide Muse Glimmer drafter.
- **Law.** A row-aware grid eliminates the dynamic 64-bit channel
  division and indexes the adjacent groups directly. A lane can reuse
  both dynamic coefficients across a contiguous pack of channels while
  copying the finish taps from the coefficient tail.
- **Frozen prediction.** 1.3–2.2× against the scalar prepare epilogue
  from be4cf0f8b. Other stages are unchanged.
- **Acceptance.** Compare all BF16 prepared features and both tap
  planes bitwise for every registered hidden width and multiple sequence
  boundaries. Require ≥1.05× on multiple generations without repeatable
  losses above 3%.
- **Observed.** Prepare BF16 inputs and extract the two finish tap planes.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the decomposed prepare_kernel in be4cf0f8b. Last column

### WFD02. Stream DFlash2 projected rows into the residual update
- **Regime.** Decomposed linear dynamic grouped convolution after any
  projection materializing BF16. H=2048,5120,6656. W=2–16, B=1–8.
- **Law.** Assign the grid by position and batch to remove the 64-bit
  linear index divisions. Keep each four-channel BF16 group in registers
  through both taps and the rounded residual update.
- **Frozen prediction.** 1.2–2.0× over be4cf0f8b's scalar add_kernel.
- **Acceptance.** Compare the whole in-place update bitwise without
  crossing any sequence boundary or changing the FP32 order. Require
  ≥1.05× across generations with no repeated regression above 3%.
- **Observed.** Apply dynamic taps to projected rows and update BF16 residuals.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the decomposed add_kernel in be4cf0f8b. Last column
  is the minimum ratio across all 54 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | 2048 · W8 B3 (μs) | A/B | 6656 · W16 B8 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 2.384 → 2.080 | 1.146× | 13.152 → 5.368 | 2.450× | 1.082× |
| RTX 2080 Ti | 2.513 → 2.079 | 1.209× | 12.282 → 5.032 | 2.441× | 1.083× |
| RTX 3090 | 1.975 → 1.563 | 1.263× | 8.600 → 3.932 | 2.187× | 1.104× |
| RTX 4060 Ti | 1.746 → 1.225 | 1.425× | 13.482 → 3.991 | 3.378× | 1.083× |
| RTX 4070 Ti | 1.520 → 1.144 | 1.329× | 8.084 → 2.968 | 2.724× | 1.062× |
| RTX 4070 Ti SUPER | 1.416 → 1.216 | 1.164× | 7.536 → 3.072 | 2.453× | 1.070× |
| RTX 4090 | 1.415 → 1.240 | 1.142× | 4.614 → 2.668 | 1.729× | 1.049× |
| RTX 5070 Ti | 1.248 → 1.056 | 1.182× | 6.704 → 2.816 | 2.381× | 1.108× |
| RTX 5090 | 1.280 → 0.992 | 1.290× | 3.295 → 2.334 | 1.412× | 1.048× |

- **Decision.** The decomposed path uses one aligned four-channel word per lane within each group of 16. The CTA grid encodes sequence position and batch. A subset of the lanes also copies the two finish planes from the projected coefficients. This removes 64-bit index division and retains the original FP32 product and FMA order. Checked the prepared tensor and both finish tap planes bitwise, W=2 through 16 with B=1,3,8.
| Quadro GV100 | 2.144 → 1.936 | 1.107× | 11.648 → 5.700 | 2.043× | 1.019× |
| RTX 2080 Ti | 1.820 → 1.634 | 1.114× | 11.684 → 6.024 | 1.940× | 1.114× |
| RTX 3090 | 1.584 → 1.475 | 1.074× | 7.552 → 4.568 | 1.653× | 1.031× |
| RTX 4060 Ti | 1.440 → 1.168 | 1.233× | 11.725 → 4.968 | 2.360× | 1.070× |
| RTX 4070 Ti | 1.248 → 1.056 | 1.182× | 7.087 → 3.372 | 2.102× | 1.049× |
| RTX 4070 Ti SUPER | 1.227 → 1.147 | 1.070× | 6.632 → 3.364 | 1.971× | 1.052× |
| RTX 4090 | 1.248 → 1.134 | 1.101× | 4.144 → 2.928 | 1.415× | 1.024× |
| RTX 5070 Ti | 1.056 → 0.960 | 1.100× | 6.112 → 3.104 | 1.969× | 1.100× |
| RTX 5090 | 1.022 → 0.896 | 1.140× | 3.040 → 2.431 | 1.251× | 1.069× |

- **Decision.** One lane applies both taps across four projected channels. A position-aware CTA grid replaces per-lane 64-bit division and prevents crossing a sequence boundary. Each lane holds the original residual values in registers through the FP32 add, then stores one rounded BF16 vector. Checked the complete BF16 residual bitwise, W=2 through 16 with B=1,3,8.

### WFD03. Reduce adjacent DFlash2 coefficient groups together
- **Regime.** BF16 kernel projection on the 5120-wide Qwen3.8 27B
  DFlash2 route. W=2–16, B=1–8, split count 4 or 8.
- **Law.** One CTA per group forces its coefficient lanes to read
  separate sectors. Tile adjacent groups, unroll the selected split
  count and stage both neighboring rows before overwriting either.
  Write the two projected finish taps from the same tile.
- **Frozen prediction.** 1.4–2.5× over the original reduce kernel in
  be4cf0f8b. Partial projection and scratch size remain unchanged.
- **Acceptance.** Exact equality of prepared rows and finish taps at
  both split counts including W=8/9 and 48/49-token transitions. Require
  ≥1.05× on multiple generations, no repeated loss over 3%.
- **Observed.** Prepare BF16 inputs and finish tap planes from partial coefficient sums at 48 and 49 tokens.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the BF16 dynamic_grouped_conv_prepare_reduce_kernel in be4cf0f8b. Last column
  is the minimum ratio across all 19 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | W16 B3 · split 8 (μs) | A/B | W7 B7 · split 4 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 12.724 → 4.516 | 2.818× | 8.296 → 3.520 | 2.357× | 1.356× |
| RTX 2080 Ti | 12.154 → 4.707 | 2.582× | 8.981 → 3.902 | 2.302× | 1.369× |
| RTX 3090 | 8.468 → 3.226 | 2.625× | 5.787 → 2.679 | 2.160× | 1.222× |
| RTX 4060 Ti | 15.480 → 4.880 | 3.172× | 10.135 → 3.423 | 2.961× | 1.414× |
| RTX 4070 Ti | 9.908 → 3.564 | 2.780× | 6.352 → 2.432 | 2.612× | 1.289× |
| RTX 4070 Ti SUPER | 10.252 → 3.852 | 2.661× | 6.484 → 2.512 | 2.581× | 1.295× |
| RTX 4090 | 6.688 → 2.848 | 2.348× | 4.255 → 2.112 | 2.014× | 1.263× |
| RTX 5070 Ti | 11.136 → 3.960 | 2.812× | 7.136 → 2.624 | 2.720× | 1.478× |
| RTX 5090 | 6.368 → 2.399 | 2.655× | 4.576 → 1.760 | 2.600× | 1.382× |

- **Decision.** One CTA handles four contiguous groups of the 5120-wide BF16 path. Accumulate in the existing split order, write the two finish planes and stage normalized BF16 pairs before updating either neighboring column. Both split counts and the existing 8/9-width CTA boundary are preserved. Checked both prepared rows and finish taps bitwise at both split counts, W=2 through 16 with B=1,3,8.

### WFR02. Quantize only the Qwen4 HC codes consumed by up
- **Regime.** A standalone HC reduction after WFR01. Q8 and Q6_K
  up weights do not consume the sum of quantized codes. Q4_K and
  Q5_K need the sum for their per-group minimum correction.
- **Law.** Skip the sum for symmetric formats. For asymmetric formats
  use integer warp reduction where supported. The inject warp needs
  no SiLU or quantization, so release it after storing means.
- **Frozen prediction.** 1.05–1.2× over WFR01 alone. Compare both
  weight families and both split counts.
- **Acceptance.** Every consumed code, sum, scale, inverse RMS and
  inject value bitwise equal. Require ≥1.05× on multiple generations,
  no repeatable losses beyond 3%.
- **Revision.** Local SM89 averaged only 1.035× after dropping
  unused sums. Use a native warp integer maximum where available
  as well, since the nonnegative magnitudes share integer ordering.
  Preserve the existing shuffle loop for older devices and partial
  warp groups. Predict 1.06–1.2× on full warps with native reduction.
- **Observed.** Standalone middle reduction, four merged inject rows, symmetric up projection.
  All active cells across both sweeps have a geometric mean of 1.052×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the original reduce_kernel in be4cf0f8b. Last column
  is the minimum ratio across all 56 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | T16 · 4 splits (μs) | A/B | T36 · 1 split (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 2080 Ti | 2.255 → 2.135 | 1.056× | 2.249 → 2.134 | 1.054× | 0.997× |
| RTX 3090 | 2.224 → 2.080 | 1.069× | 2.272 → 2.112 | 1.076× | 1.003× |
| RTX 4060 Ti | 1.664 → 1.566 | 1.062× | 1.886 → 1.776 | 1.062× | 0.997× |
| RTX 4070 Ti | 1.658 → 1.566 | 1.059× | 1.680 → 1.568 | 1.072× | 1.001× |
| RTX 4070 Ti SUPER | 1.707 → 1.603 | 1.065× | 1.727 → 1.620 | 1.066× | 1.001× |
| RTX 4090 | 1.759 → 1.662 | 1.059× | 1.767 → 1.664 | 1.062× | 1.028× |
| RTX 5070 Ti | 1.445 → 1.304 | 1.107× | 1.526 → 1.400 | 1.090× | 1.003× |
| RTX 5090 | 1.477 → 1.381 | 1.070× | 1.349 → 1.222 | 1.104× | 1.022× |

- **Decision.** The last warp writes the four optional inject means and returns. Compute weighted code sums only for affine Q4_K and Q5_K weights. Q8 and Q6_K do not read this field. Native warp reduction handles nonnegative FP32 magnitudes as unsigned values and sums signed integer codes where available. Turing keeps the same shuffle order. This measures the quantizer alone, before specializing the split count. The first experiment in the opposite order is retained in the proposal log. Checked all consumed intermediate bytes for symmetric and affine layouts including both code planes, inverse RMS, scales, injected values and affine group sums. Unused symmetric sums remain at their initialization pattern.

### WFR01. Resolve Qwen4 HC partial-sum geometry at launch
- **Regime.** Standalone middle reduction of the int8 HC mix.
  Width 2048 has one or four partial dots per stream. Wider shapes
  remain valid through the existing dynamic reduction.
- **Law.** Specialize the slice count of both RSTD and weighted
  means to remove repeated integer divisions, guarded loops and
  out-of-range predicates. Preserve each stream's accumulation order.
- **Frozen prediction.** 1.15–1.6× over the merged #1732 reduce_kernel.
  Compare both split counts with/without merged inject rows at T=5–4096.
- **Acceptance.** Byte-exact intermediate scales, codes, sums,
  inverse RMS and merged inject values. Require ≥1.05× on multiple
  generations without repeatable losses above 3%.
- **Revision.** WFR01 first lost 4.1% with four splits at T=128
  on RTX 5070 Ti. The WFR02 code reduction more than recovered the
  loss. Measure both in reverse order and compare their combination
  directly to the original before deciding whether either stands alone.
- **Observed.** Standalone middle reduction, four merged inject rows, symmetric up projection.
  All active cells across both sweeps have a geometric mean of 1.431×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the WFR02 format-aware reduce_kernel. Last column
  is the minimum ratio across all 56 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | T36 · 4 splits (μs) | A/B | T512 · 1 split (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 2080 Ti | 2.110 → 1.725 | 1.223× | 6.027 → 3.723 | 1.619× | 1.003× |
| RTX 3090 | 2.104 → 1.496 | 1.406× | 5.376 → 2.816 | 1.909× | 1.006× |
| RTX 4060 Ti | 1.774 → 1.434 | 1.238× | 7.323 → 3.200 | 2.288× | 0.999× |
| RTX 4070 Ti | 1.568 → 1.155 | 1.358× | 4.940 → 2.557 | 1.932× | 0.998× |
| RTX 4070 Ti SUPER | 1.619 → 1.198 | 1.352× | 4.444 → 2.389 | 1.860× | 1.001× |
| RTX 4090 | 1.760 → 1.294 | 1.360× | 3.070 → 1.856 | 1.654× | 1.065× |
| RTX 5070 Ti | 1.493 → 1.026 | 1.456× | 4.044 → 2.028 | 1.994× | 1.000× |
| RTX 5090 | 1.379 → 0.869 | 1.588× | 2.586 → 1.538 | 1.681× | 1.173× |

- **Decision.** Stack on WFR02. Resolve one or four partial dots per stream on the host for both RMS and weighted means. Keep the existing loop for other split counts. The reduction order and workspace layout stay unchanged. This measures the geometry change on top of the format-aware quantizer. The combined direct control against be4cf0f8b measured 1.504× geometric mean over 56 cells on eight GPUs. Checked both code planes, scales, any consumed group sums, inverse RMS values and optional inject rows bitwise for one and four splits, including untimed wider controls.

### WFR03. Remove dynamic split indexing in short HC up tiles
- **Regime.** The 1–4-column non-PDL int8 HC path where up CTAs
  recompute the middle reduction for themselves.
- **Law.** These calls use the narrow split geometry. Explicitly
  load contiguous pairs from each stream, aggregate each RMS and
  eliminate dynamic slice guards in the up kernel. Retain the full
  fallback for extended hidden profiles.
- **Frozen prediction.** 1.1–1.35× over up_kernel with Reduces=true
  in #1732. A standalone middle pass is absent in this regime.
- **Acceptance.** Byte-identical residuals, inject and mixed rows
  across all entry modes, no repeatable loss above 3% and at least
  1.05× on multiple generations.
- **Revision.** Four constant splits gained across Q4/5/6_K, but
  Q8 Init and Plain lost up to 7% in two independent SM89 sweeps.
  For two rows per lane each half warp holds one quantization group.
  Use disjoint half masks to reduce their magnitudes and integer
  sums independently on hardware with native warp reductions.
  Predict 1.05–1.2× combined. Keep the existing path if losses recur.
- **Revision.** A second two-sweep SM89 control reproduced Q8 Init
  and Plain losses of 3.5–6%. Native masked reduction reduced those
  rates further to 0.912×. Discard the masked reduction. Keep Q8
  Init and Plain dynamic, enabling four fixed splits for Q8 Combine
  and Widen and all Q4_K, Q5_K, Q6_K up layouts.
- **Observed.** Up tile with integrated reduction, merged inject rows and Combine entry. This tile is selected only at 1–4 columns without programmatic dependent launches.
  All active cells across both sweeps have a geometric mean of 1.135×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the WFR01 up_kernel, which still reduces these short tiles with dynamic splits. Last column
  is the minimum ratio across all 56 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | Q8 · T2 (μs) | A/B | Q4_K · T4 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 2080 Ti | 8.475 → 7.115 | 1.191× | 8.049 → 7.089 | 1.135× | 1.058× |
| RTX 3090 | 6.192 → 5.411 | 1.144× | 7.000 → 6.048 | 1.157× | 1.088× |
| RTX 4060 Ti | 5.064 → 4.844 | 1.045× | 5.441 → 4.869 | 1.117× | 0.993× |
| RTX 4070 Ti | 4.587 → 4.256 | 1.078× | 5.258 → 4.604 | 1.142× | 1.039× |
| RTX 4070 Ti SUPER | 4.628 → 4.272 | 1.083× | 5.031 → 4.432 | 1.135× | 1.060× |
| RTX 4090 | 4.611 → 3.954 | 1.166× | 5.071 → 4.399 | 1.153× | 1.089× |

- **Decision.** Stack on WFR01. In short calls up CTAs add the partials themselves, with no standalone reduction. Instantiate the four-split reduction directly in this kernel. Other split counts and Q8 Init and Plain entries use the old dynamic loop. Those two layouts had repeatable regressions during the experiment. No changes to the GEMM, weights, quantization or scheduling law. Checked BF16 mixed rows, FP32 residual updates and inject values bitwise across Q8, Q4_K, Q5_K and Q6_K layouts with and without merged inject rows.

### WFP04. Resolve accepted Qwen PLE rows directly
- **Regime.** Qwen4 and Qwen3.8 Flash-Next speculative commit. The
  model creates a parent chain for every accepted path, even though
  each row's predecessor is exactly the previous row.
- **Law.** Use implicit chain indices for the model. In commit, read
  each old or new history entry once before any stores. Explicit
  trees still walk from the accepted tip, once over the horizon.
- **Frozen prediction.** 1.3–1.8× over parent fill + commit at B=1–16
  and H=2048,2560. Include standalone explicit-tree controls.
- **Acceptance.** Bitwise state and token history, including rejected
  entries, shuffled slots and short tips. Require ≥1.05× on multiple
  generations with no reliable active regressions >3%.
- **Observed.** Speculative PLE commit. The two example columns include the model's chain construction in A and only the commit in B.
  All active cells across both sweeps have a geometric mean of 1.930×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the be4cf0f8b commit kernel with explicit parent generation for model calls. Last column
  is the minimum ratio across all 54 timed cells including controls for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H2048 B1 T8 (μs) | A/B | H2560 B4 T16 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 6.652 → 3.356 | 1.982× | 6.496 → 3.568 | 1.821× | 1.124× |
| RTX 2080 Ti | 5.857 → 2.898 | 2.021× | 5.594 → 2.862 | 1.954× | 1.117× |
| RTX 3090 | 4.632 → 2.272 | 2.039× | 4.816 → 2.508 | 1.920× | 1.150× |
| RTX 4060 Ti | 3.598 → 1.818 | 1.979× | 4.867 → 2.446 | 1.990× | 1.181× |
| RTX 4070 Ti | 3.502 → 1.772 | 1.976× | 4.182 → 2.333 | 1.792× | 1.125× |
| RTX 4070 Ti SUPER | 3.431 → 1.736 | 1.977× | 4.032 → 2.144 | 1.881× | 1.133× |
| RTX 4090 | 3.647 → 1.808 | 2.017× | 3.864 → 2.000 | 1.932× | 1.147× |
| RTX 5070 Ti | 3.552 → 1.984 | 1.790× | 3.808 → 2.464 | 1.546× | 1.065× |
| RTX 5090 | 3.424 → 1.952 | 1.754× | 3.968 → 2.336 | 1.699× | 1.065× |

- **Decision.** The model can pass an implicit chain. Read the nine history sources in a single backwards walk before any stores. Explicit parents remain valid, with at most eight parent loads for the convolution horizon instead of 36. The separate token history follows its existing order. No changes to slot movement. Checked the complete state including guard zones, token histories, mixed rejected and accepted requests, permuted slots, and an independent path oracle.

### WFP05. Evaluate speculative Qwen PLE convolution as a chain
- **Regime.** During verification the convolution sees a regular
  chain and must preserve old state until acceptance. Staged
  engram tables bypass device hashing altogether.
- **Law.** Let normalized output mark a speculative call, with an
  omitted parent table selecting the chain. Resolve the 3, 6, 9 tap
  distances arithmetically and skip the state update. The verify
  call needs neither a parent fill nor a parent buffer.
- **Frozen prediction.** 1.1–1.4× versus parent fill + post at H=2048
  and 2560, T=4–32, B=1–16, including WFP03 normalization reuse.
- **Acceptance.** Byte-exact residuals and normalized inputs,
  read-only state, ordered tree and plain control calls intact.
  Require ≥1.05× on multiple generations without reliable losses >3%.
- **Observed.** Verify convolution. The two example columns include explicit chain construction in A and implicit chains in B.
  All active cells across both sweeps have a geometric mean of 1.151×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the WFP03 post kernel with explicit parent generation for verify calls. Last column
  is the minimum ratio across all 34 timed cells including controls for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H2048 B1 T8 (μs) | A/B | H2560 B4 T16 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 10.264 → 8.376 | 1.225× | 62.976 → 56.320 | 1.118× | 0.995× |
| RTX 2080 Ti | 8.518 → 7.062 | 1.206× | 58.806 → 51.766 | 1.136× | 0.991× |
| RTX 3090 | 7.910 → 6.464 | 1.224× | 43.968 → 38.656 | 1.137× | 0.981× |
| RTX 4060 Ti | 8.736 → 7.300 | 1.197× | 67.326 → 58.112 | 1.159× | 0.997× |
| RTX 4070 Ti | 7.836 → 6.592 | 1.189× | 38.400 → 33.280 | 1.154× | 0.992× |
| RTX 4070 Ti SUPER | 6.048 → 5.262 | 1.149× | 36.542 → 32.256 | 1.133× | 0.991× |
| RTX 4090 | 5.167 → 4.373 | 1.181× | 22.508 → 20.480 | 1.099× | 0.991× |
| RTX 5070 Ti | 7.360 → 6.336 | 1.162× | 41.984 → 37.354 | 1.124× | 0.991× |
| RTX 5090 | 5.184 → 4.282 | 1.211× | 21.444 → 19.768 | 1.085× | 0.979× |

- **Decision.** Use the normalized output to distinguish speculative calls from ordinary ones. This lets a verify call use implicit chain indices for both hashing and convolution. Only a genuine tree needs explicit parents. The plain decode path still updates history, while verification leaves it intact. Depends on WFP04 because the chain constructor has no remaining callers and is deleted here. Checked bitwise residual and normalized values, state preservation, explicit trees, ordinary history updates, permuted slots and guard zones.

### WFM04. Commit the final three Mamba2 convolution inputs directly
- **Regime.** Nemotron speculative verification commits a prefix of each
  row, retaining just three convolution taps per channel.
- **Law.** Read the three required elements of old history concatenated
  with the accepted prefix. A full window needs no old reads. Handle
  short prefixes and shared source/destination in place.
- **Frozen prediction.** 1.15–1.6× over conv_fold_kernel for prefixes
  of 4–32 columns, with a negligible change on short prefixes.
- **Acceptance.** Byte-exact mixed commits, in-place and distinct
  slots. Require ≥1.05× on multiple generations without reliable
  losses above 3%.
- **Observed.** Nemotron convolution commit. A is the original rolling window. B loads the final three taps directly.
  All active cells across both sweeps have a geometric mean of 1.102×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is conv_fold_kernel in be4cf0f8b. Last column
  is the minimum ratio across all 48 timed cells including controls for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H64 B1 W8 (μs) | A/B | H32 B4 W16 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 2.636 → 2.320 | 1.136× | 3.048 → 2.724 | 1.119× | 1.002× |
| RTX 2080 Ti | 2.203 → 1.937 | 1.138× | 2.472 → 2.257 | 1.095× | 0.999× |
| RTX 3090 | 1.784 → 1.560 | 1.144× | 2.140 → 1.903 | 1.125× | 0.997× |
| RTX 4060 Ti | 1.680 → 1.539 | 1.092× | 2.434 → 2.312 | 1.053× | 0.993× |
| RTX 4070 Ti | 1.519 → 1.375 | 1.105× | 1.984 → 1.824 | 1.088× | 0.999× |
| RTX 4070 Ti SUPER | 1.576 → 1.424 | 1.106× | 2.131 → 1.952 | 1.092× | 1.008× |
| RTX 4090 | 1.423 → 1.251 | 1.138× | 1.776 → 1.614 | 1.101× | 1.006× |
| RTX 5070 Ti | 1.280 → 1.120 | 1.143× | 1.696 → 1.568 | 1.082× | 1.000× |
| RTX 5090 | 1.213 → 1.054 | 1.151× | 1.292 → 1.117 | 1.158× | 1.000× |

- **Decision.** The final three columns of the old history concatenated with the accepted inputs determine the state. Read each of the three sources before overwriting any of this channel's state. This preserves in-place commits and has no cost growing with the accepted prefix. The recurrent-state scan is unchanged. Checked the full BF16 pool against a CPU oracle and the original kernel, including spare destinations, in-place commits, mixed lengths and zero acceptance.

### WFM10. Hide short-row Mamba2 convolution latency within a channel
- **Regime.** Nemotron decode and speculative verification, 1–15
  projected columns per row. WFM01 already interleaves longer rows.
- **Law.** Fetch the four contiguous BF16 filter taps together and
  expose independent time loads for a small strip of positions per
  thread. The four ordered FP32 FMAs depend on four raw samples
  rather than on the previous output. No extra CTAs or input halos
  are needed and the final three raw samples remain in registers.
- **Frozen prediction.** 1.10–1.5× for verification widths 4–12.
  Compare against the WFM01 production kernel. Include 1–3-column,
  bias-free, ragged-width and recording controls to bound dispatch.
- **Acceptance.** Byte-exact outputs, raw verification records and
  history including spare destinations. At least 1.05× on multiple
  generations with no reliable active-cell losses beyond 3%.
- **Observed.** Nemotron four-tap convolution. Active rows are T=4–15, or T≥16 with a full number of eight-position tiles and no extra record writes. Inputs and outputs are disjoint.
  All active cells across both sweeps have a geometric mean of 1.267×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is WFM01 (42a95e0d4), including its temporal CTA split for longer rows. Last column
  is the minimum ratio across all 120 active cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H64 B1 T8 verify (μs) | A/B | H32 B4 T12 store (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.584 → 2.712 | 1.322× | 4.880 → 3.648 | 1.338× | 1.069× |
| RTX 2080 Ti | 2.856 → 2.161 | 1.321× | 3.856 → 2.876 | 1.341× | 1.091× |
| RTX 3090 | 2.752 → 2.068 | 1.331× | 3.640 → 2.562 | 1.420× | 1.042× |
| RTX 4060 Ti | 2.139 → 1.597 | 1.339× | 2.814 → 2.016 | 1.396× | 1.033× |
| RTX 4070 Ti | 2.100 → 1.544 | 1.360× | 2.768 → 1.920 | 1.442× | 1.053× |
| RTX 4070 Ti SUPER | 2.201 → 1.600 | 1.376× | 2.912 → 1.984 | 1.468× | 1.032× |
| RTX 4090 | 2.256 → 1.670 | 1.351× | 2.912 → 2.016 | 1.444× | 1.050× |
| RTX 5070 Ti | 2.432 → 1.600 | 1.520× | 3.167 → 2.016 | 1.571× | 1.120× |
| RTX 5090 | 2.540 → 1.692 | 1.502× | 3.292 → 2.043 | 1.611× | 1.046× |

- **Decision.** WFM01 schedules independent eight-column prefill CTAs with input halos. This change overlaps reads within one channel. Stage four raw projected columns in registers before computing their outputs, then run the original four ordered FP32 FMAs and shift history in time order. Reuse the projection overlap guard for both tiling and read-ahead. Fewer than four positions or a partial final strip use scalar steps. Merely unrolling with packed filter loads had at best 1.011× locally. Explicit read-ahead worked without packing or an alignment dispatch. A test routing rows shorter than four through that loop dropped to 0.935×, so they keep the scalar kernel. A first expansion to all tiles lost 3.5% with long verify records on RTX 2080 Ti and 5.2% on ragged T22 on RTX 4070 Ti. Reading eight columns at once did not reliably fix this. Retain the WFM01 kernel for partial prefill tiles and for long rows that also record every raw input. Checked the full output, state, raw records, permutation of slots, spare states, strided input, ragged channel counts and bias-free controls. The harness also compared against FP64 convolution and exact BF16 history.

### NA02. Strip-mine the Q/K/V and relative-bias preparation at their exact widths

- Gap-map regime and counted law. Inkling 2 QKV prepare, 24 query heads, eight KV heads and 16 relative channels. All 64 warps per column execute a generic eight-step predicated loop twice despite 40 rows having four live stripes and the remaining 24 only half a stripe. Resolve the two widths and input gain paths before the reduction, preserving each lane's summation order. Test one or several warps per CTA.
- Prediction before timing. 1.15–1.80x speedup for T=1–512, both relative position schedules, D128 and Dr16. Compare with

### NA03. Deinterleave split statistics and payloads in the Inkling attention join

- Gap-map regime and counted law. Inkling 2 flash decode. A split has 130 floats. Its payload is two floats off a 16-byte boundary and stride-four scalar loads touch four sectors per eight lanes for each of four coordinates. Use successive split stripes per lane and expose the fixed maximum of 16 splits. Hold each payload's read path separate from its normalization chain, without changing sum order.
- Prediction before timing. 1.12–2.20x speedup for D128, split counts 2–16 including odd tails, 24 query heads. Compare with

### NA04. Move Inkling grouped attention exchange into lane-major shared banks

- Gap-map regime and counted law. Inkling 2 attention with three queries per KV head. For each of the four warps, all three accumulators write four FP32 channels per lane. The scalar [4*lane+j] writes and reads step over four banks per lane on all listed GPUs. Store lane-major stripes, retaining neighbor pairs for input and output and eliminating the dead width checks of a full D128 head.
- Prediction before timing. 1.08–1.40x speedup for D128, G3, short decode and sliding or paged longer windows, single and multiple splits. Compare with

### NA01. Map BF16 KV writes to an image, column and head without row division

- Gap-map regime and counted law. Inkling 2 attention, append [128,8,T,B]. The linear CTA index in the BF16 writer takes a runtime 64-bit quotient by head count and a second quotient by row width before the first binding lookup. At 128 channels and eight heads one column is exactly four warps of 16-byte chunks per plane. A CTA per column with a separate batch axis removes both quotients and allows early K and V reads.
- Prediction before timing. 1.12–1.65x speedup for T=1–512, image and paged, B=1–4, D64/128 and multiple head counts where a column fits one block. Compare with

### NA05. Pack D256 tiled merge fragments, including inverse rotation

- Gap-map regime and counted law. Tiled FP8 and rotated K8V4 attention issue eight FP32 loads per lane per split and eight output stores. Group four adjacent dimensions per access and compute the low Hadamard butterfly stages locally before lane exchange.
- Prediction before timing. 1.08–1.6x speedup for tiled prompts of at least two splits. Compare with

### NA07. Pipeline prompt rescaling independently of value folds

- Gap-map regime and counted law. Each FP16 prompt block pays two exponentials under a dependent online maximum and rereads the inactive suffix. Compute maxima and exponentials per lane for 32 blocks before the ordered sum and skip inactive tail loads.
- Prediction before timing. 1.1–1.5x speedup for long parallel prompt runs with 16 or more blocks. Compare with

### NA06. Stream sliding ring numerators in a single trip

- Gap-map regime and counted law. The ring merge loops over all splits two or four times with a shared weight round trip. One lane already owns each statistic at the plan limit of 32. Broadcast directly, issue adjacent values in one load and keep all sums live.
- Prediction before timing. 1.3–2.8x speedup for split sliding-window attention at 8 to 32 live splits. Compare with

### NA08. Fold narrow natural-score partitions within one warp

- Gap-map regime and counted law. The causal merge spends the majority of its threads on a handful of statistics. Replace block exchange with a warp for up to 32 partials, retaining the score reduction order.
- Prediction before timing. 1.2–2.0x speedup for nonaligned short contexts with a small partition target. Compare with

### NA09. Visit occupied INT8 QSA partials in bitmap order

- Gap-map regime and counted law. A Qwen4 row merge streams all 17 D256 vectors even for unoccupied partitions. Use the maximum plane as a 17-bit directory, never read omitted values or sums and pipeline the live entries in order.
- Prediction before timing. 1.2–2.0x speedup for one through eight populated INT8 row partitions, with and without gating. Compare with

### NA16. Fold independent Gemma attention statistics ahead of output loads

- Gap-map regime and counted law. A warp keeps several independent statistics and value paths. Empty suffixes and the dependency on normalizers stall narrow combine grids. Reorder statistic and gate work or specialize small split bounds.
- Prediction before timing. 1.05–1.3x speedup for skinny Gemma split grids. Compare with

### NA15. Route sparse DSA gathers by live tile occupancy

- Gap-map regime and counted law. Each sparse DSA row has a bounded front of matching keys. The launch duplicates control work and reissues selected metadata and scale lookups per tile. Jointly preload and reuse live descriptors or specialize the known extent.
- Prediction before timing. 1.08–1.35x speedup for multi-tile DSA sparse attention. Compare with

### NA24. Keep drafter query fragments in lane registers from initial load

- Gap-map regime and counted law. The query is consumed by one warp and loaded exactly once per split. Replace staging and two barriers with a warp-local gather into A registers.
- Prediction before timing. 1.05–1.2x speedup for short DFlash queries and few context tiles. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

Specialize the live stripes for D128, Dr16. Each warp still reduces a
single head. Only Q and R require the position scaling. Keep the dynamic
kernel for every other width. A one-warp CTA alone fell short of 1.05× on
Ada. The shared cost of issuing a CTA matters here. Eight warps regressed on
the smaller shapes, so use four and reject the unused warps before any loads.

The input includes 12, 15, 24 and 32 heads, including the deployed 24/8
geometry, 1 to 512 columns, both full and local scaling, and positions on
both sides of the log threshold. Reset the buffers before each leg. Replays
then operate in place. The prediction holds in aggregate, not at every short
width. Added FP64 checks for an incomplete block and a generic-width control.
At D128 each lane reads four unit-stride stripes of each 130-float record.
Resolve the split count once at dispatch. The maximum stays bounded by the
existing kAttnMaxSplit. Keep the old kernel for other widths and the sink
and all split additions in the original order. Price is fifteen small join
instances. No new temporary storage.

The fixed fan-in alone allowed a multiply-add reordering in an early build.
Explicit round-to-nearest FMAs restored exact BF16 results. Rejected partial
unrolls gave at best 1.032× on the initial sweep. The stress sweep forces
every split count from 2 through 16. The separate routed sweep computes the
actual split count from the SM count, eight KV heads and the number of columns.
The forced 12-split GV100 case misses the target. For that card with eight KV
heads the runtime takes 16 splits at one column and 10 at two. Other geometries
could still encounter that count. Public tests add short, ragged and paged calls.
Use compile-time full fragments in the grouped attention producer at
D128. Eliminate per-lane bounds checks on Q/K/V and accumulator exchange.
Keep runtime rsqrt of the width even there. Folding it to a constant
changed FP32 partial bytes in an early prototype. Both one-split output
and multiple-split temporary records are checked byte for byte.

Measured groups 1 through 4 at eight KV heads, D128 and Dr16, 1 to 64
columns per sequence and key lengths through 4105. Include ring, image and
paged storage. Public FP64 checks include a narrower head. The originally
predicted shared-memory conflict was not the main cost. Reorienting the
scratch stripes did not improve the full-width variant (1.566× versus
1.568× on 4070 Ti SUPER). The much larger saving comes from resolving the
head width itself. Retain the original scratch layout and ring arithmetic.
Inkling 2 calls gemma4_kv_append for its prepared BF16 key and value rows.
One CTA per token with the batch row on grid.y removes both runtime index
divisions. Read through the original binding and respect the stored count
before reading either input plane. No change to FP8 or the fused Gemma 4 writer.

Test D64 and 128, Hkv 4, 8, 12 and 16, batches 1, 2, 4 and 8. Both image
and shuffled page tables include partial and fully suppressed rows. The
initial 512-column sweep fell as low as 0.772×. One CTA per head was worse,
down to 0.151×. Restrict the optimization to at most 128 total columns, with
32 to 256 threads per column. Larger calls keep the flat writer. The geometric
mean is within the prediction, with a few cells below target. Added a public
test of all slots on both sides of the boundary, including ring wrap.
## Scope

Assign four adjacent dimensions per half to each lane, including the two low
rotation stages. Keep the 256-point Hadamard butterfly order. Issue both
statistics from the reserved capacity and select only live entries. Preserve
scalar BF16 stores for offset output views. The test covers four geometries,
widths 81 through 512, the device plan for an 8192-key envelope, all live split
counts up to that target and three validity modes. Check offset and aligned
outputs. Time only aligned outputs. B in the CSV is KV heads.

The scalar-store pilot failed. The packed-store version improved K8V4, with
smaller gains on Volta and Turing. Keep FP8 unchanged. Grids above 4096 rows
can exceed 32 MiB of partials and reached 0.84x in the broader sweep, so keep
their existing kernel too. The smaller grids also have individual losses.
The table reports the isolated merge, including forced standalone coverage
where the complete codec is unavailable. The public K8V4 oracle adds the
first tiled width and both sides of the dispatch threshold.
## Scope

Scan the online maximum independently of the running sum in groups of 32.
A lane computes the two rescalings for its block. Keep the sum serial and
round every intermediate mean through FP16 exactly as the sweep does.
Skip empty panels. The dense four-block loop has no per-block predicates.
The tail handles holes. No extra storage or launches.

The first version only helped sparse panels. An explicit next-panel pipeline
added register pressure. The final version specializes full panels and limits
dispatch to at most 32 CTAs and at least 16 blocks. Shorter launches and
larger grids stay on the original code. The public operator test compares the
threshold and its neighbor to a wide sweep. Prompt dispatch requires SM80 or
later. Volta and Turing are standalone stress checks only.

Use all four head pairs, 16 through 95 blocks, fresh and resumed state,
intermediate and final outputs. Check either the BF16 destination or the
updated half values and FP32 statistics. Include deliberately sparse panels
with holes as stress tests. The main comparison without those is listed
separately. B denotes KV heads.
## Scope

Each sliding-window split plan reserves at most 32 statistics. Let each lane
keep its weight and broadcast it in the loop that accumulates all four D128
components together. Keep the same warp reductions, per-component FMA order
and division. The aligned store has a scalar fallback, tested with a one-BF16
offset. This changes neither the ring producer nor the separate context
attention merge.

Sweep 16 and 32 heads, 1 to 16 queries, batches 1/4/8 and 2048/4096 windows.
Include prefix truncation, invalid positions and short live contexts in long
captures. N denotes the requested live count before invalid-lane masking.
Only aligned stores are timed. Grids with more than 512 rows suffered up to
21 percent losses in the pilot. D64 was near parity at long split counts.
Keep both on the existing path. Even small grids have individual losses.
The operator test adds split-panel tails across the grid boundary.
## Scope

Replace the 256-thread shared-memory stage by four independent warp CTAs
for a D256 row when at most eight splits fit. Each owns two adjacent
dimensions per lane and preloads its four or eight float2 values alongside
the statistics. Preserve the order of the denominator tree (only the first
warp can have a nonzero total), the zero-weight skip and the gate rounding.
Keep rotated outputs, BF16 log-domain attention and larger capacities on
their prior paths. No change to the original SASS-counted kernel.

The first warp experiment regressed with serial loads. A sixteen-entry
register panel also had pronounced losses. Test the final four and eight
entries at matching capacity on all four geometries, widths 1 to 32,
single and multiple batches, aligned and evenly distributed keys, masked
outputs and gates. D denotes the baseline chunk, id the register slots.
The legacy bitwise test additionally covers stale NaNs, partially live
panels and the return to the block path.
## Scope

The INT8 row attention producer marks an empty split only in the maximum
plane. Derive a bit mask from those entries. Read four occupied partials per
panel with vector loads and prefetch the BF16 output gate. Keep the online
fold, division and output rounding in their original order. This targets
row_attention.cuh, a different producer, state and fold from the union-sparse
attention merge. No selection policy change.

An ungated full row regressed in a forced pilot. Use the new path for gated
calls and for selection buffers of up to eight words. Each word covers at
most one split. The benchmark uses 16 and 24 heads, 1 to 64 rows, 0 to 17
live partitions and extra holes with poisoned sums. For ungated launches it
models envelopes up to eight words. The real dispatch needs SM80+. Results
on the two older boards exercise the isolated fold only. Include a nonzero
first-group offset and compare every BF16 byte including untouched margins.
The public FP64 oracle adds gated, ungated and ragged cases.
## Scope

Instantiate a smaller form of the existing eight-chain Gemma attention
combine. A warp keeps four float4 partials. Two warps cover up to eight
splits. The reduction and chain ordering, PDL waits, grid, KV split plan and
sink handling are unchanged. Fully unrolled single-warp accumulation
regressed. Two and four warp variants above eight splits were inconsistent,
so retain the existing four and eight warp forms there.

Compare against the production four-warp form for 2–8 splits with D64,
D128, D256 and D512, runtime and fixed groups, sinks, repeated final
positions and windows. Some combinations force a form in isolation. The
test times the combine in a graph, without concurrent producers or
projections. On larger GPUs the smallest grids can be close to parity.
The bitwise test checks the crossover against the independent reference.
## Scope

Resolve the sparse tile's selected indices and page translations in parallel,
broadcast each needed row within the warp and share that address between K
and V. Transfer BF16 directly to padded shared rows with zero fill where
async copy exists. FP8 keeps the same ordered scale and conversion.
On synchronous targets the BF16 path retains the original load schedule
because paged tails lost throughput with the tested alternatives.

Exercise the same split policy as the public op, 1–384 columns, 4/8/12/16
heads, both storage formats and 33–2048 selected keys. Include physical
slot order, shuffled page tables and ragged pages with empty columns.
Verify every split record including neutral records and final direct outputs.
The short paged cases can still lose, especially when only a few lanes
hold live indices. The table includes the unchanged BF16 control.
## Scope

For split sliding-window attention with at most two warps per CTA,
issue the first key tile ahead of Q. A lane can directly load the four
BF16 pairs that form its A fragment. Each query is private to one warp.
Skip shared Q staging and the two corresponding barriers. Also simplify
the tile interval math for this schedule. Co-staging Q through the other
shared buffer gained little, and interval math alone did not pass the gate.
Keep one change for the working combination.

The D64, D128 group four and D128 group eight profiles use the production
2048 and 4096 window plans. Time partials including inactive splits,
wraps, causal and symmetric blocks, mixed validity, BF16 and G64 INT8
where supported. Check the full FP32 partial and statistics buffers.
Direct routes, larger CTAs and other policies keep the old schedule.
Blackwell showed smaller gains and some individual regressions.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA24 parent.
Synthetic CUDA Graph kernel timing on the listed GPUs against the NA15 parent.
Synthetic CUDA Graph kernel timing on the listed GPUs against the NA08 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| gv100 | 336 | 5.402 | 3.175 | 1.702× | 1.063× | 336 | 0 |
| 2080ti | 336 | 3.881 | 2.912 | 1.333× | 0.961× | 333 | 1 |
| 3090 | 336 | 3.058 | 2.233 | 1.369× | 1.004× | 283 | 0 |
| 4060ti | 336 | 3.331 | 2.165 | 1.538× | 1.017× | 325 | 0 |
| 4070tis | 336 | 2.481 | 1.792 | 1.384× | 1.014× | 325 | 0 |
| 4070ti | 336 | 2.389 | 1.745 | 1.369× | 1.013× | 322 | 0 |
| 4090 | 336 | 2.604 | 1.722 | 1.512× | 1.027× | 329 | 0 |
| 5070ti | 336 | 2.732 | 1.615 | 1.691× | 1.288× | 336 | 0 |
| 5090 | 336 | 2.580 | 1.445 | 1.786× | 1.282× | 336 | 0 |
| All | 3024 | 3.056 | 2.021 | 1.512× | 0.961× | 2925 | 1 |
| 24 heads | 756 | 3.332 | 2.134 | 1.562× | 1.022× | 744 | 0 |
| T ≤ 8 | 1008 | 1.522 | 1.279 | 1.190× | 1.004× | 921 | 0 |
| T ≥ 128 | 720 | 10.846 | 4.908 | 2.210× | 1.433× | 720 | 0 |
| gv100 | 136 | 3.442 | 2.490 | 1.383× | 0.974× | 130 | 4 |
| 2080ti | 130 | 2.528 | 1.576 | 1.604× | 1.335× | 130 | 0 |
| 3090 | 138 | 2.471 | 1.649 | 1.498× | 1.231× | 138 | 0 |
| 4060ti | 114 | 1.910 | 1.290 | 1.481× | 1.215× | 114 | 0 |
| 4070tis | 130 | 1.969 | 1.318 | 1.494× | 1.212× | 130 | 0 |
| 4070ti | 126 | 1.877 | 1.254 | 1.498× | 1.224× | 126 | 0 |
| 4090 | 160 | 2.054 | 1.429 | 1.437× | 1.203× | 160 | 0 |
| 5070ti | 132 | 1.882 | 1.152 | 1.634× | 1.294× | 132 | 0 |
| 5090 | 182 | 1.921 | 1.182 | 1.626× | 1.297× | 182 | 0 |
| All | 1248 | 2.179 | 1.436 | 1.517× | 0.974× | 1242 | 4 |
| Routed, Hkv 8 | 366 | 2.001 | 1.360 | 1.471× | 1.208× | 366 | 0 |
| Forced fan-in | 882 | 2.258 | 1.469 | 1.537× | 0.974× | 876 | 4 |
| gv100 | 1134 | 27.151 | 17.993 | 1.509× | 1.110× | 1134 | 0 |
| 2080ti | 1134 | 25.589 | 16.575 | 1.544× | 1.232× | 1134 | 0 |
| 3090 | 1134 | 19.797 | 12.467 | 1.588× | 1.217× | 1134 | 0 |
| 4060ti | 1134 | 22.215 | 14.251 | 1.559× | 1.182× | 1134 | 0 |
| 4070tis | 1134 | 15.979 | 9.768 | 1.636× | 1.306× | 1134 | 0 |
| 4070ti | 1134 | 18.103 | 11.167 | 1.621× | 1.195× | 1134 | 0 |
| 4090 | 1134 | 13.357 | 7.967 | 1.676× | 1.301× | 1134 | 0 |
| 5070ti | 1134 | 15.925 | 9.528 | 1.671× | 1.289× | 1134 | 0 |
| 5090 | 1134 | 11.618 | 6.786 | 1.712× | 1.314× | 1134 | 0 |
| All | 10206 | 18.194 | 11.289 | 1.612× | 1.110× | 10206 | 0 |
| G3 | 4536 | 27.022 | 17.771 | 1.521× | 1.110× | 4536 | 0 |
| Single split | 1752 | 59.651 | 41.320 | 1.444× | 1.110× | 1752 | 0 |
| Multiple splits | 8454 | 14.225 | 8.627 | 1.649× | 1.126× | 8454 | 0 |

### W3F11. Batch checkpoint transport for recurrent and convolution histories
- **Regime and cost law.** The recurrent state image stores all convolution layers and all recurrent layers in two packed host arrays, interleaved by layer and slot in device pools. Replace 2L separate transfer calls with two pitched copies. In-device fork and fill can use the same validated regular geometry. Unlike the CUDA grid used for short rings this should let the DMA engines do the transfer, especially for asymmetric narrow recurrent or convolution history.
- **Frozen prediction.** 1.15–3× on the smaller histories, in particular a one-element recurrence and a 48–128 KiB convolution. Wide recurrent states above 512 KiB per layer may saturate the bus. Test in both directions and retain ordinary transfers for saturated or irregular layouts.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 3.274× geometric mean over 756 GPU and shape pairs. Minimum 1.012×. Before is the existing 2L separate async commands for an L-layer slot, after is two 2-D async commands. Host transfers use pinned buffers. Widths are bytes. Device copies use distinct stride and slot indices for source and destination.
- **Method.** Time repeated sequences on a non-blocking stream, two per event for host transfers and six for device transfers, with all initialization outside events. This includes any GPU wait for the next command to be queued. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | 24 layers checkpoint in μs | 24 layers fork in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 254.692 → 205.616 | 148.565 → 53.248 | 2.941× | 1.039× |
| RTX 2080 Ti | 277.672 → 240.104 | 120.619 → 54.952 | 2.649× | 1.031× |
| RTX 3090 | 197.348 → 161.700 | 118.713 → 37.367 | 3.336× | 1.036× |
| RTX 4060 Ti | 237.380 → 204.276 | 80.221 → 23.723 | 2.951× | 1.030× |
| RTX 4070 Ti | 186.284 → 158.448 | 68.248 → 14.677 | 3.443× | 1.036× |
| RTX 4070 Ti SUPER | 240.344 → 205.044 | 99.197 → 15.360 | 3.899× | 1.030× |
| RTX 4090 | 250.468 → 222.100 | 71.888 → 15.119 | 3.550× | 1.018× |
| RTX 5070 Ti | 126.684 → 106.548 | 54.605 → 14.601 | 3.310× | 1.026× |
| RTX 5090 | 126.016 → 105.568 | 54.671 → 14.573 | 3.572× | 1.012× |

- **Decision.** Use the regular pitches for both packed host and cross-pool device transport. By direction the geometric means were checkpoint 1.175× (minimum 1.018×), restore 1.543× (minimum 1.012×), fork 7.512× (minimum 1.505×), fill 8.437× (minimum 2.333×). Wide checkpoint cases are link-limited and benefit less.

### W3F12. Rotate Nemotron MTP hidden scratch buffers by parity
- **Regime and cost law.** A speculative chain stores its initial hidden in a carry buffer, then copies the output of each MTP pass back to the same fixed input. Start directly from the incoming hidden and alternate the two scratch roles. During catch-up orient the accepted-hidden selection so that the last output lands in AR storage without a trailing copy.
- **Frozen prediction.** 1.2–2.5× for the hidden preparation or commit pair including a real neighboring residual or selection kernel and the redundant copy at H=2048–8192, extents 2–7. Preserve per-step inputs and the final hidden, including single-step and ragged cases.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 1.931× geometric mean over 1053 GPU and shape pairs. Minimum 1.324×. Two isolated boundary operations. K=0 labels the prompt seed plus the first MTP activation packing (07d8d76cc). K=2,4,6 labels the decode alignment selection (c8d55a07d) plus its parity correction copy. Intermediate network computation is excluded from both measurements, so these are costs of the affected GPU operations, not full chains. No speculative round work is attributed to the removed copies after prefill step one.
- **Method.** CUDA Graph replays with 64 sequences per event. Single-column prefill and ragged selector batches, H=2048–8192 including the 2688-wide Nemotron 30B-A3B head. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | H2688 seed in μs | H2688 B8 K4 in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.780 → 2.504 | 2.956 → 1.624 | 1.761× | 1.324× |
| RTX 2080 Ti | 3.030 → 1.855 | 2.435 → 1.151 | 2.017× | 1.450× |
| RTX 3090 | 2.711 → 1.541 | 2.367 → 1.206 | 1.952× | 1.559× |
| RTX 4060 Ti | 2.066 → 1.170 | 1.876 → 0.928 | 1.936× | 1.602× |
| RTX 4070 Ti | 2.034 → 1.167 | 1.816 → 0.911 | 1.941× | 1.576× |
| RTX 4070 Ti SUPER | 2.079 → 1.191 | 1.899 → 0.967 | 1.939× | 1.596× |
| RTX 4090 | 2.240 → 1.256 | 2.087 → 1.047 | 1.958× | 1.608× |
| RTX 5070 Ti | 1.964 → 1.116 | 1.762 → 0.892 | 1.941× | 1.516× |
| RTX 5090 | 2.016 → 1.152 | 1.826 → 0.930 | 1.942× | 1.536× |

- **Decision.** Apply across the MTP draft domain. Prompt entry averaged 1.627×. Decode boundaries averaged 1.959× for even K. Odd K has no correction copy and no measured claim.

### W3F14. Keep a pooled GDP decode chain resident through all Householder steps
- **Regime and cost law.** The decode mixer launches one GDN batch update per Householder step, reading and writing the same FP32 state every step. Only the last q is nonzero and only the last readout feeds the gate. Load state once per tile, apply all steps in order, and publish state and one output. This is a multi-step, per-sequence device-selected slot operation distinct from a single GDN batch update or contiguous prefill.
- **Frozen prediction.** 1.4–3× for 2–8 Householder steps and B≤8 against repeated native GDN batch launches. Verify all state elements, untouched slots and the final readout exactly.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 2.645× geometric mean over 846 GPU and shape pairs. Minimum 1.433×. Before is one GDN batch update per step in sequence, with the same normalized transition and state precision (320b16acf). After is one final-readout update. Expansion and the final gathering or gate are unchanged and excluded.
- **Method.** CUDA Graph replays of 12 calls per sample when B<4 and four otherwise. State reset outside the timed interval. Test fresh state before timing, including all untouched slots and any output padding. The sweeps use normal stream ordering. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | H16 B1 S2 in μs | H32 B8 S4 in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 7.147 → 4.309 | 235.970 → 63.424 | 2.803× | 1.463× |
| RTX 2080 Ti | 6.579 → 3.893 | 268.586 → 69.932 | 3.028× | 1.495× |
| RTX 3090 | 5.291 → 3.243 | 166.656 → 45.632 | 2.777× | 1.433× |
| RTX 4060 Ti | 5.440 → 3.426 | 82.560 → 36.928 | 2.382× | 1.488× |
| RTX 4070 Ti | 4.395 → 2.662 | 55.680 → 22.208 | 2.416× | 1.544× |
| RTX 4070 Ti SUPER | 4.345 → 2.645 | 57.344 → 20.736 | 2.588× | 1.458× |
| RTX 4090 | 3.407 → 2.261 | 41.184 → 12.920 | 2.694× | 1.481× |
| RTX 5070 Ti | 4.095 → 2.553 | 50.176 → 17.920 | 2.562× | 1.515× |
| RTX 5090 | 3.243 → 2.048 | 29.654 → 10.160 | 2.616× | 1.453× |

- **Decision.** Use the new update for two through eight steps of a one-token GDP batch. Both the initial 16/32-head sweep and the subsequent 8/24/48/64-head sweep are included. Keep the existing update for a single step and larger counts.

### W3F15. Evaluate speculative GDP rows directly from their selected state tiles
- **Regime and cost law.** NemoChonk verification invokes a per-row state copy and then a direct GDN over each row. Neither the state after verification nor padded output lanes are observed. Read from multiple state slots in parallel without committing any state. Traverse only real value rows and read out at token boundaries.
- **Frozen prediction.** 1.3–4× for short recurrent-route verifies B=1–8, W=2–8, value widths up to 128, relative to paired state copy + strongest current direct GDN. Check all active readouts and input-state immutability. Keep chunked routes unchanged.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Follow-up prediction.** Single-row verification and longer commits exposed the cost of the dynamic recurrence loop on a few newer GPUs. Issue the next key, value and gates before the current transition. Also try a statically bounded transition-only window for 2–6 steps, where the direct control uses register staging. Expect another 1.05× on latency-limited rows. Exclude any persistently slower group.
- **Observed.** 2.668× geometric mean over 2268 GPU and shape pairs. Minimum 1.050×. Before is a vectorized state copy (9e881c715) plus the published GDN recurrence per row (320b16acf), including register windows through six columns and the original lane or staged dispatch above six. After is one verification grid. Activation expansion and the subsequent gate are unchanged.
- **Method.** CUDA Graph replays of 12 calls per sample when B<4 and four otherwise. State reset outside the timed interval. Test fresh state before timing, including all untouched slots and any output padding. The sweeps use normal stream ordering. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | H16 B1 S2 W2 D128 in μs | H32 B4 S4 W3 D64 in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 7.787 → 5.121 | 80.896 → 24.576 | 2.976× | 1.381× |
| RTX 2080 Ti | 7.069 → 4.471 | 68.672 → 25.222 | 2.866× | 1.385× |
| RTX 3090 | 5.760 → 4.139 | 53.248 → 19.968 | 2.637× | 1.271× |
| RTX 4060 Ti | 6.336 → 4.267 | 58.008 → 26.198 | 2.324× | 1.307× |
| RTX 4070 Ti | 5.118 → 3.285 | 40.448 → 17.408 | 2.470× | 1.254× |
| RTX 4070 Ti SUPER | 4.736 → 3.328 | 39.272 → 16.128 | 2.549× | 1.262× |
| RTX 4090 | 3.875 → 2.791 | 31.156 → 9.622 | 2.917× | 1.235× |
| RTX 5070 Ti | 4.267 → 3.072 | 35.840 → 14.564 | 2.524× | 1.050× |
| RTX 5090 | 3.477 → 2.711 | 28.140 → 8.428 | 2.831× | 1.050× |

- **Decision.** Use the existing recurrent route only, on 2–4 steps and 2 or more tokens. Up to six expanded columns all batches and value widths are eligible. Beyond six columns and below 16 use at least two sequences and at most half the padded depth. This retains the staged path for a single long row or dense value states. The ungated pilot reached 0.804× on those rows. Trying a rolling prefetch lowered the pilot minimum to 0.790×. A fresh sweep exercises all measured active regimes on 8 through 64 heads.

### W3F23. Separate GDN folds from producer completion
- **Regime and cost law.** The GDN split-K plan launches spinning consumer CTAs in the same grid as producers. Run the existing independent producers together without publication counters and a second grid for folds using ordinary cached loads. CUDA stream order guarantees visibility without relying on undocumented block launch order.
- **Frozen prediction.** 1.15× on prompt widths above one tile, where removing per-CTA completion fences and polling amortizes another launch. Measure all widths against the existing single grid.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 1.119× geometric mean over 72 GPU and shape pairs. Minimum 1.007×. Before is the published GDN norm and control split-K kernel on be4cf0f8b. After includes both producer and fold launches, with x, h, both weight planes and partials charged against L2 at BF16 storage size.
- **Method.** CUDA Graph replays with six complete control operations per sample. All cells below have T=1024, with both BF16 and Q8 rows. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | D2048 Q8 in μs | D4096 BF16 in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| RTX 4060 Ti | 36.437 → 31.373 | 48.889 → 44.475 | 1.141× | 1.099× |
| RTX 4070 Ti | 25.064 → 20.992 | 33.091 → 29.179 | 1.164× | 1.093× |
| RTX 4070 Ti SUPER | 22.528 → 19.827 | 30.037 → 27.561 | 1.107× | 1.063× |
| RTX 4090 | 15.349 → 13.748 | 19.797 → 18.373 | 1.082× | 1.045× |
| RTX 5070 Ti | 18.367 → 15.296 | 24.519 → 22.124 | 1.145× | 1.106× |
| RTX 5090 | 10.348 → 9.269 | 12.731 → 12.644 | 1.078× | 1.007× |

- **Decision.** Apply on full 1,024-token passes when the working set fits in L2. Shorter and nonresident trials on the same nine GPUs averaged 1.060× with a 0.913× minimum. Keep the existing single grid there, including on GV100, 2080 Ti and 3090 for these shapes.

### W3F27. Transpose GDN chain cooperation to keep only live rows
- **Regime and cost law.** After separating the expensive fold stage, wide control CTAs still reserve six MMA outputs and load 96 weight rows even when the prompt has 16 or 32 heads. Compile the exact number of 16-row tiles for the common head groups, including the dominant 32-head case, and avoid inactive staged operands.
- **Frozen prediction.** 1.15× on short and medium prompt controls with at most 32 heads. Compare both prior single-grid and W3F23 producer/fold, using the faster for acceptance.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 1.087× geometric mean over 756 GPU and shape pairs. Minimum 0.978×. Before is the W3F23 choice of a single grid or separate fold, inclusive of the fold in both cases. After changes only the projection work per wide control CTA, with no change to dispatch between fold schedules.
- **Method.** CUDA Graph replays with 24 control operations at T33, 12 at T64–128 and six at larger widths. Each cell uses the same schedule as its baseline. The single-grid and separate-fold trials are alternatives for the same change. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | D2048 T64 Q8 in μs | D4096 T1024 BF16 in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 27.349 → 24.448 | 154.880 → 143.531 | 1.112× | 1.045× |
| RTX 2080 Ti | 9.843 → 8.561 | 84.905 → 77.673 | 1.154× | 1.065× |
| RTX 3090 | 7.973 → 7.307 | 51.992 → 47.613 | 1.105× | 1.000× |
| RTX 4060 Ti | 5.717 → 5.217 | 44.612 → 41.649 | 1.087× | 1.003× |
| RTX 4070 Ti | 5.818 → 5.337 | 27.461 → 25.121 | 1.087× | 1.008× |
| RTX 4070 Ti SUPER | 5.924 → 5.419 | 26.227 → 23.635 | 1.092× | 0.996× |
| RTX 4090 | 5.797 → 5.291 | 16.880 → 15.511 | 1.086× | 0.983× |
| RTX 5070 Ti | 5.641 → 5.429 | 22.127 → 20.755 | 1.032× | 0.978× |
| RTX 5090 | 5.808 → 5.489 | 12.607 → 12.144 | 1.031× | 0.984× |

- **Decision.** For T>32 select a 32-row or 64-row capacity when it covers 2H. Keep the 96-row implementation for larger projections. Widths up to 32 continue to use their existing unchained path.

### W3F33. Complete a depth mix within one token block
- **Regime and cost law.** For wide single-query mixes, a token block can reduce the 256-channel warp chunks in the same order, sharing all partial scores on chip and reusing states after softmax. This avoids global partials and repeated softmax evaluations per chunk.
- **Frozen prediction.** 1.3× on prefill with at least two token blocks per SM, H1024–3072 and up to six states. Compare to WFI04 plus WFI05. Test larger banks as controls.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 1.892× geometric mean over 896 GPU and shape pairs. Minimum 1.022×. Before includes both WFI04's smaller partial reductions (505de6869) and WFI05's warp softmax (c15ce5032). H2304 cases average 1.943×. The seven and eight-state extension averages 1.633×.
- **Method.** CUDA Graph replays with 12 calls per sample at T64 and T128, four at T256 and higher. One operation includes scoring, normalization, mixing and writing the complete output. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | H2304 T512 S3 in μs | H2304 T1024 S7 in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 64.128 → 30.592 | 225.920 → 121.088 | 1.921× | 1.145× |
| RTX 2080 Ti | 88.020 → 37.332 | 290.208 → 147.448 | 2.091× | 1.333× |
| RTX 3090 | 63.228 → 28.844 | 211.186 → 111.408 | 1.896× | 1.113× |
| RTX 4060 Ti | 95.744 → 43.838 | 402.578 → 182.780 | 1.949× | 1.262× |
| RTX 4070 Ti | 55.594 → 25.678 | 180.478 → 106.984 | 1.748× | 1.022× |
| RTX 4070 Ti SUPER | 51.388 → 23.296 | 165.690 → 96.254 | 1.931× | 1.286× |
| RTX 4090 | 29.164 → 13.278 | 90.576 → 51.804 | 1.905× | 1.344× |
| RTX 5070 Ti | 48.682 → 22.496 | 155.102 → 86.332 | 1.888× | 1.256× |
| RTX 5090 | 22.082 → 12.308 | 66.720 → 41.018 | 1.683× | 1.104× |

- **Decision.** Apply for one query, one to eight states, whole 256-channel chunks at H1024–3072 and at least two rows per SM. Earlier grids and larger banks remain on two kernels. These controls averaged 1.441× with a 0.579× minimum.
### W3F35. Process an in-place temporal strip of paired Inkling 2 key and value filters
- **Regime and cost law.** K and V update their input planes in place. The existing per-channel recurrence serializes a long sequence. Give a warp a token strip slice and share FP32 taps' input history across warps while one block retains exclusive ownership of all tokens for its channel range. Compare against paired WFI07, including the static eight-step path.
- **Frozen prediction.** 1.5× for T≥32, channels 512–2304 and dynamic taps in full layers. Check static layers and batches with permuted slots.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 3.009× geometric mean over 3049 GPU and shape pairs. Minimum 1.056×. Before is WFI07, the paired production launch with the dynamic recurrence or eight-step static read-ahead. Dynamic cases average 3.220× and static cases 2.553×. Additional edge widths and tails average 2.765×.
- **Method.** CUDA Graph replays use 32 calls below T64, 12 through T128 and four at wider T. The initial weights and taps are scaled to avoid overflow in repeated in-place filtering. Inputs and slot history are restored before each graph. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | C1024 T64 static in μs | C1024 T256 dynamic in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 14.485 → 3.584 | 68.288 → 11.520 | 3.514× | 1.277× |
| RTX 2080 Ti | 6.695 → 2.731 | 50.616 → 8.620 | 2.731× | 1.056× |
| RTX 3090 | 6.571 → 2.667 | 44.608 → 7.536 | 2.913× | 1.203× |
| RTX 4060 Ti | 4.864 → 2.299 | 32.768 → 7.424 | 2.725× | 1.221× |
| RTX 4070 Ti | 4.970 → 2.219 | 34.048 → 7.424 | 2.879× | 1.217× |
| RTX 4070 Ti SUPER | 5.205 → 2.133 | 36.092 → 6.136 | 2.896× | 1.232× |
| RTX 4090 | 5.202 → 2.133 | 35.318 → 6.054 | 2.992× | 1.138× |
| RTX 5070 Ti | 4.608 → 2.219 | 41.472 → 6.144 | 3.009× | 1.120× |
| RTX 5090 | 4.779 → 2.219 | 43.992 → 6.064 | 3.310× | 1.109× |

- **Decision.** Apply for channels divisible by 32, at most four strip blocks per SM, and T≥16 with dynamic taps or T≥64 with static taps. The short static tail at T33 and large batches motivated those bounds. Other cases averaged 1.353× with a 0.404× minimum and retain WFI07.

### WFN11. Record GDP replay logits while expanding the final step
- **Regime.** NemoChonk speculative verification, 1–8 tokens, 24 heads,
  3 steps per token and 64 active value channels per head.
- **Law.** Only the last step reads q. Each lane can save the replay logit
  at its own q address immediately after consuming the original value.
  Recording 96 BF16 values otherwise costs an additional 128-thread CTA
  per token and a separate launch. No cross-block communication is needed.
- **Frozen prediction.** A 1.18–1.6× gain over WFN04 plus a standalone
  record launch for short grids. Larger grids may already hide that cost.
- **Acceptance.** Keep faster regions ≥1.05× on multiple GPU generations
  with no repeatable losses over 3%. Require exact expanded steps and replay
  records, including q above the overwritten prefix and all k/v values.
- **Follow-up after initial SM89 timing.** The first SM89 run lost 10–17% at 128 verification tokens and improved short grids by 20–40%. Fuse recording only when the expansion already splits individual steps (less than 256 token-heads). Keep the original standalone record otherwise. Predict 1.15–1.4× in split grids.
- **Observed.** H=24, nh=3, dv=64. Each short-grid comparison includes the WFN04 expansion and logit record launches in A. The larger unsplit grids retain the original two launches.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is WFN04 (a5133c1e9). Last column
  is the minimum ratio across all 24 timed cells for that GPU.

### WFN07. NemoChonk MTP input normalization and packing
- **Regime.** The Nemotron-H MTP head packs the normalized embedding and hidden vectors at each token. Main width 3072, decode through prefill.
- **Law.** Two plain RMS norms and two strided D2D copies consume 20 bytes per hidden feature and token. Write both normalized inputs directly to the interleaved destination in a single grid. Keep both weight vectors and both reductions independent. Twelve bytes per feature remain.
- **Frozen prediction.** 1.8–3.0× short inputs, 1.25–1.65× at prefill size.
- **Acceptance.** Compare against `be4cf0f8b` in identical CUDA Graphs, ABBA medians.
  Require byte-identical outputs, ≥1.05× on multiple GPU generations for MTP input packing, and no
  repeatable loss over 3% elsewhere. Report misses and any fallback cases.
- **Observed.** D=3072, one or eight tokens.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is be4cf0f8b. Last column
  is the minimum ratio across all 30 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | T=1 (μs) | A/B | T=8 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.256 → 2.256 | 1.443× | 4.180 → 3.160 | 1.323× | 0.998× |
| RTX 2080 Ti | 3.422 → 2.279 | 1.501× | 4.442 → 3.492 | 1.272× | 0.995× |
| RTX 3090 | 2.552 → 1.824 | 1.399× | 3.095 → 2.432 | 1.273× | 0.998× |
| RTX 4060 Ti | 2.024 → 1.443 | 1.403× | 3.076 → 2.643 | 1.164× | 0.998× |
| RTX 4070 Ti | 2.000 → 1.424 | 1.405× | 2.495 → 2.004 | 1.245× | 0.995× |
| RTX 4070 Ti SUPER | 1.988 → 1.448 | 1.373× | 2.411 → 1.956 | 1.233× | 1.000× |
| RTX 4090 | 2.272 → 1.584 | 1.434× | 2.608 → 1.935 | 1.347× | 0.999× |
| RTX 5070 Ti | 1.920 → 1.472 | 1.304× | 2.208 → 1.824 | 1.211× | 1.000× |
| RTX 5090 | 1.952 → 1.472 | 1.326× | 2.112 → 1.600 | 1.320× | 0.997× |

- **Decision.** Only the last step reads q. Once a lane has consumed its value it owns the corresponding replay row, so it can copy the beta or decay logit to the record independently. This is restricted to split verification grids with a prefix fitting in the q region. Ordinary expansion and later replay folding are separate operations. This change builds on WFN04. Checked exact expanded q, k, v, beta, decay, record prefix and untouched suffix, with CPU layout and FP64 gate oracles.

### WFM05. Eliminate readout work in accepted Mamba2 state replay
- **Regime.** Verify fold on Nemotron. The recurrent state is written
  once. No consumer requests an output vector or another dt record.
- **Law.** Specialize the recurrence-only scan. Skip C loads and
  shared storage, dot products, tree reductions and residual updates
  while retaining the exact per-entry recurrence.
- **Frozen prediction.** 1.15–1.6× versus the generic folded scan
  at N=128, accepted lengths 1 through 32 and B=1–4.
- **Acceptance.** Byte-exact state replay for FP32, BF16 and FP16
  storage. Require ≥1.05× on multiple generations without reliable
  losses above 3%.
- **Observed.** Nemotron accepted-state replay, excluding the independent convolution window.
  All active cells across both sweeps have a geometric mean of 1.402×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the be4cf0f8b generic fold scan with the WFM03 code present (WFM03 itself applies only to ordinary single-token decode). Last column
  is the minimum ratio across all 48 timed cells including controls for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H64 B1 W8 FP32 (μs) | A/B | H64 B4 W16 BF16 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 10.624 → 6.912 | 1.537× | 29.380 → 21.568 | 1.362× | 1.014× |
| RTX 2080 Ti | 11.898 → 7.740 | 1.537× | 38.274 → 27.136 | 1.410× | 1.011× |
| RTX 3090 | 9.696 → 6.272 | 1.546× | 25.088 → 16.384 | 1.531× | 1.012× |
| RTX 4060 Ti | 11.830 → 7.476 | 1.582× | 36.608 → 23.936 | 1.529× | 1.041× |
| RTX 4070 Ti | 9.182 → 5.950 | 1.543× | 22.400 → 15.104 | 1.483× | 1.044× |
| RTX 4070 Ti SUPER | 7.232 → 5.016 | 1.442× | 22.272 → 14.848 | 1.500× | 1.019× |
| RTX 4090 | 5.376 → 4.096 | 1.312× | 18.176 → 12.608 | 1.442× | 1.000× |
| RTX 5070 Ti | 8.693 → 4.842 | 1.795× | 27.582 → 12.628 | 2.184× | 1.255× |
| RTX 5090 | 4.854 → 3.564 | 1.362× | 13.824 → 7.148 | 1.934× | 1.091× |

- **Decision.** For N=128, replay only needs the B tile and the ordered FP32 recurrence. Omitting C avoids both the readout and its butterfly reductions. Keep a single writer per recorded dt on ordinary scans. A naive unroll used 255 registers on SM89 and fell to 0.686×. A register cap spilled to local memory and fell to 0.356×. Keeping the replay time loop rolled and fixing N at compile time retained independent state updates without those spills. An intermediate local harness used the wrong shared offset after code generation and failed synchronization. The final variant starts x where the omitted C tile would have started and passed the full sweep. Checked the recurrent state byte for byte including FP16, BF16 and FP32 storage, in-place and distinct destinations, clamped and unclamped dt and mixed accepted lengths.

### WFM06. Commit convolution windows in the Mamba2 state scan
- **Regime.** Speculative commit advances the convolution window
  and recurrence from two independent read-only records.
- **Law.** Assign the convolution work to separate CTAs in the
  recurrence grid. Preserve the existing state offsets for every
  head, row and token. Remove the second launch.
- **Frozen prediction.** 1.06–1.2× versus the combined WFM04
  convolution and WFM05 folded scan for short accepted paths.
- **Acceptance.** Both output states byte-identical, across mixed
  duplicate-source commits and in-place rows. Require ≥1.05× on
  multiple generations with no reliable losses above 3%.
- **Observed.** Nemotron commit, both the convolution window and the recurrence.
  All active cells across both sweeps have a geometric mean of 1.279×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the already optimized WFM04 and WFM05 sequence. Last column
  is the minimum ratio across all 48 timed cells including controls for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H64 B1 W8 FP32 (μs) | A/B | H64 B4 W16 BF16 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 9.417 → 7.159 | 1.315× | 32.776 → 21.400 | 1.532× | 1.100× |
| RTX 2080 Ti | 11.355 → 8.714 | 1.303× | 33.208 → 21.945 | 1.513× | 1.112× |
| RTX 3090 | 7.864 → 6.000 | 1.311× | 22.696 → 15.800 | 1.436× | 1.105× |
| RTX 4060 Ti | 8.876 → 7.783 | 1.140× | 26.608 → 23.261 | 1.144× | 1.054× |
| RTX 4070 Ti | 6.832 → 5.648 | 1.210× | 16.895 → 14.552 | 1.161× | 1.084× |
| RTX 4070 Ti SUPER | 6.238 → 4.671 | 1.335× | 16.607 → 13.493 | 1.231× | 1.126× |
| RTX 4090 | 4.928 → 3.632 | 1.357× | 13.376 → 9.936 | 1.346× | 1.152× |
| RTX 5070 Ti | 5.760 → 4.608 | 1.250× | 14.336 → 12.352 | 1.161× | 1.096× |
| RTX 5090 | 4.416 → 3.392 | 1.302× | 8.192 → 6.523 | 1.256× | 1.135× |

- **Decision.** The convolution and selective scan consume separate immutable records and update separate pools. Commit the three retained taps in existing scan CTAs after issuing the state loads. Separate history CTAs interfered with the schedule. Interleaving along x fell to 0.827× at H64 W32 on RTX 4090, y stripes reached 0.961× in another cell, and a separate z stripe fell to 0.904× at H32 W16 on RTX 4060 Ti. A local trial mismatched its grid and branch axis and the oracle rejected it. The final implementation leaves the recurrence grid unchanged, retaining the original separate launch for N other than 128. Checked both state buffers byte for byte and the convolution history against an independent CPU oracle with mixed prefix lengths, spare and in-place destinations.

### WFM07. Fix full-width Mamba2 temporal tiles at compile time
- **Regime.** Multi-token scans at N=128 with 32 head coordinates
  per CTA. Long prompts consume full tiles of eight positions.
- **Law.** Resolve memory geometry, per-lane position and eight-lane
  butterfly bounds at compile time. Leave incomplete work on the
  original schedule if specialization introduces a crossover.
- **Frozen prediction.** 1.08–1.3× over scan_kernel<16> for 8–512
  columns per sequence. Include verify output and packed states.
- **Acceptance.** Exact outputs, state and dt records, including
  strided inputs. Require ≥1.05× on multiple generations with no
  reliable losses above 3%.
- **Observed.** Nemotron multi-column scan including output and state or verification recording.
  All active cells across both sweeps have a geometric mean of 1.255×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the WFM06 general scan with the WFM05 dt writer fix. Last column
  is the minimum ratio across all 33 timed cells including controls for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H64 B1 T256 FP32 (μs) | A/B | H64 B4 T8 BF16 verify (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 252.548 → 172.288 | 1.466× | 29.072 → 20.001 | 1.454× | 1.178× |
| RTX 2080 Ti | 222.236 → 193.216 | 1.150× | 31.514 → 29.070 | 1.084× | 1.056× |
| RTX 3090 | 205.056 → 178.432 | 1.149× | 24.000 → 21.632 | 1.109× | 1.086× |
| RTX 4060 Ti | 284.248 → 247.296 | 1.149× | 36.260 → 33.984 | 1.067× | 1.065× |
| RTX 4070 Ti | 214.400 → 188.160 | 1.139× | 21.680 → 19.950 | 1.087× | 1.061× |
| RTX 4070 Ti SUPER | 147.968 → 128.752 | 1.149× | 19.771 → 18.285 | 1.081× | 1.079× |
| RTX 4090 | 103.040 → 72.960 | 1.412× | 11.936 → 10.784 | 1.107× | 1.107× |
| RTX 5070 Ti | 188.884 → 123.348 | 1.531× | 30.581 → 17.407 | 1.757× | 1.184× |
| RTX 5090 | 95.192 → 66.616 | 1.429× | 15.604 → 9.979 | 1.564× | 1.177× |

- **Decision.** Compile full eight-position tiles with fixed N=128 and 256 threads. An explicit single-tile specialization removes prefetch work where no next tile exists. The first dynamic-trip version measured 0.889× on RTX 2080 Ti at T8, and a later multi-tile version slipped to 0.907× on RTX 5070 Ti at H32 T16. The final version preserves the dynamic row source on the multi-tile schedule. Partial tiles retain the general scan. On Blackwell the first full-tile consumer could interfere with a concurrently running convolution. A producer/consumer benchmark at H64 T512 reached only 0.404× with the dependent launch enabled. The final implementation stream-orders the complete-tile scan after its producer, while keeping the early release to the downstream norm. Checked outputs, states and dt records byte for byte, strided xbc and dt, FP16, BF16 and FP32 state storage, ordinary and verification calls.

- **Producer and consumer controls.** The isolated scan uses ordinary stream order on both sides.
  Both additional controls use the production launch attributes and the same inputs on both sides.
  These controls measure the same change and are not separate improvements.
  - Convolution + scan had a geometric mean of 1.208× and a minimum aggregate of 1.038×.
  - Convolution + scan + gated group RMSNorm had a geometric mean of 1.194× and a minimum aggregate of 1.031×.

### WS63. Publish the HC stream mean directly into a DFlash feature plane

- **Regime and law.** Qwen4 and Flash-Next already fuse the four-way
  combine and mean in 3caf1e03f. The only reader then copies that BF16
  plane into one layer's feature slice. Give each CTA the output pitch
  and, in verification, the row's lane and valid extent. Eliminate a
  launch, 4 * hidden * tokens bytes and all work on padded columns.
  Preserve the ordered FP32 sum and FMA for every written element.
- **Prediction (frozen 2026-12-28).** Against 3caf1e03f plus scatter
  for verification, 0.43–0.78 with full rows and 0.18–0.67 with padding.
  Against both 2D copy and vector rows after 3caf1e03f on prefill,
  0.55–0.95. Require exact active and untouched bytes, FP64 mean oracle,
  >=1.05x per target. Include H=2048,2560, B=1..8, widths 2..16,
  empty and partial extents, prefill 1..1024 and multiple layer pitches.

- **GPU A/B.** Compare against 3caf1e03f with the tiled scatter
  for verification, 2D and vector copies for prefill. Two CUDA
  graph ABBA passes per board (four on 4060 Ti for reused data).
  Median of nine event samples after warm-up, 24 calls per graph
  through 128 columns, four above. Divide mean A by mean B per cell.
  Min, median, max speedups and median times in us. Seeded synthetic
  data at the two live geometries. Checked against the FP64 oracle
  and exact GPU bytes, including guards, inactive lanes and layers.
- **Observed.** 7452/7452 target cells reached 1.05x.
  Full verification 1.161–2.090x, mixed extents 1.372–3.584x and
  empty rows 1.853–6.205x. Prefill against the original 2D copy
  reached 1.064–2.216x and against the vector copy 1.05065–2.394x.
  Full, partial and empty rows each contribute 2160 cases, each
  prefill comparison 486. Large grids sometimes save less than the
  forecast and single-column prefill saves more. The borderline 4060
  Ti prefill cell measured 1.05039–1.05095x in four trials.
- **Rotating inputs.** Displace 128 MiB before each graph, with 4–24
  distinct input and output sets. Give each lane three extra columns
  of untouched workspace at its end, as with a sliced verification
  window. Check every rotated buffer. All 486 verification comparisons
  passed (1.083–13.289x). Prefill passed 351/360 (1.041–2.267x).
  The nine misses all had 1024 columns, seven on 4070 Ti and one
  each on 4070 Ti Super and 4090. Keep the same direct write there
  since it saves memory and is still faster. The table covers reused
  inputs only.

| GPU | Cells | A us | B us | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| GV100 | 828 | 4.14 | 2.30 | 1.155 | 1.725 | 2.767 |
| 2080 Ti | 828 | 3.40 | 1.87 | 1.138 | 1.751 | 6.205 |
| 3090 | 828 | 3.11 | 1.71 | 1.176 | 1.764 | 3.937 |
| 4060 Ti | 828 | 2.93 | 1.58 | 1.051 | 1.718 | 2.834 |
| 4070 Ti | 828 | 2.47 | 1.34 | 1.201 | 1.754 | 2.552 |
| 4070 Ti Super | 828 | 2.52 | 1.37 | 1.248 | 1.755 | 2.464 |
| 4090 | 828 | 2.43 | 1.32 | 1.283 | 1.807 | 2.161 |
| 5070 Ti | 828 | 2.46 | 1.27 | 1.211 | 1.943 | 2.648 |
| 5090 | 828 | 2.39 | 1.20 | 1.259 | 1.970 | 2.519 |

### WS64. Reuse HC injection gates across adjacent channels

- **Regime and law.** Once WS63 removed the second pass, a warp
  still computes the same four sigmoids 32 times. Process 2 or 4
  adjacent channels per thread, read float2 or float4 residuals
  and share the four gates within that group. Test 64, 128 and 256
  threads per block. Preserve the FP32 stream order and BF16 boundary.
- **Prediction (frozen 2026-12-28).** Against WS63, 0.65–0.91x elapsed
  for verification at width >=8, full and partial rows. Expect short
  rows to be launch bound and very long prefill to be bandwidth bound.
  Keep only if integral speedup >=1.05x across the changed regime on
  shared and displaced inputs. No untouched or active word may differ.
- **Result.** Rejected on the local 4070 Ti. The six variants had
  median verification speedups between 0.996 and 1.035x. With rotation
  they reached 1.005–1.013x, with individual cases down to 0.808x.
  For prefill the best median with rotation was 1.009x. Fewer gate
  evaluations do not compensate for less parallelism. Keep WS63.

### W3F16. Advance committed GDP state without materializing query products
- **Regime and cost law.** The recurrent-route GDP commit expands Q/K/V and recomputes all query readouts even though only committed state survives. Use a transition-only state kernel that consumes just K,V and the two gate planes and can read a distinct source slot. Keep state precision, padded value rows and the chunked route unchanged.
- **Frozen prediction.** 1.1–2.5× for short commit spans, even in-place. Compare against strongest direct GDN and the distinct-state API, independent of any avoided copy. Require exact full-state agreement across all retained rows.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Follow-up prediction.** Single-row verification and longer commits exposed the cost of the dynamic recurrence loop on a few newer GPUs. Issue the next key, value and gates before the current transition. Also try a statically bounded transition-only window for 2–6 steps, where the direct control uses register staging. Expect another 1.05× on latency-limited rows. Exclude any persistently slower group.
- **Observed.** 1.276× geometric mean over 540 GPU and shape pairs. Minimum 1.062×. Before uses the strongest distinct- or same-state GDN call with a register-resident 2–6 token window (320b16acf). After is the transition-only call. Expansion and any preliminary device copy are excluded from both sides. The reported gain assumes that the old call also reads the source directly.
- **Method.** CUDA Graph replays of 12 calls per sample when B<4 and four otherwise. State reset outside the timed interval. Test fresh state before timing, including all untouched slots and any output padding. The sweeps use normal stream ordering. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | H16 S2 in-place in μs | H32 S4 distinct in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.755 → 3.157 | 7.765 → 5.803 | 1.332× | 1.062× |
| RTX 2080 Ti | 3.255 → 2.693 | 7.253 → 5.272 | 1.307× | 1.081× |
| RTX 3090 | 3.072 → 2.731 | 6.272 → 4.459 | 1.299× | 1.076× |
| RTX 4060 Ti | 2.987 → 2.560 | 7.168 → 4.992 | 1.342× | 1.082× |
| RTX 4070 Ti | 2.470 → 2.063 | 5.090 → 3.665 | 1.327× | 1.130× |
| RTX 4070 Ti SUPER | 2.407 → 2.133 | 4.864 → 3.755 | 1.262× | 1.111× |
| RTX 4090 | 1.899 → 1.707 | 3.450 → 2.709 | 1.215× | 1.070× |
| RTX 5070 Ti | 2.219 → 2.048 | 4.267 → 3.413 | 1.228× | 1.076× |
| RTX 5090 | 1.871 → 1.651 | 2.886 → 2.375 | 1.183× | 1.087× |

- **Decision.** Use the specialized state advance for the 2–6 step register window. The simple runtime-length candidate reached 0.865× and an extra prefetch stage reached 0.824× on longer sequences. Keep the general recurrence for those cases. A separate sweep on 8–64 heads confirms the final register window for both source arrangements.

### WFG01. Keep scaled Gemma 4 PLE rows live through the reduction
- **Regime.** Gemma 4 per-layer inputs over 256-wide slices of a token.
- **Law.** A warp revisits every projection pair twice, scales and rounds it
  twice and computes a dynamic slice quotient. Four resident BF16 pairs per
  lane avoid those repeats. The input plane may alias the output.
- **Frozen prediction.** 1.15–1.55× versus be4cf0f8b at T=1–128. Keep
  pair order, scales and every intermediate BF16 rounding unchanged.
- **Acceptance.** Compare bitwise across alias modes, tail slices and token
  counts. Require ≥1.05× on multiple GPU generations with no repeatable
  loss over 3% in active use.
- **Observed.** Width 256 with in-place normalization, T=1.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the projection-scaling PLE kernel from be4cf0f8b. Last column
  is the minimum ratio across all 48 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | 35 slices (μs) | A/B | 42 slices (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.856 → 2.800 | 1.377× | 3.872 → 2.800 | 1.383× | 1.075× |
| RTX 2080 Ti | 2.920 → 2.158 | 1.353× | 2.928 → 2.158 | 1.357× | 1.105× |
| RTX 3090 | 2.048 → 1.368 | 1.497× | 2.095 → 1.380 | 1.518× | 1.069× |
| RTX 4060 Ti | 1.552 → 1.040 | 1.492× | 1.552 → 1.040 | 1.492× | 1.076× |
| RTX 4070 Ti | 1.648 → 1.115 | 1.478× | 1.624 → 1.112 | 1.460× | 1.104× |
| RTX 4070 Ti SUPER | 1.656 → 1.096 | 1.511× | 1.688 → 1.088 | 1.551× | 1.074× |
| RTX 4090 | 1.661 → 1.112 | 1.494× | 1.656 → 1.112 | 1.489× | 1.008× |
| RTX 5070 Ti | 1.824 → 1.120 | 1.629× | 1.792 → 1.120 | 1.600× | 1.220× |
| RTX 5090 | 1.824 → 1.118 | 1.632× | 1.853 → 1.120 | 1.655× | 1.051× |

- **Decision.** Each lane keeps the scaled BF16 pairs in registers across the warp reduction. At widths 64, 128, 256 and 512 this eliminates a reread, rescale and duplicate rounding. Other widths keep the variable-width path. Computing the slice offset from the flattened warp index also removes a runtime division. The in-place and distinct-output cases use identical arithmetic. Checked every BF16 output, including projection aliases, both slice counts and the untimed variable-width controls 18, 66, 192, 320 and 768.

### WFG02. Reduce the Gemma 4 residual vector footprint
- **Regime.** Gemma 4 residual updates, one or two active branches and
  zero to three requested normalized outputs. Widths 1536–4096 need only
  a single 8-value vector per lane on a 512-thread block.
- **Law.** The current maximum-size vector kernel reserves a second set
  of branch and gain vectors up to width 8192. Specialize the vector count
  and number of live gains. Preserve block size, reductions and PDL waits.
- **Frozen prediction.** 1.10–1.5× at widths up to 4096 over be4cf0f8b.
  The wide fallback should retain its old instruction path.
- **Acceptance.** Require byte-identical residuals and all active normalized
  outputs including mixed-branch gains, ≥1.05× on multiple generations,
  and no repeatable losses over 3% in active use.
- **After the first sweep.** The 2816-wide two-branch update consistently
  measured 0.835× at 128 rows on RTX 5090. A PDL on/off sweep of 1–512
  rows on both Blackwell GPUs reproduced losses only with dependent grids
  in one wave, beyond the shortest decode batches. Keep those dependent
  grids on the old kernel past eight rows through one block per SM.
  Expect parity there. Independent or longer grids retain the new route.
- **Expanded sweep.** The full 4096-wide 3-output join at T=256 reached
  0.967× on RTX 2080 Ti and 0.968× on RTX 4090, while 2816-wide joins
  gained on both. Retain the old kernel for three gains past three quarters
  of active lanes. Expect parity on those controls and a gain at 2816.
- **Observed.** Width 2816, T=1. Single-branch attention requests three outputs. A two-branch MoE join requests one.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the two-vector residual kernel from be4cf0f8b. Last column
  is the minimum ratio across all 168 timed cells for that GPU, or 208 on the two devices with PDL.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | Single branch (μs) | A/B | Two branches (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 4.372 → 4.160 | 1.051× | 4.608 → 4.144 | 1.112× | 0.998× |
| RTX 2080 Ti | 3.543 → 3.232 | 1.096× | 3.663 → 3.348 | 1.094× | 0.982× |
| RTX 3090 | 2.400 → 2.095 | 1.146× | 2.800 → 2.460 | 1.138× | 0.998× |
| RTX 4060 Ti | 1.768 → 1.552 | 1.139× | 2.055 → 1.854 | 1.108× | 0.999× |
| RTX 4070 Ti | 1.880 → 1.655 | 1.136× | 2.220 → 2.012 | 1.103× | 0.996× |
| RTX 4070 Ti SUPER | 1.856 → 1.648 | 1.126× | 2.167 → 1.936 | 1.119× | 1.000× |
| RTX 4090 | 2.016 → 1.824 | 1.105× | 2.336 → 2.096 | 1.115× | 0.998× |
| RTX 5070 Ti | 1.408 → 1.312 | 1.073× | 1.728 → 1.600 | 1.080× | 0.990× |
| RTX 5090 | 1.440 → 1.344 | 1.071× | 1.760 → 1.632 | 1.078× | 0.982× |

- **Decision.** The vector path uses one set of eight values per lane up to width 4096, with the live gain count specialized for zero to three outputs. The two-vector kernel remains in use for dependent grids of 9 rows through one row per SM and for three outputs above width 3072. PDL trigger, weight preloads, dependency wait and FP32 reduction order are preserved. Checked the residual, all BF16 outputs and unrequested sentinels, plus untimed controls at 1540, 2808, 2816, 5376 and 8192.
| Quadro GV100 | 3.704 → 3.656 | 1.013× | 6.630 → 5.632 | 1.177× | 0.984× |
| RTX 2080 Ti | 3.905 → 3.813 | 1.024× | 6.491 → 5.221 | 1.243× | 0.991× |
| RTX 3090 | 2.592 → 2.302 | 1.126× | 4.352 → 3.226 | 1.349× | 0.996× |
| RTX 4060 Ti | 1.936 → 1.716 | 1.128× | 3.848 → 2.560 | 1.503× | 1.001× |
| RTX 4070 Ti | 1.984 → 1.787 | 1.110× | 3.213 → 2.276 | 1.412× | 1.110× |
| RTX 4070 Ti SUPER | 1.951 → 1.696 | 1.150× | 3.174 → 2.202 | 1.442× | 1.127× |
| RTX 4090 | 2.144 → 1.888 | 1.136× | 3.350 → 2.458 | 1.363× | 1.136× |
| RTX 5070 Ti | 1.887 → 1.660 | 1.136× | 3.166 → 2.138 | 1.481× | 1.132× |
| RTX 5090 | 1.936 → 1.663 | 1.164× | 2.765 → 2.249 | 1.229× | 1.106× |

- **Decision.** Fuse the scaling pass needed for a preserved, unscaled token table with the first norm. The scaled BF16 residual is still available for the per-layer embedding path. Input embeddings and models with folded scales keep their original path. The scaled BF16 values are the input to the reduction. Retain the original kernels where L2 cannot fit both written planes and a third plane of intervening traffic. The initial 1.3–1.8× short-grid estimate was optimistic for the 2816-wide case. At T=1 the gain was only 1.3% on GV100, 2.4% on RTX 2080 Ti and 11–16% on newer devices. At T=128 every measured GPU gained at least 17%. Checked byte equality of both the scaled residual and normalized output, plus untimed width controls including 514, 3074, 5120 and 8192.

### WFG04. Consume rounded Gemma 4 vision branches in RMSNorm
- **Regime.** Gemma 4 vision after attention and after the feed-forward
  projection. Common image lengths span hundreds or thousands of patches.
- **Law.** The branch is normalized and rounded, then added into the BF16
  residual and rounded again. The updated row is normalized for the next
  reader except on the final layer. A single block can own all those steps
  and preserve both BF16 boundaries. This saves two launches, two BF16
  reads and a temporary BF16 write for each feature.
- **Frozen prediction.** 1.25–1.8× over two plain RMSNorms and the optimized
  packed residual in 37ef88e3e at widths 768–1536. The final update alone
  should gain 1.1–1.4×.
- **Acceptance.** Both output planes must agree bytewise with the actual
  unfused composition. Target ≥1.05× on multiple GPU generations with no
  repeated losses beyond 3% in active use.
- **Observed.** Width 1152, 2304 patches. The last update only writes the rounded residual.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is plain RMSNorm, the packed residual from 37ef88e3e and optionally the next plain RMSNorm. Last column
  is the minimum ratio across all 48 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | With next norm (μs) | A/B | Last update (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 69.344 → 38.816 | 1.786× | 50.496 → 29.248 | 1.726× | 1.440× |
| RTX 2080 Ti | 72.460 → 40.962 | 1.769× | 51.449 → 30.624 | 1.680× | 1.287× |
| RTX 3090 | 45.728 → 26.880 | 1.701× | 33.312 → 19.488 | 1.709× | 1.309× |
| RTX 4060 Ti | 34.589 → 17.302 | 1.999× | 23.021 → 11.088 | 2.076× | 1.685× |
| RTX 4070 Ti | 22.400 → 10.784 | 2.077× | 15.360 → 7.168 | 2.143× | 1.342× |
| RTX 4070 Ti SUPER | 21.664 → 9.983 | 2.170× | 15.104 → 6.528 | 2.314× | 1.567× |
| RTX 4090 | 15.132 → 7.156 | 2.115× | 10.624 → 4.992 | 2.128× | 1.544× |
| RTX 5070 Ti | 17.152 → 9.728 | 1.763× | 11.008 → 6.144 | 1.792× | 1.607× |
| RTX 5090 | 9.966 → 5.623 | 1.772× | 6.646 → 3.822 | 1.739× | 1.492× |

- **Decision.** The vision tower normalizes each projected branch before the residual add. Preserve that BF16 rounding and the BF16 addition result before the next norm. The final layer skips the next norm and leaves the scratch output untouched. Unlike the text residual kernel, this operation rounds the normalized branch before addition and follows plain RMSNorm’s pair reduction tree. Builds on WFG03 for the shared row helpers. Checked byte equality of the updated residual and normalized output, plus unchanged output sentinels for the last update, and untimed widths from 512 to 8192.

### WS49. Compact ragged prefix features in contiguous grid order

- **Regime and law.** Every Qwen and Dense DFlash batch gathers pending feature
  columns. The existing grid schedules full columns before neighboring tiles,
  and computes a feature grid-stride loop even for one vector per thread. Put
  feature tiles on x, batch on y and width on z. Emit directly, retaining the
  original grid-stride layout for widths above the grid-z limit.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.78–0.93 on D=8192–49152,
  W=4–16, B=1–8. Require >=1.05x per target. Include active, mixed and empty
  rows, identical lanes, explicit column and lane strides and width boundaries.
  Exact BF16 copies, zero tail, position and count guards. No consistent >2% loss
  on other geometries.

### WS49a. Pair source stripes on high-volume prefix copies

- **Regime and law.** Changing grid order missed 174 of 191 4070 Ti cells and lost
  5.6% on some empty rows. Keep original grid order, combine two feature stripes
  per CTA and expose both loads before stores. Reuse metadata and 64-bit address
  calculations. Require enough independent tiles to fill a large grid.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.65–0.91 on D divisible
  by 2048 features with at least 256 two-stripe blocks. Same WS49 gates and
  control cases, including empty and repeated rows.

- **Rejected.** On the 4070 Ti, WS49a reached the gate on only two of 69 large
  cells and the slowest full cell ran at 0.899x. No production launch change.

### WS50. Transform four independent pairs of BF16 logits per lane

- **Regime and law.** Dense, Gemma 4 and Inkling2 apply a softcap to vocabulary
  logits. A thread currently loads one BF16 pair, applies two tanhf transforms
  and updates the same pair. Use one aligned vector of four independent pairs
  per lane at 128 threads per block. Keep the same host reciprocal, tanhf and
  output rounding, reducing memory instructions and address arithmetic.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.75–0.91 on aligned
  N=131072 through eight 262144-token columns. Exact GPU baseline including
  special values and CPU FP64 criterion on finite inputs. Require >=1.05x per
  target and no consistent >2% outside loss. Restore the entire input outside
  each timed interval and keep nonoverlapping buffers for consecutive launches.

### WS50a. Two-pair or narrow block alternative for short vocabulary passes

- **Regime and law.** WS50 screening on 4070 Ti missed at 131072 and 151936
  with 1.00–1.02x, i.e. about 1.15 us per launch for both. Doubling the CTA
  count at the same extent can increase scheduler coverage. Try two pairs per
  thread at 128 threads, then keep four pairs with 64-thread CTAs.
- **Prediction (frozen 2026-12-28).** For both, 0.81–0.95 of the current
  two-value path at >=131072 elements. Same exact-byte and FP64 gates. Drop
  duplicate sizes that arose by multiplying vocabulary by number of columns.

### WS50b. Distinguish streaming and reused softcap inputs

- **Regime and law.** WS50a improved every >=1 MiB aligned Ada or newer pass
  with a 16 MiB working set. That fits in the larger caches but can stream
  from DRAM on earlier parts. Test a two-input working set and a rotating
  128 MiB set as independent controls. Preserve identical in-place transforms
  by restoring every input before timing.
- **Prediction (frozen 2026-12-28).** At >=1 MiB, two pairs per lane and
  128-thread blocks should cost 0.65–0.93 on hot inputs and 0.91–1.02 when
  streaming. Reject if a clear rotating regression appears. Report all cases
  even if the improvement is restricted to cache-resident data.

- **Result, rejected.** Four-pair tiles fell to 0.844x on GV100 and
  0.943x on Ampere. Narrow CTAs fell to 0.950x on the local 4070 Ti.
  Two-pair tiles helped all tested >=1 MiB Ada and Blackwell passes with
  a 16 MiB working set. But on the local 4070 Ti, restoring just two
  inputs produced 1.000–1.500x (median 1.214x), while the same launches
  over 128 MiB produced 0.977–1.055x (median 1.008x). The gain depends
  on cache residency, which this standalone launcher cannot establish.
  Do not dispatch on architecture labels as a proxy for residency.

### WS52. Share rotary phases across eight DFlash key heads

- **Regime and law.** Context KV append, D128/H8. The separate key writer
  assigns all eight warps the same position in one layer, but each warp
  evaluates 64 double-precision phase reductions and sincosf. Let two warps
  publish 64 phase pairs to the block, exchange one barrier for seven copies of
  that work. Keep the fused projection's independent per-warp positions intact.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b standalone writer,
  0.53–0.88 at 32 or more live columns across a layer, 0.73–1.08 for shorter
  windows. Require >=1.05x per target and no consistent >2% outside loss,
  byte-identical complete cache including untouched lanes and wraparound.
  Record widths in the fused projection's interval separately, without
  counting those as targets. Include partial physical envelopes and empty rows.

### WS52a. Preserve standalone writer FMA order

- **Regime and law.** WS52 first replay missed one BF16 rounding boundary.
  The compiler fused the other multiplicand of the final addition after
  moving sincos into shared memory. Keep the existing rounded x*sin term
  and fuse y*cos as emitted in the original writer, independently of load order.
- **Prediction (frozen 2026-12-28).** Same time and byte gates as WS52.

### WS52b. Restrict phase exchange to the short projection routes

- **Regime and law.** WS52a exact replay on a local 4070 Ti won 27/28 full
  cases, but just 1.011x at 2048 columns and 0.876x on one empty envelope.
  At that width the writer reads 40 MiB and writes 20 MiB, so reducing the
  phase instruction count cannot remove the bandwidth floor. Restrict the
  exchange to the existing KSplit and short Mma32/80/96 projection routes.
  On those routes derive the request and local column by dividing once by
  max_count, rejecting invalid lanes before physical column remapping.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b standalone writer,
  0.46–0.91 on the five short routes. Leave Mma64 and Fused64 unchanged.
  Require the WS52 correctness, gain and control gates on a fresh replay.

- **GPU A/B.** be4cf0f8b vs the changed kernel. Two CUDA graph ABBA runs per board, 64
  identical launches (12 for long prefill) per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Seeded FP32 scratch,
  five BF16 norm vectors, different ring slots and positions straddling a
  wrap. Compare all cache bytes after graph replay against the original
  kernel, including guards. These timings isolate the postprocessing writer.
- **Observed.** 297/297 target cells reached 1.05x.
  The 33 full targets per GPU cover physical widths 1–96, padded width 2048
  with 1–96 packed columns, and batches 2, 4 and 8. The 52 controls cover
  mixed, empty and long prefill calls up to width 2048. The existing Fused64
  projection uses no separate writer, so it is absent from the timing set.
  Keep sharing on the five short routes. The fastest cells exceeded the
  forecast and reached 2.334x, and the 468 controls stayed above 0.987x.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 33 | 4.37 | 3.52 | 1.164 | 1.256 | 1.572 | 0.999 |
| 2080 Ti | 33 | 5.13 | 3.47 | 1.208 | 1.518 | 1.829 | 0.998 |
| 3090 | 33 | 3.89 | 2.78 | 1.217 | 1.411 | 2.094 | 0.987 |
| 4060 Ti | 33 | 4.72 | 2.43 | 1.243 | 1.902 | 2.334 | 1.000 |
| 4070 Ti | 33 | 3.46 | 2.14 | 1.241 | 1.608 | 2.112 | 0.990 |
| 4070 Ti Super | 33 | 3.50 | 2.16 | 1.239 | 1.613 | 1.933 | 0.993 |
| 4090 | 33 | 2.80 | 2.01 | 1.188 | 1.383 | 1.788 | 0.999 |
| 5070 Ti | 33 | 3.51 | 2.23 | 1.194 | 1.570 | 2.080 | 0.999 |
| 5090 | 33 | 2.53 | 2.08 | 1.183 | 1.238 | 1.532 | 0.990 |
### WS60. Normalize directly into the verifier's hidden frame

- **Regime and law.** Dense DFlash and Gemma 4 MTP verification have
  a dedicated BF16 [hidden, columns] frame. Direct the target pass's
  last normalization into it to remove the subsequent row copy. Eliminate
  one launch and 4 * hidden * columns bytes. Keep the same reduction,
  intermediate allocations, column order, taps and feature writes.
- **Prediction (frozen 2026-12-28).** Relative time 0.52–0.84 against
  the same producer followed by copy_bf16_rows. Include standalone
  RMSNorm, residual and post-norm, single and dual Gemma branches.
  Require exact residual and output bytes on replay and >=1.05x per
  cell across verification widths and GPU generations. Measure the
  affected sequence, with no speed claim for complete verification.

- **GPU A/B.** Compare the producer followed by copy_bf16_rows against
  the same producer writing the final buffer. Producers use cc4403641,
  c7c5f216f and 7db36fca6. Copy is unchanged in 68d44842a. Two graph
  ABBA passes per board, 12 calls from 64 columns, 24 otherwise. Median
  of nine samples per arm after warm-up with the residual reset outside
  measurement. Divide mean A by mean B per cell. Report minimum, median
  and maximum ratios and median times in us. Synthetic inputs. Exact
  output, residual, unused temporary and guard bytes checked on replay.
- **Observed.** 6696/6696 target cells reached 1.05x.
  Across all nine GPUs, 6696 cases at 1.206–2.484x. Widths 1536, 2048,
  2560, 2688, 2816, 2880, 3072, 4096, 5120, 5376, 6656 and 8192.
  Columns 2, 4, 8, 16, 24, 32, 64, 96 and 128. Plain and offset RMSNorm,
  residual and post-norm, single and dual Gemma branches. Also include
  dependent launches for both residual families where supported. The
  strongest launch-bound cases improved more than forecast. One local
  WSL screening pass measured 0.611x on a 2560 x 4 residual. The same
  shape measured 1.854x and 1.833x on the dedicated 4070 Ti.

| GPU | Cells | A us | B us | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| GV100 | 648 | 6.06 | 3.81 | 1.206 | 1.554 | 1.979 |
| 2080 Ti | 648 | 4.61 | 2.89 | 1.229 | 1.595 | 2.330 |
| 3090 | 648 | 4.01 | 2.39 | 1.280 | 1.686 | 2.376 |
| 4060 Ti | 648 | 3.06 | 1.79 | 1.224 | 1.718 | 2.148 |
| 4070 Ti | 648 | 2.96 | 1.69 | 1.250 | 1.738 | 2.204 |
| 4070 Ti Super | 648 | 3.07 | 1.75 | 1.278 | 1.746 | 2.222 |
| 4090 | 648 | 3.11 | 1.71 | 1.373 | 1.757 | 2.195 |
| 5070 Ti | 1080 | 3.41 | 1.89 | 1.273 | 1.772 | 2.433 |
| 5090 | 1080 | 3.40 | 1.87 | 1.347 | 1.796 | 2.484 |

### WFG08. Resolve Gemma 4 text QKV output roles at launch
- **Regime.** Gemma 4 sliding and full text layers, query-only MTP
  and shared-KV layers. BF16 query-only and BF16 output modes do
  not need the per-head row codec or all possible cache branches.
- **Law.** Fix the output role and rotation layout where known.
  Hoist immutable frequency and tensor metadata out of the thread's
  private storage. Compare separately with immutable metadata alone
  as a control, since WFG06 already used that technique in vision.
- **Frozen prediction.** At least 1.15× on 256- and 512-wide heads
  over the production kernel, 1.05–1.25× over an experimental
  immutable-parameter control. Include short and prefill grids,
  separate and tied K/V projections, query-only and cache outputs.
- **Acceptance.** Byte-exact query, K and V outputs, cache rows
  and guards. Do not count the shared parameter annotation as a
  separate finding. Require 1.05× on multiple generations without
  reliable losses above 3% in active modes.
- **Observed.** Gemma 4 text QKV preparation at head width 512.
  All active cells across both sweeps have a geometric mean of 1.132×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the existing generic QKV kernel in be4cf0f8b. Last column
  is the minimum ratio across all 78 active cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | Q16 K2 T36 (μs) | A/B | Q32 K4 T512 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 7.200 → 6.592 | 1.092× | 112.512 → 109.312 | 1.029× | 1.017× |
| RTX 2080 Ti | 10.653 → 8.943 | 1.191× | 139.456 → 108.532 | 1.285× | 1.022× |
| RTX 3090 | 5.077 → 4.565 | 1.112× | 65.624 → 56.832 | 1.155× | 1.018× |
| RTX 4060 Ti | 6.869 → 5.710 | 1.203× | 144.064 → 143.816 | 1.002× | 1.000× |
| RTX 4070 Ti | 4.373 → 3.712 | 1.178× | 56.792 → 43.704 | 1.299× | 1.055× |
| RTX 4070 Ti SUPER | 4.565 → 3.849 | 1.186× | 51.396 → 39.888 | 1.289× | 1.061× |
| RTX 4090 | 3.257 → 3.087 | 1.055× | 27.728 → 22.480 | 1.233× | 1.002× |
| RTX 5070 Ti | 3.652 → 3.259 | 1.120× | 36.660 → 26.404 | 1.388× | 0.998× |
| RTX 5090 | 2.913 → 2.829 | 1.030× | 20.364 → 14.908 | 1.366× | 0.998× |

- **Decision.** The role-specialization hypothesis missed the target. An immutable-parameter baseline performed similarly to production, fixing the Q-only and BF16 roles gave only about 1.04× locally, and early source loading fell to 0.952×. None of those changes are included. Instead each D512 lane can fetch its sixteen contiguous learned gains with two existing 16-byte feature loads before the original ordered reduction. Norm, rotation, PDL, cache binding, turning and codec semantics stay unchanged. Sliced gains with BF16-only alignment, D128 and D256 retain the original loads. The initial wider trial lost 8% at D128 and mostly broke even at D256. The D512 average is below the initial 1.15× prediction. Checked all Q, K, V, coded row and scale buffers including unused rows and surrounding guards, long positions distinct from placement indices, tied and separate K/V inputs, unrotated values, turned rows, and query-only calls.

### WS67. Publish the rounded Gemma 4 layer output during its residual update

- **Regime and law.** A DFlash tap consumes exactly the BF16 stream
  produced after the final feed-forward or per-layer update. Store
  that packet into the current feature plane while it remains live.
  This removes one short copy launch and 2 * h * tokens read bytes.
  Leave the stream store and normalized output unchanged.
- **Prediction (frozen 2026-12-28).** Against 7db36fca6 plus the
  faster WS65c copy, expect 0.50–0.80x elapsed for 1..16 tokens
  with one or two branches and 0.75–0.95x near 64. Include plain
  and programmatic joins when supported, H=1536..5376, multiple
  layer pitches, reused and displaced operands. Require exact stream,
  feature slice, guard and norm bytes, independent FP64 checks and
  >=1.05x per target. Keep large prefills out if memory bound.
- **Local screen.** All 220 reused cells passed (1.113–1.602x).
  Displacing 128 MiB and rotating through distinct buffers exposed
  28 misses at 128–512 tokens. The worst was 0.936x on [5120,512].
  Removing an L2 read saves little when interleaved writes to the
  full feature stack and two streams dominate external bandwidth.
- **WS67b prediction (frozen 2026-12-28).** Limit the fused write
  to short calls of at most 32 tokens, the same launch-bound band
  as WS65c. Predict 0.60–0.91x elapsed there. Require all active
  cells >=1.05x in both the reused and rotated check. Include
  longer controls which keep the split copy, and PDL joins on
  supporting devices.

- **GPU A/B.** Against 7db36fca6 plus the WS65c copy. Two CUDA
  graph ABBA passes per board, median of eleven event samples
  after warm-up, 32 calls through 64 tokens and eight above.
  The rotating check displaces 128 MiB before a graph of 4–24
  independent input/output sets. Divide mean A by mean B per cell.
  Min, median, max speedups and median times in us. Synthetic data,
  H=1536..6144 and T=1..128. Ordinary launches, and programmatic
  joins on the two Blackwell cards. Each branch type has a single
  normalized output. Check against the FP64 oracle and exact stream,
  feature slice, guard and norm bytes after capture and replay.
- **Observed.** 5764/5764 target cells reached 1.05x.
  Reused inputs reached 1.146–1.955x for 4840 cases, rotating
  inputs 1.076–1.877x for 924 cases. The join can save more than
  forecast when the split copy had serialized neighboring calls.
  Two of 990 controls fell below 0.98x, to 0.976x on 5070 Ti and
  0.977x on 4090, both arms using identical code. Each of the ten
  original vector residual kernel text sections was byte-identical
  before and after the patch on sm75/86/89/120a.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 524 | 5.89 | 4.71 | 1.147 | 1.261 | 1.474 | 0.989 |
| 2080 Ti | 524 | 4.86 | 3.60 | 1.193 | 1.345 | 1.588 | 0.991 |
| 3090 | 524 | 3.62 | 2.74 | 1.152 | 1.335 | 1.528 | 0.981 |
| 4060 Ti | 524 | 2.76 | 2.08 | 1.076 | 1.339 | 1.573 | 0.989 |
| 4070 Ti | 524 | 2.69 | 2.04 | 1.112 | 1.341 | 1.551 | 0.987 |
| 4070 Ti Super | 524 | 2.77 | 2.09 | 1.095 | 1.345 | 1.527 | 0.985 |
| 4090 | 524 | 2.88 | 2.14 | 1.151 | 1.367 | 1.546 | 0.977 |
| 5070 Ti | 1048 | 2.94 | 2.05 | 1.148 | 1.436 | 1.948 | 0.976 |
| 5090 | 1048 | 3.00 | 2.04 | 1.146 | 1.458 | 1.955 | 0.981 |
### WFG09. Gather per-layer embeddings inside the projection epilogue
- **Regime.** Gemma 4 text models with mapped per-layer token tables.
  Evaluate BF16 and Q8 G32 FP16 rows including the host mapping used by
  the loader. The existing per-layer-input epilogue already keeps the
  rounded projection in registers (WFG01).
- **Law.** A warp can read its layer slice directly, indexed by a token
  ID. Keep the rounded table value and preserve the original reduction.
  This removes a gather launch, 4 LPT bytes of device traffic and 2 LPT
  bytes of live scratch. PCIe traffic remains unchanged.
- **Frozen prediction.** Expect 1.15–1.5× for one to four decode tokens
  vs 68d44842a vector/quartet lookup + WFG01. Longer host-mapped grids
  should trend to parity. Compare mapped and device-resident controls
  across several layer counts, widths and sequence lengths.
- **Acceptance.** Byte-exact in-place output against both existing Ops,
  including repeated and out-of-order IDs. Require ≥1.05× on multiple
  generations for mapped tables, retain two Ops outside the winning
  regime and reject reproducible losses above 3%.
- **Observed.** 1.355× geometric mean over
  360 mapped-table cells and 1.852× on
  180 device-resident controls. A uses the 68d44842a dense
  vector or Q8 quartet gather followed by WFG01. B gathers during
  projection normalization. Both use the same BF16 in-place result.
  Two ABBA sweeps per cell. Each leg is the median of nine CUDA Graph
  replays of 64 calls. The table gives medians of the two leg-pair
  means across sweeps. Mapped aggregates use the active route only.

| GPU | BF16 P256 L35 T1, μs | A/B | Q8 P256 L42 T3, μs | A/B | Mapped mean | Mapped min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 6.400 → 4.136 | 1.547× | 9.880 → 7.256 | 1.362× | 1.371× | 1.125× |
| RTX 2080 Ti | 5.329 → 3.491 | 1.526× | 6.243 → 4.468 | 1.397× | 1.435× | 1.256× |
| RTX 3090 | 3.672 → 2.404 | 1.527× | 4.464 → 3.340 | 1.337× | 1.450× | 1.299× |
| RTX 4060 Ti | 3.860 → 2.875 | 1.343× | 5.335 → 4.375 | 1.219× | 1.277× | 1.157× |
| RTX 4070 Ti | 3.612 → 2.676 | 1.350× | 4.952 → 4.048 | 1.223× | 1.289× | 1.154× |
| RTX 4070 Ti SUPER | 3.912 → 2.840 | 1.377× | 5.184 → 4.212 | 1.231× | 1.286× | 1.160× |
| RTX 4090 | 3.402 → 2.248 | 1.514× | 3.950 → 2.923 | 1.351× | 1.382× | 1.222× |
| RTX 5070 Ti | 3.144 → 2.176 | 1.445× | 6.160 → 5.444 | 1.132× | 1.348× | 1.042× |
| RTX 5090 | 3.168 → 2.206 | 1.436× | 4.775 → 3.647 | 1.309× | 1.367× | 1.134× |

- **Decision.** Use the fused route for up to three tokens and 32,768 values in total. Dense widths are 64, 128, 256 and 512. Q8 uses only the last two. The 64- and 128-wide Q8 sweeps had repeatable mapped losses on GV100. Random-ID trials alone also missed regressions with repeated IDs on Blackwell (0.76× on 512-wide, three-token rows of 49,152 values). Those cases keep the two original Ops.
### WFG10. Normalize directly from the first text embedding
- **Regime.** Gemma 4 text prelude, without precomputed soft tokens.
  BF16 token tables and Q8 G32 FP16 rows already carrying the embedding
  scale need an RMSNorm after the gather. Preserved Q8_0 rows use a
  separate embedding scale and WFG03's rounded normalization.
- **Law.** Read the token row, dequantize and round once, apply the
  optional scale with the second BF16 boundary, and keep each rounded
  pair through the original normalization reduction. A single CTA can
  write both activation planes without an intermediate gather launch
  or a second global load of the token embedding.
- **Frozen prediction.** 1.15–1.5× for T=1–16 vs 68d44842a plus the
  respective production RMSNorm or WFG03. Larger grids should improve
  by 5–20% only when the extra table work does not cost occupancy.
- **Acceptance.** Byte-exact residual and normalized activations and
  an independent numerical oracle. Compare hot and rotating token
  rows over several widths on multiple generations. Retain the prior
  composition outside regimes with ≥1.05× and no repeatable losses
  above 3%.
- **Observed.** 1.558× geometric mean over
  2934 active cells, 1.569× at T≤16 and
  1.486× over 1071 displaced-row controls.
  A uses the 68d44842a gather plus plain RMSNorm or the WFG03 rounded scale/norm route including its fallback. Two ABBA sweeps per cell. Each leg is the

### WFX11. Pack both unit-offset MTP normalized projections in place
- **Regime.** Qwen3.5-family MTP stem, hidden and embedding input `[H,T]`
  with BF16 offset gains, including calls with supplied vision embeddings.
- **Law.** Two CTAs per column normalize the independent planes into
  their final halves. Replace two RMSNorms plus the packing transfer
  with one grid and avoid 8 HT bytes of normalized scratch traffic.
  Use the existing BF16 pair placement, block geometry and epilogue.
- **Frozen prediction.** 1.8–2.6× at T=1–16 and 1.25–1.65× at T=256
  vs the current pair of PDL-aware RMSNorms followed by the FC pack.
- **Acceptance.** Byte agreement with the staged projection input
  including off-stripe widths. Require ≥1.05× on multiple generations,
  exclude repeatable losses larger than 3%, and preserve fallback on
  unsupported layouts and sizes.
- **Observed.** 2.467× geometric mean over
  882 active cells, 2.551× at T≤16 and
  2.327× over 126 T=256 cells.
  A uses the two production offset RMSNorm calls plus mtp_pack_fc_input. Two ABBA sweeps per cell. Each leg is the
  median of nine CUDA Graph replays. The table shows medians of
  leg-pair means across sweeps, with geometric mean and minimum
  over each GPU's active cells.

| GPU | D2816 Q8 T1 cold (μs) | A/B | D5376 scaled Q8 T256 (μs) | A/B | Mean | Min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 4.300 → 3.392 | 1.268× | 23.552 → 15.488 | 1.521× | 1.439× | 1.039× |
| RTX 2080 Ti | 3.844 → 2.820 | 1.363× | 21.328 → 15.863 | 1.345× | 1.474× | 0.994× |
| RTX 3090 | 2.796 → 1.904 | 1.468× | 15.276 → 8.704 | 1.755× | 1.617× | 1.170× |
| RTX 4060 Ti | 2.208 → 1.504 | 1.468× | 11.390 → 6.822 | 1.670× | 1.557× | 1.027× |
| RTX 4070 Ti | 2.176 → 1.496 | 1.455× | 8.493 → 5.192 | 1.636× | 1.554× | 1.061× |
| RTX 4070 Ti SUPER | 2.192 → 1.472 | 1.489× | 8.632 → 4.992 | 1.729× | 1.591× | 1.105× |
| RTX 4090 | 2.336 → 1.568 | 1.490× | 6.528 → 3.712 | 1.759× | 1.615× | 1.178× |
| RTX 5070 Ti | 2.304 → 1.623 | 1.420× | 8.648 → 4.818 | 1.795× | 1.576× | 1.217× |
| RTX 5090 | 2.336 → 1.632 | 1.431× | 5.904 → 3.257 | 1.813× | 1.607× | 1.250× |

- **Decision.** The initial cold Q8 trial on SM120 lost 6% at D2816. Unconditional reads into inactive lanes made it worse, down to 0.69×. Selecting the number of stripes at launch and guarding only the tail removed that dependency. Restrict D to 1,536–6,144 in multiples of 128 and T to 1,024. The dense table path stops at 1,048,576 values because a wider displaced-table grid lost 8% on RTX 4060 Ti, and 15% with warm rows. The same guard excludes the D6144 T256 dense crossover on RTX 2080 Ti. The Q8 case keeps the larger tested envelope.

### WS70. Transform Dense context K/V in the prefix writer

- **Regime and law.** Every Dense DFlash committed context layer
  first transforms K/V into two BF16 scratch planes, then appends
  a device-selected prefix to a ring or paged cache. Only eight
  KV heads, D=64/128, no query, head RMSNorm and full rotation.
  Keep a head's BF16 packets in its warp while resolving its cache
  destination. Avoid one launch and 8 * 8 * D bytes of temporary
  writes and reads per live column, plus all work on the rejected
  suffix. Round V through BF16 before the existing saturating F16
  conversion. No relaxation of the key reduction or angle path.
- **Prediction (frozen 2026-12-28).** Against d9b2d665d full rotary
  plus 978c2dfbd paged or the existing cyclic prefix writer,
  expect 0.48–0.78x elapsed for 1..16 columns and 0.64–0.91x
  near 128 at full count. Shorter prefixes should gain more.
  Check both D values, bias and gain choices, packed and separate
  source projections, pitched rings, page crossings and rotating
  selectors. Require >=1.05x per target, exact cache bytes across
  launches and graph replay plus a direct host calculation.

- **GPU A/B.** Compare full-head d9b2d665d column outputs plus
  the 978c2dfbd paged or existing cyclic append, using the
  actual SM-based grid selector. Two CUDA graph ABBA passes per
  board, median of nine event samples per arm after warm-up.
  Graphs contain 24 calls through 16 columns and eight above.
  Divide mean A by mean B per cell. Ratios and median times in us.
  D=64/128, B=1/4/8, W=1/2/8/16/128 up to 128 total columns. Full,
  partial, one and empty prefixes, independent biases and packed
  or separate inputs. Check both complete cache planes and guards,
  change selectors and tables on replay, sample a row per case
  against FP64 keys and exact saturated values.
- **Observed.** 7488/7488 target cells reached 1.05x.
  Paged 2880/2880 1.296–4.828x, 2048 rings
  2880/2880 1.320–4.693x, 4096 rings 1728/1728 1.325–4.796x.
  Full prefixes alone reached 2304/2304 1.296–2.000x.
  The largest gains came when counts were zero and all input
  transformations could be skipped. Use this path through 128
  columns. Other storage formats and longer prefills stay on
  their existing paths.

| GPU | Cells | A us | B us | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| GV100 | 832 | 4.81 | 2.76 | 1.400 | 1.750 | 4.272 |
| 2080 Ti | 832 | 3.98 | 2.19 | 1.456 | 1.803 | 4.828 |
| 3090 | 832 | 3.74 | 2.20 | 1.481 | 1.675 | 3.922 |
| 4060 Ti | 832 | 2.83 | 1.66 | 1.296 | 1.662 | 3.871 |
| 4070 Ti | 832 | 2.77 | 1.65 | 1.416 | 1.656 | 3.714 |
| 4070 Ti Super | 832 | 2.88 | 1.75 | 1.381 | 1.646 | 3.369 |
| 4090 | 832 | 2.94 | 1.78 | 1.416 | 1.654 | 3.188 |
| 5070 Ti | 832 | 2.97 | 1.94 | 1.344 | 1.541 | 3.395 |
| 5090 | 832 | 3.00 | 1.97 | 1.325 | 1.542 | 3.247 |

### WS71. Initial G64 producer experiment (superseded by WS71b–c)

- **Initial assumption (incorrect).** Dense DFlash (without the second-generation
  selector) requests INT8 G64 rings and paged caches at D128.
  The short CW04 writer forms eight-lane groups from materialized
  BF16 columns. Each key-transform warp already owns 128 K and V
  channels. Give its two half-warps the corresponding quantization
  groups. Round both streams to BF16, reduce their magnitudes
  together in four exchanges and store scales through the existing
  FP16 boundary. Encode four codes per lane in the cache layout.
  Save the intermediate planes, a launch and suffix transforms.
- **Prediction (frozen 2026-12-28).** Against d9b2d665d plus
  204042aee, expect 0.53–0.81x elapsed at full count on 1..16
  columns and 0.65–0.95x near 128. Compare packed unsigned
  halfword maxima with two floating-point half-warp trees, plus
  two masked hardware maxima on sm80+. Discard packed arithmetic
  if not worthwhile. Check all code and FP16 scale bytes across
  wrap, page crossings, changed mappings, empty and partial
  counts, with zero and small represented scales. Require 1.05x
  per target and identical untouched rows.

- **Screen.** On Ada the 2048 ring median improved 1.658x with
  two 16-lane float trees, 1.619x with packed halfwords and
  1.484x with hardware reductions. Packed arithmetic narrowly
  won the paged median but had the weakest worst case across
  layouts. Keep two float trees and the shared codec.
- **GPU A/B.** Compare full-head d9b2d665d column outputs plus
  the 204042aee eight-lane G64 prefix writer. Two graph ABBA
  passes per board, median of nine event samples per arm after
  warm-up. Graphs contain 24 calls through 16 columns and eight
  above. Divide mean A by mean B per cell. Ratios and median
  times in us. D=128, B=1/4/8, W=1..128 up to 128 total columns.
  Full, partial, one and empty prefixes, independent biases and
  packed or separate inputs. Check both complete caches, including
  FP16 scales and padding. Change selectors during replay. Compare
  sampled group bytes with an independent host encoder.
- **Observed.** 7128/7128 target cells reached 1.05x.
  Paged 2376/2376 1.348–5.054x, 2048 rings
  2376/2376 1.262–4.801x, 4096 rings 2376/2376 1.260–4.958x.
  Full prefixes alone reached 2268/2268 1.260–1.844x.
  The upper end comes from empty prefixes. Original BF16
  prefix kernel text remained identical on sm75/86/89/120a.

| GPU | Cells | A us | B us | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| GV100 | 792 | 5.80 | 3.49 | 1.260 | 1.666 | 4.167 |
| 2080 Ti | 792 | 4.68 | 2.68 | 1.495 | 1.750 | 5.054 |
| 3090 | 792 | 4.35 | 2.47 | 1.485 | 1.766 | 4.000 |
| 4060 Ti | 792 | 3.29 | 1.85 | 1.518 | 1.747 | 3.799 |
| 4070 Ti | 792 | 3.24 | 1.85 | 1.573 | 1.749 | 3.714 |
| 4070 Ti Super | 792 | 3.37 | 1.92 | 1.554 | 1.763 | 3.375 |
| 4090 | 792 | 3.44 | 1.94 | 1.618 | 1.770 | 3.218 |
| 5070 Ti | 792 | 3.48 | 2.20 | 1.438 | 1.636 | 3.645 |
| 5090 | 792 | 3.51 | 2.23 | 1.479 | 1.629 | 3.316 |

### WS71b. Correct the INT8 consumer audit and preserve Qwen's key rounding

- **Regime and law.** The previous experiment used Dense projections,
  but the Dense planner allocates BF16 caches. The actual D128 INT8
  path is ordinary Qwen DFlash. Its key is normalized and rounded to
  BF16 *before* the fixed D128 rotation, again rounded, then encoded.
  A FOLD full layer omits the rotation. Match the pairs and warp tree
  of the existing D128 RMSNorm, use one warp per head to encode the
  two 64-wide groups of K and V from the same register pairs. Avoid
  a full normalized scratch plane, the in-place rotation and the
  suffix work. Replace the unneeded Dense INT8 path.
- **Prediction (frozen 2026-12-28).** Against cc4403641 RMSNorm, the
  applicable single-tensor RoPE and 204042aee G64 append, expect
  0.32–0.72x elapsed at 1..16 columns and 0.52–0.90x at 128.
  Also time single-K rmsnorm_rope plus append, which skips the
  intermediate rounding. Require >=1.05x per target and identical
  K/V codes and scales to the production sequence including FOLD.
- **WS71c (frozen before build).** A first local screen reached
  1.002x on a FOLD case. Compile out all rotations and their
  shared table for that route. Also measure packing halves back to
  four-code stores with two half-warp maxima per head, trading
  four shuffles for shorter reduction chains. Expect 5–15% less
  time on unrotated prefixes and 0–10% on rotating ones.
- **Local screen.** A compile-time switch for rotation kept the
  no-RoPE layer free of phase work. Four-code stores with a
  half-warp maximum beat two-code stores in every group median
  on the 4070 Ti. Public guarded tests passed with FP64 rotation,
  64-wide groups, scale underflow and zero groups in both layouts.
- **A/B.** Two ABBA passes on each board. Warmed CUDA graphs
  of 24 calls through 16 columns or eight calls above, median of
  nine events per arm. Ratio of mean A to mean B, median times
  in us. B=1/4/8 and W=1/2/5/8/12/16/32/128 up to 128 total
  columns. Full, partial, one-token and empty commits, page
  crossings, rings of 2048/4096, selector changes on replay.
  Compare complete code and scale planes to the ordinary
  three-stage route, plus independent host encoding checks.
- **Observed.** 2376/2376 reached 1.05x, range 1.229–4.650x.
  Full commits alone 756/756 1.229–1.838x. Unrotated paged
  FOLD commits 594/594 1.229–2.763x. Separately, 1782/1782
  rotating cells were 1.195–3.398x versus in-place single-K
  rmsnorm_rope and 204042aee. That comparison omits the
  intermediate rounding and is a timing reference only.
  Original BF16 binary text stayed identical on sm75/86/89/120a.
  Exclude the earlier incompatible Dense G64 experiment.

| GPU | Cells | A us | B us | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| GV100 | 264 | 6.55 | 4.15 | 1.229 | 1.612 | 4.253 |
| 2080 Ti | 264 | 5.16 | 3.11 | 1.279 | 1.679 | 4.650 |
| 3090 | 264 | 4.76 | 2.88 | 1.376 | 1.695 | 4.000 |
| 4060 Ti | 264 | 3.54 | 2.13 | 1.291 | 1.677 | 4.009 |
| 4070 Ti | 264 | 3.50 | 2.13 | 1.437 | 1.664 | 3.998 |
| 4070 Ti Super | 264 | 3.67 | 2.18 | 1.419 | 1.681 | 3.944 |
| 4090 | 264 | 3.84 | 2.28 | 1.537 | 1.728 | 3.895 |
| 5070 Ti | 264 | 3.99 | 2.46 | 1.504 | 1.641 | 3.970 |
| 5090 | 264 | 4.02 | 2.43 | 1.488 | 1.666 | 4.076 |

### WS72. Dispatch packed DFlash context layers in one grid

- **Regime and law.** A packed K/V projection exposes every layer's
  column before the first append. For L=2..8 disjoint layers with
  common geometry, move the layer loop to grid.z. Pass a bounded
  read-only descriptor array by value. Select each layer's page
  table or ring uniformly across a block. This removes L-1
  serialized launches without another host upload or scratch.
- **Prediction (frozen 2026-12-28).** Against 6711a1a29, expect
  0.19–0.75x elapsed at 1..16 columns and 0.40–1.05x at 32..128
  where the original launches fill more of the device. Screen for
  saturation before adopting the dispatch bound. Check BF16 K and
  FP16 V at D64/128, G64 at D128, all-local, mixed and all-paged
  layouts, bias and position changes, full, partial and empty
  prefixes. Require exact output bytes and >=1.05x per target.
- **Dispatch correction.** The active packed projection is Dense
  DFlash, which allocates BF16 keys and FP16 values for both
  destinations. Keep the synthetic INT8 group out of the shipped
  code and totals. Qwen's G64 route produces each layer separately.
- **A/B.** Against the WS70 single BF16 writer per layer
  (unchanged on WS71). Two ABBA passes per board. Median of
  nine events, 24 grouped appends per warmed graph through 16
  columns or eight above. Compare mean A to mean B per cell.
  All-paged, all-ring and alternating layers. B=1/4/8 and
  W=1/2/8/16/32/128 up to 128 total columns. Compare full
  caches including padding before and after mapping changes.
  The grouped BF16 kernels in the harness and production cubins
  match byte for byte on sm75/86/89/120a.
- **Observed.** 8046/8046 at 1.205–8.040x. Full counts alone
  3726/3726 at 1.205–8.010x. Paged 2232/2232 at 1.205–8.040x,
  ring 2232/2232 at 1.229–8.010x and mixed groups 3582/3582
  at 1.219–7.861x. Median times in us.

| GPU | Cells | A us | B us | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| GV100 | 894 | 10.98 | 3.31 | 1.364 | 3.439 | 7.803 |
| 2080 Ti | 894 | 9.15 | 2.56 | 1.354 | 3.445 | 8.040 |
| 3090 | 894 | 8.45 | 2.43 | 1.562 | 3.578 | 7.569 |
| 4060 Ti | 894 | 6.40 | 1.98 | 1.205 | 2.727 | 7.618 |
| 4070 Ti | 894 | 6.32 | 1.83 | 1.243 | 3.270 | 7.569 |
| 4070 Ti Super | 894 | 6.58 | 1.92 | 1.286 | 3.248 | 7.286 |
| 4090 | 894 | 6.79 | 1.92 | 1.482 | 3.634 | 7.496 |
| 5070 Ti | 894 | 7.13 | 2.03 | 1.399 | 3.292 | 7.645 |
| 5090 | 894 | 7.40 | 2.09 | 1.524 | 3.729 | 7.680 |

- **Standalone controls.** All eight pre-existing kernel text
  sections matched on sm75/86/89. On sm120a three ring kernels
  changed instruction scheduling after inlining. Time the live
  ring variants (BF16 both widths and rotating D128 G64) against
  36fe79c39 at identical addresses, with 64 calls per graph.
  Both sm120a boards passed all 540 controls at 0.992–1.013x,
  median 1.000x. Their tested binaries match production. FOLD
  full layers use pages, never an unrotated ring.
- **Layer indexing.** The loader collects consecutive K,V pairs,
  accepting a packed view only when the parts exhaust one parent
  in order. Layer i reads rows 2i and 2i+1 in units of 8*D. The
  execution constructor assigns independent monotonically
  increasing indices to local and full layers. Each addresses
  its own cache region. The grouped public test compares both
  regions against separate launches with different selectors.

### W3S02 (2026-12-28) — Gemma 4 prefill route scan

- **Regime.** Gemma 4 MoE prefill, 17–4096 tokens per slice, one CTA of 128 experts.
- **Counted law.** For T tiles of eight tokens, each thread fetches T entries twice while
  computing counts and bases. Stage a bounded group of independent reads and carry the
  prefix across the group. Short slices can retain all inputs until writing the bases.
- **Frozen gate.** Expect at least 1.3x median at 128+ tokens from overlapping L1/L2 loads.
  Keep a group gain of at least 1.05x without repeatable >2% losses on shorter controls.
  Require exact tile bases, offsets, job lists and touched expert count against a host scan.

- **W3S02 second freeze.** An eight-way unroll by itself lost as much as 33% at short
  counts. Partition long scans across 4 or 8 contiguous tile stripes with 128 threads
  per stripe. Sum stripe totals in shared memory and offset each stripe by its predecessors.
  At 32+ tiles predict at least 1.3x from parallel prefix carries. Keep shorter controls on
  their original scan or a register-resident scan subject to the same correctness and gates.
- **W3S02 third freeze.** Four stripes help at 128+ tiles, eight hurt short slices.
  A slice has at most 32768 assignments and 639 jobs, so pack counts and jobs into separate
  half-words for a single exclusive scan. This removes one five-shuffle chain and two CTA
  barriers. Expect a further 1.10x on shorter slices. Use the same gate and oracle.
- **Measured.** CUDA graph ABBA, two repetitions, nine GPUs from GV100 through RTX 5090,
  31 widths including short final slices, concentrated, clustered and spread assignments.
  The packed scan with eight stripes at 128+ tiles gave 1.303x median at 128+ tokens,
  1.460x at 128+ tiles (324/324 above 1.05x), and 1.189x across all 837 cells
  (1.005–2.063x, 830 at >=1.05x). A first combined version left the stripe bounds
  dynamic in the one-stripe case and regressed to 0.81x at 768 tokens on RTX 2080 Ti.
  Making that stripe statically zero removed the loss. All job lists, counts, offsets and
  tile bases matched a serial host scan. Pre-Ampere runs only cover this isolated kernel.
| gv100 | 1312 | 2.255 | 1.873 | 1.204× | 1.074× | 1312 | 0 |
| 2080ti | 1312 | 1.725 | 1.422 | 1.213× | 1.085× | 1312 | 0 |
| 3090 | 1312 | 1.713 | 1.454 | 1.178× | 1.060× | 1312 | 0 |
| 4060ti | 1312 | 1.326 | 1.154 | 1.149× | 1.057× | 1312 | 0 |
| 4070tis | 1312 | 1.329 | 1.160 | 1.146× | 1.033× | 1310 | 0 |
| 4070ti | 1312 | 1.297 | 1.114 | 1.164× | 1.063× | 1312 | 0 |
| 4090 | 1312 | 1.376 | 1.200 | 1.147× | 0.958× | 1311 | 1 |
| 5070ti | 1312 | 1.374 | 1.175 | 1.169× | 1.013× | 1294 | 0 |
| 5090 | 1312 | 1.400 | 1.205 | 1.161× | 1.000× | 1307 | 0 |
| All | 11808 | 1.508 | 1.289 | 1.170× | 0.958× | 11782 | 1 |
| Ring images | 5904 | 1.475 | 1.255 | 1.175× | 1.008× | 5893 | 0 |
| Paged | 5904 | 1.542 | 1.324 | 1.165× | 0.958× | 5889 | 1 |
| D128 H8 | 1476 | 1.512 | 1.289 | 1.173× | 1.025× | 1473 | 0 |
| gv100 | 870 | 10.123 | 9.674 | 1.046× | 0.930× | 396 | 106 |
| 2080ti | 870 | 9.820 | 9.595 | 1.023× | 0.918× | 171 | 141 |
| 3090 | 870 | 7.452 | 6.756 | 1.103× | 1.004× | 750 | 0 |
| 4060ti | 564 | 6.919 | 6.145 | 1.126× | 1.009× | 510 | 0 |
| 4070tis | 852 | 4.825 | 4.350 | 1.109× | 1.003× | 761 | 0 |
| 4070ti | 1134 | 5.340 | 4.782 | 1.117× | 1.021× | 1101 | 0 |
| 4090 | 1116 | 3.922 | 3.496 | 1.122× | 1.000× | 986 | 0 |
| 5070ti | 870 | 4.430 | 4.035 | 1.098× | 0.983× | 603 | 55 |
| 5090 | 1224 | 3.782 | 3.392 | 1.115× | 0.930× | 913 | 62 |
| All | 8370 | 5.673 | 5.176 | 1.096× | 0.918× | 6191 | 364 |
| Two or more splits | 6804 | 6.151 | 5.616 | 1.095× | 0.918× | 5035 | 290 |
| gv100 | 2496 | 12.932 | 11.437 | 1.131× | 1.005× | 2332 | 0 |
| 2080ti | 2496 | 10.561 | 9.009 | 1.172× | 1.055× | 2496 | 0 |
| 3090 | 2496 | 8.577 | 7.652 | 1.121× | 1.009× | 2327 | 0 |
| 4060ti | 2496 | 6.261 | 5.610 | 1.116× | 1.000× | 2290 | 0 |
| 4070tis | 2496 | 6.407 | 5.752 | 1.114× | 1.000× | 2293 | 0 |
| 4070ti | 2496 | 6.214 | 5.582 | 1.113× | 1.007× | 2245 | 0 |
| 4090 | 2496 | 6.548 | 5.872 | 1.115× | 1.025× | 2337 | 0 |
| 5070ti | 2496 | 6.302 | 5.465 | 1.153× | 0.997× | 2417 | 2 |
| 5090 | 2496 | 6.454 | 5.624 | 1.148× | 0.989× | 2370 | 5 |
| All | 22464 | 7.529 | 6.656 | 1.131× | 0.989× | 21107 | 7 |
| SM80+ without sparse stress | 11648 | 7.102 | 6.515 | 1.090× | 0.989× | 10481 | 5 |
| SM80+ fresh final | 2912 | 7.061 | 6.457 | 1.094× | 1.000× | 2697 | 0 |
| gv100 | 2240 | 5.168 | 3.708 | 1.394× | 0.938× | 2140 | 86 |
| 2080ti | 2240 | 3.825 | 2.877 | 1.329× | 0.968× | 2125 | 40 |
| 3090 | 2240 | 3.652 | 2.762 | 1.322× | 0.944× | 2130 | 87 |
| 4060ti | 2240 | 2.854 | 2.233 | 1.278× | 0.931× | 2023 | 98 |
| 4070tis | 2240 | 2.924 | 2.226 | 1.314× | 0.935× | 2122 | 87 |
| 4070ti | 2240 | 2.771 | 2.109 | 1.314× | 0.936× | 2123 | 89 |
| 4090 | 2240 | 2.920 | 2.207 | 1.323× | 0.940× | 2152 | 74 |
| 5070ti | 2240 | 2.996 | 2.088 | 1.435× | 0.994× | 2137 | 38 |
| 5090 | 2240 | 3.108 | 2.096 | 1.483× | 0.963× | 2152 | 33 |
| All | 20160 | 3.292 | 2.433 | 1.353× | 0.931× | 19104 | 632 |
| 8 through 32 splits | 11808 | 3.613 | 2.700 | 1.338× | 0.931× | 11040 | 407 |
| Full valid | 10080 | 3.514 | 2.593 | 1.355× | 0.977× | 9849 | 17 |
| gv100 | 3840 | 5.470 | 4.077 | 1.342× | 1.027× | 3829 | 0 |
| 2080ti | 3840 | 4.342 | 2.917 | 1.488× | 0.901× | 3767 | 45 |
| 3090 | 3840 | 3.853 | 2.789 | 1.381× | 0.956× | 3797 | 3 |
| 4060ti | 3840 | 3.995 | 2.490 | 1.604× | 1.002× | 3822 | 0 |
| 4070tis | 3840 | 3.067 | 2.166 | 1.416× | 1.000× | 3785 | 0 |
| 4070ti | 3840 | 3.121 | 2.093 | 1.491× | 1.002× | 3819 | 0 |
| 4090 | 3840 | 2.615 | 2.147 | 1.218× | 0.957× | 3562 | 33 |
| 5070ti | 3840 | 2.668 | 2.046 | 1.304× | 0.891× | 3610 | 46 |
| 5090 | 3840 | 2.283 | 1.965 | 1.162× | 0.908× | 3240 | 165 |
| All | 34560 | 3.368 | 2.454 | 1.372× | 0.891× | 33231 | 292 |
| 4-slot | 17280 | 3.298 | 2.319 | 1.422× | 0.958× | 16924 | 53 |
| 8-slot | 17280 | 3.439 | 2.598 | 1.324× | 0.891× | 16307 | 239 |
| gv100 | 1024 | 10.655 | 4.542 | 2.346× | 1.013× | 1022 | 0 |
| 2080ti | 1024 | 9.187 | 3.434 | 2.675× | 1.042× | 1020 | 0 |
| 3090 | 1024 | 6.700 | 3.106 | 2.157× | 1.038× | 1022 | 0 |
| 4060ti | 1024 | 4.847 | 2.517 | 1.926× | 1.005× | 1022 | 0 |
| 4070tis | 1024 | 3.943 | 2.308 | 1.708× | 1.036× | 1022 | 0 |
| 4070ti | 1024 | 3.929 | 2.228 | 1.763× | 1.037× | 1023 | 0 |
| 4090 | 1024 | 3.468 | 2.215 | 1.565× | 1.040× | 1022 | 0 |
| 5070ti | 1024 | 6.544 | 2.240 | 2.921× | 1.497× | 1024 | 0 |
| 5090 | 1024 | 5.337 | 2.163 | 2.467× | 1.479× | 1024 | 0 |
| All | 9216 | 5.660 | 2.663 | 2.126× | 1.005× | 9201 | 0 |
| SM80+ gated, no holes | 2240 | 5.576 | 2.996 | 1.861× | 1.005× | 2234 | 0 |
| SM80+ ungated, short | 1344 | 3.915 | 1.989 | 1.968× | 1.036× | 1341 | 0 |

### NA10. Fit the INT8 QSA producer grid to its selection domain

- Gap-map regime and counted law. The QSA producer dispatches 17 CTAs per head and row even when the host selection has fewer than 17 words. A 32-pool word covers one complete split. Cap launched splits and coordinate its consumer with that bound.
- Prediction before timing. 1.1–1.6x speedup for short selection envelopes with fewer than eight bitmap words. Compare with
  NA09 on be4cf0f8b. Use Ampere through Blackwell where INT8 QSA row attention is supported. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

The 17-way row grid executes empty producer CTAs even when the host can
prove they own no blocks. The selection bitmap has 32 pools per word and
each split processes 32 pools. Cap the grid by the number of words and pass
that limit to the live merge. Preserve all workspace strides. At one and
two rows the improvement was near parity. Keep the parent path below four
rows and above eight words.

Time the producer and its dependent merge together, compared with NA09.
Use the actual split route limit by SM count, row counts 4–64, H16 and H24,
shuffled pages, masked tails, random holes, gates on and off, and an offset
in a larger output buffer. Poison the maximum and value planes before the
candidate correctness run to expose omitted producers. B in the CSV is
the word count. This is the INT8-G64 row kernel, available on SM80+ only.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against NA09 on be4cf0f8b.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3090 | 1152 | 20.895 | 17.877 | 1.169× | 0.976× | 856 | 54 |
| 4060ti | 576 | 15.498 | 12.016 | 1.290× | 1.016× | 527 | 0 |
| 4070tis | 960 | 15.382 | 12.595 | 1.221× | 0.985× | 885 | 4 |
| 4070ti | 960 | 15.400 | 12.977 | 1.187× | 1.011× | 891 | 0 |
| 4090 | 1344 | 15.185 | 12.727 | 1.193× | 0.980× | 1066 | 21 |
| 5070ti | 960 | 14.278 | 12.316 | 1.159× | 0.988× | 746 | 37 |
| 5090 | 1344 | 14.834 | 12.276 | 1.208× | 0.970× | 1083 | 168 |
| All | 7296 | 15.855 | 13.238 | 1.198× | 0.970× | 6054 | 284 |
| 4 through 8 rows | 2688 | 12.288 | 10.770 | 1.141× | 0.970× | 1918 | 246 |
| At least 16 rows | 4608 | 18.395 | 14.931 | 1.232× | 0.976× | 4136 | 38 |

### NA11. Directly address full QSA bitmap prefixes

- Gap-map regime and counted law. A dense 32-pool window is enumerated by 32 dependent bit-clears in a single thread, then shared page indirection. A full prefix can identify its pages by rank alone. Prove density from the counted bitmap before taking the shortcut.
- Prediction before timing. 1.07–1.3x speedup for fully selected rows through the 512-pool boundary. Compare with
  NA10 on be4cf0f8b. Use Ampere through Blackwell where INT8 QSA row attention is supported. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

Assign one bitmap word per lane. A warp scans the popcounts and finds each
destination's source word with five shuffle steps. Select the corresponding
bit within that word and address its cache page directly. All four warps can
locate the partial last block. One writes the page offsets. There is only
one shared handoff. No assumption of density or change in key ordering.

The first shortcut used the prefix length. It was faster on dense masks
but regressed repeatedly with artificial holes. Replace it with rank lookup
for 2 through 32 words, including sparse top-k rows. One-word calls stayed
near parity or regressed on Blackwell. Keep their prior mapping. The wide
and whole-row producers also retain their prior code. This supersedes both
the dense and sparse mapping experiments and counts as one change.

Time producer and merge against NA10, with and without its grid trim.
Use both head groups on the seven SM80+ boards, compact and full grids,
a nonzero launch offset, fragmented pages, partial tails, holes and masked
rows. The token frontier runs from 1 through 3999 before the current row
batch. B denotes bitmap words. The public test crosses the 32-word limit.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against NA10 on be4cf0f8b.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3090 | 1708 | 26.096 | 23.074 | 1.131× | 1.039× | 1696 | 0 |
| 4060ti | 964 | 16.845 | 14.872 | 1.133× | 1.049× | 961 | 0 |
| 4070tis | 1460 | 17.701 | 15.664 | 1.130× | 1.030× | 1451 | 0 |
| 4070ti | 1460 | 18.347 | 16.234 | 1.130× | 1.042× | 1454 | 0 |
| 4090 | 1972 | 17.648 | 15.637 | 1.129× | 1.032× | 1956 | 0 |
| 5070ti | 1460 | 17.247 | 15.247 | 1.131× | 0.975× | 1380 | 5 |
| 5090 | 1972 | 16.576 | 14.634 | 1.133× | 0.964× | 1817 | 11 |
| All | 10996 | 18.515 | 16.373 | 1.131× | 0.964× | 10715 | 16 |
| Forced holes | 3388 | 18.514 | 16.489 | 1.123× | 0.964× | 3274 | 8 |
| Compact | 4784 | 13.738 | 12.027 | 1.142× | 0.975× | 4730 | 7 |
| Full | 6212 | 23.297 | 20.764 | 1.122× | 0.964× | 5985 | 9 |
| gv100 | 4032 | 4.178 | 3.214 | 1.300× | 1.006× | 3822 | 0 |
| 2080ti | 4032 | 3.449 | 2.583 | 1.336× | 1.041× | 4028 | 0 |
| 3090 | 4032 | 2.995 | 2.338 | 1.281× | 0.985× | 3905 | 8 |
| 4060ti | 4032 | 3.351 | 2.144 | 1.563× | 1.021× | 4008 | 0 |
| 4070tis | 4032 | 2.494 | 1.887 | 1.321× | 0.979× | 3892 | 5 |
| 4070ti | 4032 | 2.501 | 1.837 | 1.362× | 0.979× | 3956 | 9 |
| 4090 | 4032 | 2.097 | 1.814 | 1.156× | 0.994× | 3533 | 2 |
| 5070ti | 4032 | 2.221 | 1.777 | 1.250× | 0.954× | 2923 | 118 |
| 5090 | 4032 | 1.863 | 1.754 | 1.062× | 0.931× | 1350 | 827 |
| All | 36288 | 2.708 | 2.106 | 1.286× | 0.931× | 31417 | 969 |
| One token | 6048 | 1.837 | 1.675 | 1.096× | 0.950× | 4449 | 302 |
| Six or more tokens | 12096 | 3.818 | 2.605 | 1.465× | 0.931× | 11396 | 150 |
| gv100 | 960 | 102.761 | 101.067 | 1.017× | 0.957× | 132 | 166 |
| 2080ti | 960 | 75.270 | 72.766 | 1.034× | 0.947× | 369 | 291 |
| 3090 | 960 | 32.052 | 28.197 | 1.137× | 0.914× | 767 | 87 |
| 4060ti | 960 | 33.784 | 29.766 | 1.135× | 0.918× | 775 | 74 |
| 4070tis | 960 | 24.319 | 21.655 | 1.123× | 0.889× | 748 | 87 |
| 4070ti | 960 | 27.663 | 24.302 | 1.138× | 0.901× | 774 | 91 |
| 4090 | 960 | 18.106 | 16.477 | 1.099× | 0.913× | 645 | 120 |
| 5070ti | 960 | 27.321 | 20.592 | 1.327× | 0.836× | 870 | 50 |
| 5090 | 960 | 20.098 | 15.462 | 1.300× | 0.795× | 851 | 57 |
| All | 8640 | 33.697 | 29.524 | 1.141× | 0.795× | 5931 | 1023 |
| Multiple tiles per split | 6048 | 65.280 | 55.998 | 1.166× | 0.795× | 4576 | 456 |
| One tile or less | 2592 | 7.202 | 6.630 | 1.086× | 0.878× | 1355 | 567 |
| Page table | 5760 | 30.043 | 27.326 | 1.099× | 0.795× | 3569 | 847 |
| Coded rows | 4320 | 36.115 | 32.523 | 1.110× | 0.899× | 3233 | 314 |
| BF16 sync control | 960 | 80.737 | 80.746 | 1.000× | 0.947× | 3 | 389 |

### W3F19. Publish DSA index keys while preparing normalized queries
- **Regime and cost law.** NemoChonk's sparse index path appends LayerNorm of the projected keys and then normalizes the unprojected query input. The two operations read independent data, while the key projection has already completed and no selector can run yet. Co-schedule the paged writes and the query normalization in one grid, preserving the original per-lane reductions and the key storage mask.
- **Frozen prediction.** 1.12–1.6× for short sparse decode or verify calls T≤32 and H=2048–8192 versus the strongest published index key and LayerNorm launches in order. Verify both products exactly and keep long calls on their current routes.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 1.252× geometric mean over 864 GPU and shape pairs. Minimum 1.090×. Before is the faster of the two published key launch geometries (81d9eb8f4, codex/w2-cw27) plus the published affine query LayerNorm (8f814a9d1, codex/group-norms) at each tested shape. After is their joint launch. The head projections are excluded.
- **Method.** CUDA Graph replays with 64 calls per sample below T64 and 20 calls at T64. Separate slot and paged-cache cases use the same arithmetic and the same function. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | H2688 T8 paged in μs | H4608 T32 slot in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 9.172 → 7.220 | 12.532 → 10.320 | 1.256× | 1.120× |
| RTX 2080 Ti | 7.403 → 5.487 | 9.763 → 7.852 | 1.284× | 1.150× |
| RTX 3090 | 6.912 → 5.086 | 9.210 → 7.433 | 1.262× | 1.140× |
| RTX 4060 Ti | 5.154 → 4.039 | 6.965 → 5.723 | 1.252× | 1.101× |
| RTX 4070 Ti | 5.216 → 3.936 | 6.988 → 5.728 | 1.249× | 1.135× |
| RTX 4070 Ti SUPER | 5.440 → 4.192 | 7.392 → 6.048 | 1.239× | 1.090× |
| RTX 4090 | 5.484 → 4.058 | 7.392 → 6.045 | 1.268× | 1.139× |
| RTX 5070 Ti | 5.958 → 4.601 | 8.094 → 6.740 | 1.233× | 1.103× |
| RTX 5090 | 6.147 → 4.772 | 8.611 → 7.141 | 1.227× | 1.102× |

- **Decision.** Use the paired call for sparse batches up to 64 rows. Larger 256-row controls averaged 1.109× with a 0.976× minimum, so retain the independent launches on wide batches.
| gv100 | 4608 | 99.495 | 93.428 | 1.065× | 0.834× | 3253 | 10 |
| 2080ti | 4608 | 43.022 | 37.933 | 1.134× | 0.965× | 4155 | 25 |
| 3090 | 4608 | 16.456 | 15.000 | 1.097× | 0.967× | 3348 | 96 |
| 4060ti | 4608 | 15.690 | 14.372 | 1.092× | 0.928× | 3409 | 142 |
| 4070tis | 4608 | 11.451 | 10.468 | 1.094× | 0.967× | 3463 | 84 |
| 4070ti | 4608 | 12.004 | 10.913 | 1.100× | 0.964× | 3710 | 64 |
| 4090 | 4608 | 9.586 | 8.711 | 1.100× | 0.959× | 3632 | 99 |
| 5070ti | 4608 | 9.681 | 9.291 | 1.042× | 0.799× | 1976 | 730 |
| 5090 | 4608 | 7.929 | 7.581 | 1.046× | 0.870× | 2232 | 511 |
| All | 41472 | 16.889 | 15.563 | 1.085× | 0.799× | 29178 | 1761 |
| D64 | 6912 | 11.875 | 10.756 | 1.104× | 0.870× | 5526 | 327 |
| D128 group 8 | 13824 | 12.651 | 11.580 | 1.092× | 0.799× | 10546 | 431 |
| G64 INT8 | 6912 | 29.264 | 27.517 | 1.063× | 0.834× | 3863 | 449 |
| Long window | 10368 | 35.388 | 33.888 | 1.044× | 0.881× | 4196 | 792 |

### NA25. Exploit the DFlash query tail's sixteen-key bound

- Gap-map regime and counted law. The query tile contains at most sixteen keys while the common path transfers and scores 32 or 64. Use the same first MMA fragment and bound zero padding, while keeping the score reduction order.
- Prediction before timing. 1.05–1.3x speedup for query-containing context partials. Compare with

### NA35. Resolve a page per tile for partial Gemma calls

- Gap-map regime and counted law. The stage loop looks up each row through the block table even though a 16- or 32-key tile occupies at most two pages. Hoist first and last pages for valid rows and reuse their bases across chunks.
- Prediction before timing. 1.05–1.2x speedup for paged BF16 and byte-coded Gemma decode. Compare with

### NA55. Pipeline the first represented page with query rotation

- Gap-map regime and counted law. The first staged key and value tile follows an expensive Hadamard transform. Move the query scales into the not-yet-live half expansion buffer and start K and V together with that transform.
- Prediction before timing. 1.05–1.25x speedup for grouped quantized attention, over NA54 if it wins. Compare with

### NA82. Exchange only complementary fragments across two KV warp slices

- Gap-map regime and counted law. Every output warp can keep half of its own accumulators and write only the half the other warp needs. Reduce each owned output from one local and one remote FP32 contribution in ascending split order.
- Prediction before timing. 1.05–1.2x speedup for GroupedDecode BF16, relative to NA81 if selected. Compare with
### NA87. Read cosine and sine as a full bank pair per rotation

- Gap-map regime and counted law. Use paired floats in the half-warp's matrix of angles and address each pair by the feature's major row. Two values per lane cover all 32 banks without conflicts or extra pitch.
- Prediction before timing. 1.05–1.2x speedup for Gemma 4 text QKV vs #1975. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

A sliding-window query block can never contain more than sixteen keys.
In direct D128 attention this is a substantial fraction of the work.
Retain full context K/V tiles but stage only the first sixteen rows on
the final query iteration. The score mask, probability fragment and
value multiply skip every omitted row. Stop the speculative value load
at the same boundary. No causal-mask, normalization or ring format change.

The candidate is confined to direct D128 ring calls. NA24 is split only.
Test widths from 1 to 16 including both 32- and 64-row key tiles, 2048
and 4096 windows, 0 to 96 context keys, causal, symmetric and mixed
queries, BF16 and supported INT8 rings. Compare every output byte.
Wider four-head groups and coded rings may only break even.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA24 parent.
A partial tile can intersect at most two physical pages. Compute one base
for the initial fragment, and a second one only if the tile reaches into
another page. Keep slot arithmetic, prefill bindings and call-owned rows
on their existing path. The guarded second lookup matters at a table's
exact end, even if a later load discards the value.

Compare all partial values and both statistics in slots and shuffled
page pools. Include D64–512, runtime and fixed groups, 4–32 splits,
causal and sliding calls, repeated endpoints and BF16 or coded KV. The
test forces the ordinary producer in isolation, including shapes that may
use a different route in a session. The gain is strongest on paged
Ampere and newer GPUs. Older architectures improved less than 5% overall.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA35 parent.
Grouped FP8 and K8V4 attention. Stage the first page in the time
previously spent clearing and rotating queries. Only clear the suffix
of the rounded query tile. Its live rows, including masked rows, are
fully written by their warps. Query scales use the idle first bytes of
the expanded value plane. After the scale read the existing wait and
CTA barrier precede any writes to that plane. Keep the barrier after
a fused append. The arithmetic, split partition and plans are unchanged.

Compare the grouped producer including normalization, staging and
the partial writes. The sweep uses all four supported head geometries,
read-only and append inputs, two-row masks, shuffled page tables,
partial query tiles and contexts through 8167. Compare every partial,
the maxima, sums and writable cache bytes. Older architectures serve
as cross-generation controls. The isolated improvements for just
skipping the redundant clear and just pipelining the first page were
smaller than 5% each in the pilot. They form one scheduling change here.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA55 parent.
GroupedDecode on the native BF16 path. Keep the low eight query rows
and rolling page table window in registers. Two KV partners retain
half of their own value fragments and publish the complementary
half. Both participate in the epilogue, still using weights in
the original KV order. No change in schedule, cache format, split
counts, reduction order or workspace. Predicated loads skip inactive
rows. Turing retains shared staging after a forced candidate measured
0.834×. Volta has a separate width-one implementation.

The pilot measured the exchange alone at 1.01–1.02×. Publish it
together with the query/page lifetime change as one kernel design.
Compare all four supported geometries, the two-SM-wave production
target, fixed and extended capacities, cached calls, masks and
fused append. Check every partial, statistic and complete cache byte.
The public identity test runs the one-D-warp reference and the
two-D-warp production schedule independently.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA82 parent.
Stacked on #1975. Keep its gain loads. This change addresses a different
cost inside the text QKV kernel. A half warp reads column j of sixteen
rows of angles. At D512 each array has a 16-float stride so those reads
hit just two banks. Pair cosine and sine and permute the column by its
row on write and read. All 16 distinct float2 addresses now use disjoint
banks. Neither the angle calculation nor the rotation arithmetic changes.

Use only the D512 layout. The 5070 Ti lost 4% at D256 with paired angles
in the screen, and a swizzle with separate arrays lost up to 20% on some
D512 calls. The final implementation leaves D128 and D256 on the original
source. Across 360 control comparisons those paths measured 1.000×.
Keep the same grid, PDL wait, KV mapping, cache encoders and synchronization.

## Verification

Exercise one to 512 tokens, 16 and 32 query heads, one to four KV heads,
Q-only and KV-only calls, padded outputs, shifted gain, tied and separate
K/V input, BF16 and FP8 cache writes, turn and unturned layouts, and long
positions distinct from placement. Compare complete Q, K, V, code and
scale buffers bit for bit including the guards. The public FP64 reference
test adds seven rotary widths on and around row boundaries. Timings below
are the D512 group including both aligned and shifted gains.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against #1975 (f9b9e9b40).
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| gv100 | 5376 | 73.417 | 59.166 | 1.241× | 1.030× | 5328 | 0 |
| 2080ti | 5376 | 29.775 | 27.263 | 1.092× | 0.965× | 3507 | 265 |
| 3090 | 5376 | 11.925 | 10.828 | 1.101× | 0.995× | 3629 | 34 |
| 4060ti | 5376 | 8.682 | 7.902 | 1.099× | 0.935× | 3535 | 76 |
| 4070tis | 5376 | 8.786 | 8.011 | 1.097× | 0.993× | 3464 | 60 |
| 4070ti | 5376 | 8.727 | 7.943 | 1.099× | 0.939× | 3546 | 85 |
| 4090 | 5376 | 8.828 | 8.045 | 1.097× | 0.994× | 3489 | 51 |
| 5070ti | 5376 | 6.541 | 5.856 | 1.117× | 1.010× | 4551 | 0 |
| 5090 | 5376 | 6.587 | 5.909 | 1.115× | 1.008× | 4566 | 0 |
| All | 48384 | 12.333 | 11.045 | 1.117× | 0.935× | 35615 | 571 |
| Group 8 | 24192 | 13.150 | 11.413 | 1.152× | 0.966× | 19215 | 199 |
| Group 4 | 24192 | 11.567 | 10.688 | 1.082× | 0.935× | 16400 | 372 |
| 64-row context tile | 6912 | 22.997 | 17.382 | 1.323× | 1.026× | 6816 | 0 |
| Empty context | 6048 | 8.050 | 6.527 | 1.233× | 0.977× | 6047 | 1 |

### NA28. Expand G64 context codes two half lanes at once

- Gap-map regime and counted law. Eight scalar conversions and products per G64 lane for each K and V in the INT8 context path dominate the short tile. Use packed operations or exact vectorized unpack without moving the rounding boundary.
- Prediction before timing. 1.05–1.3x speedup for int8 sliding window context. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

Load pairs of ring scales in a contiguous pass, then reconstruct signed
value bytes two at a time in FP16. Key expansion still rounds to BF16.
Only INT8 staging and expansion change. The two parts by themselves each
averaged about 4% in a pilot. Keep them together as a single codec change.

In a separate GPU check, exhaust all 256 signed codes times the 63,488
finite FP16 scale patterns, including signed zeros and subnormals. Packed
results equal float multiplication followed by FP16 rounding in all
16,252,928 cases per GPU. Non-finite scales are outside this check.
The timing compares the full D128 partial kernel with NA25 including
direct outputs, split records, mixed prefixes, ring wrap and causal cases.
Improvement concentrates at long context. Very short calls may lose.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA25 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| gv100 | 4224 | 126.679 | 120.933 | 1.048× | 0.966× | 1912 | 387 |
| 2080ti | 4224 | 64.725 | 61.743 | 1.048× | 0.908× | 2222 | 787 |
| 3090 | 4224 | 21.350 | 20.341 | 1.050× | 0.973× | 1908 | 341 |
| 4060ti | 4224 | 21.515 | 20.458 | 1.052× | 0.983× | 1942 | 416 |
| 4070tis | 4224 | 16.222 | 15.479 | 1.048× | 0.971× | 1757 | 311 |
| 4070ti | 4224 | 17.025 | 16.209 | 1.050× | 0.973× | 1908 | 346 |
| 4090 | 4224 | 13.000 | 12.447 | 1.044× | 0.957× | 1665 | 373 |
| 5070ti | 4224 | 14.324 | 13.027 | 1.100× | 0.954× | 3516 | 154 |
| 5090 | 4224 | 11.197 | 10.209 | 1.097× | 0.938× | 3473 | 137 |
| All | 38016 | 23.480 | 22.164 | 1.059× | 0.908× | 20303 | 3252 |
| At least 1024 keys | 13824 | 59.032 | 54.362 | 1.086× | 0.937× | 10613 | 176 |
| Up to 96 keys | 13824 | 12.584 | 12.061 | 1.043× | 0.958× | 5242 | 2344 |
| gv100 | 2400 | 40.060 | 39.053 | 1.026× | 0.814× | 488 | 333 |
| 2080ti | 2400 | 24.955 | 24.374 | 1.024× | 0.850× | 272 | 141 |
| 3090 | 2400 | 8.991 | 8.436 | 1.066× | 0.942× | 1398 | 199 |
| 4060ti | 2400 | 6.771 | 6.386 | 1.060× | 0.956× | 1259 | 195 |
| 4070tis | 2400 | 6.264 | 5.887 | 1.064× | 0.921× | 1327 | 167 |
| 4070ti | 2400 | 6.208 | 5.830 | 1.065× | 0.889× | 1323 | 199 |
| 4090 | 2400 | 6.158 | 5.783 | 1.065× | 0.912× | 1327 | 174 |
| 5070ti | 2400 | 5.512 | 5.149 | 1.070× | 0.929× | 1249 | 154 |
| 5090 | 2400 | 5.408 | 5.036 | 1.074× | 0.886× | 1313 | 68 |
| All | 21600 | 9.115 | 8.624 | 1.057× | 0.814× | 9956 | 1630 |
| Page table | 10800 | 9.356 | 8.677 | 1.078× | 0.814× | 7013 | 495 |
| Slot control | 10800 | 8.881 | 8.572 | 1.036× | 0.850× | 2943 | 1135 |
| Paged BF16 | 5400 | 8.919 | 8.121 | 1.098× | 0.924× | 3911 | 243 |
| Paged byte cache | 5400 | 9.816 | 9.271 | 1.059× | 0.814× | 3102 | 252 |

### NA36. Submit Ampere zero-fill for partial tails

- Gap-map regime and counted law. A partial tile mixes vector shared writes of zero with async copies inside the warp and branch. Use a valid dummy row and asynchronous zero fill for lanes beyond each partial's end.
- Prediction before timing. 1.05–1.2x speedup for narrow BF16 tail grids. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

Use one 16-byte async copy instruction per BF16 or byte-coded fragment
of a partial tile, selecting zero source bytes and a safe row pointer
when a lane lies outside the live range. This replaces a mixed warp of
shared zero stores and async copies. Scale records, prefill, old
architectures without async copy and all arithmetic retain their paths.

Compare with NA35 including shuffled page tables and slots. Verify every
partial and statistic, including unchanged memory for skipped splits. The
producer is measured independently of the combine and PDL scheduling.
Very short contexts can lose or break even. Coded and BF16 coverage
extends through 4097 keys, 32 splits and repeated query positions.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA35 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3090 | 2400 | 8.429 | 7.929 | 1.063× | 0.857× | 1284 | 243 |
| 4060ti | 2400 | 6.408 | 6.032 | 1.062× | 0.889× | 1155 | 337 |
| 4070tis | 2400 | 5.900 | 5.517 | 1.069× | 0.837× | 1302 | 213 |
| 4070ti | 2400 | 5.848 | 5.479 | 1.067× | 0.871× | 1270 | 245 |
| 4090 | 2400 | 5.808 | 5.396 | 1.076× | 0.894× | 1426 | 189 |
| 5070ti | 2400 | 5.146 | 4.744 | 1.085× | 0.907× | 1513 | 148 |
| 5090 | 2400 | 5.048 | 4.646 | 1.087× | 0.897× | 1560 | 96 |
| All | 16800 | 6.004 | 5.596 | 1.073× | 0.837× | 9510 | 1471 |
| 1024+ keys | 5040 | 14.138 | 12.596 | 1.122× | 0.837× | 4014 | 278 |
| Through 16 keys | 3360 | 3.486 | 3.416 | 1.020× | 0.871× | 865 | 690 |
| BF16 | 8400 | 5.886 | 5.436 | 1.083× | 0.837× | 5016 | 1206 |
| Byte cache | 8400 | 6.124 | 5.762 | 1.063× | 0.895× | 4494 | 265 |

### NA39. Promote packed K and V operands to register-side decode

- Gap-map regime and counted law. The FP8 producer widens shared codes in place, reads the 16-bit tile back and synchronizes for each conversion. Feed registers directly at narrower dimensions where one warp consumes the fragment.
- Prediction before timing. 1.05–1.3x speedup for one warp row, D128 and D256 byte-coded partials. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

When exactly one warp row consumes a D128 or D256 hardware FP8
decode tile, use the existing value-fragment expansion in registers.
The tile keeps its existing footprint, offset and residency contract.
A codes-only allocation still requires both direct readers. A larger
allocation may now use both as well. Wider prefill and multi-warp-row
calls retain the old shared widening.

The exploratory direct-D128 key reader changed low bits on Ada, and is
excluded. This PR only changes V. Test repeated endpoints and normal positions, both windows
and shuffled pages, runtime and fixed groups across 2–64 splits.
Check every output and statistic byte. D128 gains on Ada are smaller
than 5% on average. D256 and Blackwell both improve more. These are
isolated producer timings, with no change in grid selection.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA36 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4060ti | 3360 | 6.742 | 6.422 | 1.050× | 0.924× | 1459 | 26 |
| 4070tis | 3360 | 6.294 | 5.994 | 1.050× | 0.928× | 1456 | 9 |
| 4070ti | 3360 | 6.262 | 5.960 | 1.051× | 0.906× | 1511 | 34 |
| 4090 | 3360 | 6.145 | 5.856 | 1.049× | 0.898× | 1405 | 24 |
| 5070ti | 3360 | 5.660 | 5.215 | 1.085× | 0.853× | 2415 | 152 |
| 5090 | 3360 | 5.482 | 5.068 | 1.082× | 0.800× | 2458 | 97 |
| All | 20160 | 6.083 | 5.733 | 1.061× | 0.800× | 10704 | 342 |
| D128 | 8640 | 5.999 | 5.679 | 1.056× | 0.853× | 4094 | 154 |
| D256 | 11520 | 6.147 | 5.774 | 1.065× | 0.800× | 6610 | 188 |

### NA48. Preserve K product order in direct byte contractions

- Gap-map regime and counted law. Repack each four-lane group with two shuffles and byte permute, so score MMA consumes the original dimension pairs while avoiding the full shared expansion.
- Prediction before timing. 1.05–1.2x speedup for D128 FP8 WR1. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

Read direct FP8 key fragments on single-warp-row D128 decode tiles.
Two quad shuffles select words containing the original even and odd
dimension pairs. A byte permutation reconstructs the former MMA operand.
The obvious contiguous-word conversion changed low bits on Ada. This
version retains the original Q layout, dot product order and score bits.
The plane allocation and resident CTA calculation are unchanged.

Exercise fixed and runtime groups, shuffled pages and slots, repeated
endpoints, causal and sliding ranges, two through 64 splits. Compare
every partial and both statistics to the previous implementation.
No speed claim for other widths, prefill, or larger warp groups.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA39 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4060ti | 1152 | 6.714 | 6.209 | 1.081× | 0.959× | 962 | 8 |
| 4070tis | 1152 | 6.354 | 5.861 | 1.084× | 0.919× | 1039 | 8 |
| 4070ti | 1152 | 6.278 | 5.781 | 1.086× | 0.990× | 1066 | 1 |
| 4090 | 1152 | 6.343 | 5.841 | 1.086× | 0.909× | 1075 | 1 |
| 5070ti | 1152 | 5.417 | 4.891 | 1.108× | 0.979× | 998 | 50 |
| 5090 | 1152 | 5.308 | 4.794 | 1.107× | 0.921× | 1039 | 39 |
| All | 6912 | 6.046 | 5.537 | 1.092× | 0.909× | 6179 | 107 |
| Page table | 3456 | 6.139 | 5.628 | 1.091× | 0.909× | 3097 | 50 |
| Slot | 3456 | 5.955 | 5.448 | 1.093× | 0.921× | 3082 | 57 |

### W3S35 (2026-12-28) — expose independent rotated KV planes

- **Regime.** D256 K8V4 and NVFP4 KV append, both head counts, direct and
  batched calls including per-row valid lengths. Incremental against CW07.
- **Counted law.** Every warp serially rotates and encodes K then V. At decode
  width, only two or four warps can make progress. Split K and V into separate
  CTA rows, with the original page address and per-group codec. Test a shorter
  block for sparse grids. Preserve the tiled wide kernel if it remains faster.
- **Frozen gate.** Expect 1.4x on 1–16-token calls. Require >=1.05x median,
  bit-identical cache, code and scale planes through page and batch boundaries,
  no repeated loss beyond 2% in controls. Verify all GPUs against CW07.
- Two warps per CTA won through the small calls in initial screening. Wide
  and heavily batched grids showed repeated losses on a smaller GPU. Check
  the first CTA wave via total physical row count, including padded batches.
  Preserve the launch and tiled path beyond the one-wave range.
- **Measured.** Across nine boards, 320/324 one-to-sixteen-token cells met
  1.05x, median 1.431x. The changed grid measured 1.400x (1.079–1.726x),
  all 594 cells above 1.05x. NVFP4 alone 1.470x, asymmetric K8V4 alone
  1.356x. All four planes matched including padding. 450 unchanged controls
  measured 1.000x, minimum 0.982x. Using the split for all sizes instead
  regressed to 0.913x with two warps on the 4060 Ti screening run.
| gv100 | 2000 | 135.182 | 134.220 | 1.007× | 0.963× | 0 | 287 |
| 2080ti | 2000 | 31.486 | 30.481 | 1.033× | 0.936× | 429 | 93 |
| 3090 | 2000 | 25.340 | 24.350 | 1.041× | 0.950× | 619 | 27 |
| 4060ti | 2000 | 14.922 | 14.090 | 1.059× | 0.975× | 1305 | 36 |
| 4070tis | 2000 | 12.720 | 12.004 | 1.060× | 0.948× | 1322 | 39 |
| 4070ti | 2000 | 13.274 | 12.488 | 1.063× | 0.985× | 1399 | 29 |
| 4090 | 2000 | 11.367 | 10.721 | 1.060× | 0.946× | 1353 | 28 |
| 5070ti | 2000 | 10.028 | 9.442 | 1.062× | 0.966× | 1333 | 156 |
| 5090 | 2000 | 9.094 | 8.588 | 1.059× | 0.927× | 1284 | 131 |
| All | 18000 | 18.715 | 17.839 | 1.049× | 0.927× | 9044 | 826 |
| FP8 | 9000 | 18.537 | 17.695 | 1.048× | 0.927× | 4435 | 462 |
| K8V4 | 9000 | 18.895 | 17.984 | 1.051× | 0.934× | 4609 | 364 |
| Hardware FP8 | 12000 | 11.735 | 11.066 | 1.060× | 0.927× | 7996 | 419 |
| Software controls | 6000 | 47.600 | 46.357 | 1.027× | 0.936× | 1048 | 407 |

### NA64. Move grouped probability invalid tests out of the exponential dependency

- Gap-map regime and counted law. A row with all negative infinities can subtract a pinned zero instead. Keep the score greater-than predicate to reject NaNs. Simplify the dependency for the valid case.
- Prediction before timing. 1.05–1.15x speedup for Causal score stripes. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

Grouped D256 FP8 and K8V4 score epilogue after NA55. Read two aligned
FP16 key scales as a word. Form the causal upper limit once per row
and keep the exact visibility predicate for beside-chain columns.
The tile origin is never below the split start. The weight calculation
maps a NaN score to minus infinity and subtracts a finite zero on
empty rows only. A masked score consequently produces zero. The
maximum stored in the split stays minus infinity on that row.

Measured on both codecs, all four query geometries, widths 1–9,
partial and masked batches, append and cache-only modes. Check
the split outputs and statistics bytewise, including unwritten slots
and the entire mutable cache. The strongest improvement is on Ada.
Turing, Ampere and Volta are below 5% on average. No change to public
formats, launch plan, arithmetic order or accumulator precision.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA55 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| gv100 | 2720 | 146.396 | 141.231 | 1.037× | 0.929× | 1281 | 509 |
| 2080ti | 2720 | 31.869 | 30.603 | 1.041× | 0.900× | 881 | 59 |
| 3090 | 2720 | 25.442 | 24.469 | 1.040× | 0.939× | 926 | 92 |
| 4060ti | 2720 | 14.368 | 13.433 | 1.070× | 0.975× | 1881 | 36 |
| 4070tis | 2720 | 12.485 | 11.680 | 1.069× | 0.937× | 1908 | 33 |
| 4070ti | 2720 | 12.886 | 12.039 | 1.070× | 0.952× | 1929 | 39 |
| 4090 | 2720 | 11.267 | 10.538 | 1.069× | 0.905× | 1923 | 33 |
| 5070ti | 2720 | 9.943 | 9.496 | 1.047× | 0.927× | 1126 | 272 |
| 5090 | 2720 | 9.112 | 8.689 | 1.049× | 0.892× | 1159 | 219 |
| All | 24480 | 18.704 | 17.736 | 1.055× | 0.892× | 13014 | 1292 |
| FP8 | 12240 | 18.524 | 17.571 | 1.054× | 0.892× | 6564 | 753 |
| K8V4 | 12240 | 18.885 | 17.904 | 1.055× | 0.900× | 6450 | 539 |
| Single tile of queries | 21600 | 17.621 | 16.660 | 1.058× | 0.892× | 12499 | 967 |
| Two query tiles | 2880 | 29.255 | 28.364 | 1.031× | 0.927× | 515 | 325 |
| 3090 | 440 | 8.589 | 7.971 | 1.078× | 0.998× | 336 | 1 |
| 4060ti | 440 | 6.467 | 5.952 | 1.087× | 0.996× | 362 | 3 |
| 4070tis | 440 | 6.208 | 5.688 | 1.091× | 0.998× | 382 | 1 |
| 4070ti | 440 | 5.962 | 5.492 | 1.085× | 0.947× | 370 | 7 |
| 4090 | 440 | 5.506 | 5.074 | 1.085× | 0.969× | 362 | 5 |
| 5070ti | 440 | 5.553 | 5.143 | 1.080× | 0.984× | 308 | 42 |
| 5090 | 440 | 5.278 | 4.839 | 1.091× | 0.857× | 348 | 24 |
| All | 3080 | 6.147 | 5.665 | 1.085× | 0.857× | 2468 | 83 |
| Append | 1232 | 6.208 | 5.784 | 1.073× | 0.857× | 918 | 37 |
| Read-only | 1232 | 5.911 | 5.397 | 1.095× | 0.909× | 1061 | 26 |
| Ragged | 616 | 6.519 | 5.983 | 1.090× | 0.923× | 489 | 20 |

### NA76. Split homogeneous cached pages away from the append frontier

- Gap-map regime and counted law. Only the last tile of the context can contain a mix of old and new K/V. Issue full tiles with no per-row branch, reusing a simple address for both operands.
- Prediction before timing. 1.05–1.25x speedup for Grouped BF16 short attention. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

Grouped32 verification keeps a rolling warp window of physical pages
and starts its first lookup with the independent query staging. A tile
entirely in the represented cache issues paired contiguous copy packets.
A mixed tile or a partial last tile retains per-row validity and source
selection. Keep all writes, saturation, scale, dot and reduction arithmetic
the same. Key masks, aligned partitions, side columns and Grouped64 do
not opt in. NA82 targets the disjoint GroupedDecode specialization.

Time the production two-wave target for widths 2–8, both narrow and
extended envelopes and all four supported head shapes. Include two-row
masked batches, cached and fused append cases, shuffled tables and page
tails. Compare all partials and cache bytes. Gains on Volta and
Blackwell are below 5%. The grouped verification kernel is otherwise
unchanged for both the standalone and batch wrappers.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA82 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| gv100 | 528 | 153.651 | 149.864 | 1.025× | 0.972× | 38 | 56 |
| 2080ti | 528 | 25.398 | 22.184 | 1.145× | 0.996× | 432 | 4 |
| 3090 | 528 | 13.150 | 12.404 | 1.060× | 1.000× | 328 | 0 |
| 4060ti | 528 | 9.958 | 9.405 | 1.059× | 0.971× | 315 | 3 |
| 4070tis | 528 | 9.127 | 8.595 | 1.062× | 0.970× | 349 | 5 |
| 4070ti | 528 | 9.045 | 8.554 | 1.057× | 0.974× | 333 | 7 |
| 4090 | 528 | 8.402 | 7.899 | 1.064× | 0.973× | 377 | 3 |
| 5070ti | 528 | 8.265 | 8.072 | 1.024× | 0.961× | 55 | 87 |
| 5090 | 528 | 7.746 | 7.554 | 1.025× | 0.932× | 68 | 102 |
| All | 4752 | 14.146 | 13.379 | 1.057× | 0.932× | 2295 | 267 |
| Append | 1188 | 14.487 | 13.686 | 1.059× | 0.940× | 664 | 137 |
| Read-only | 3168 | 13.638 | 12.912 | 1.056× | 0.932× | 1415 | 116 |
| Ragged | 396 | 17.653 | 16.603 | 1.063× | 0.986× | 216 | 14 |
| gv100 | 270 | 12.600 | 11.222 | 1.123× | 0.996× | 244 | 1 |
| 2080ti | 270 | 12.421 | 9.209 | 1.349× | 1.087× | 270 | 0 |
| 3090 | 270 | 8.006 | 6.727 | 1.190× | 1.033× | 265 | 0 |
| 4060ti | 270 | 8.183 | 6.318 | 1.295× | 0.999× | 251 | 1 |
| 4070tis | 270 | 5.923 | 4.847 | 1.222× | 1.023× | 253 | 0 |
| 4070ti | 270 | 6.474 | 5.085 | 1.273× | 1.029× | 253 | 0 |
| 4090 | 270 | 4.798 | 4.152 | 1.155× | 1.021× | 243 | 0 |
| 5070ti | 270 | 4.992 | 4.506 | 1.108× | 0.980× | 197 | 7 |
| 5090 | 270 | 4.169 | 3.883 | 1.074× | 0.985× | 160 | 10 |
| All | 2430 | 6.979 | 5.837 | 1.196× | 0.980× | 2136 | 19 |
| Q-only | 324 | 6.037 | 4.964 | 1.216× | 1.020× | 302 | 0 |
| FP8 store | 324 | 6.956 | 5.998 | 1.160× | 0.985× | 218 | 13 |
| Shifted | 324 | 7.752 | 6.281 | 1.234× | 1.005× | 307 | 0 |
| T=1 | 270 | 3.541 | 3.217 | 1.101× | 0.985× | 210 | 7 |

### WFP06. Consume accepted draft counts directly in QSA tail commit
- **Regime.** Qwen4 and Qwen3.8 Flash-Next speculative commit.
  The accepted draft count excludes the anchor. Every QSA layer
  reads the count of rows to retain including that anchor.
- **Law.** Add one directly in the tail CTA for accepted drafts.
  Other users still supply counts including the anchor. Remove the
  count-only launch and compact the per-round scratch allocation.
- **Frozen prediction.** 1.3–1.8× versus the count kernel followed by
  #1901, at B=1–16 and one to sixteen QSA layers. Include scalar,
  packed and ordinary direct-count controls.
- **Acceptance.** Byte-exact tail keys and positions across slots,
  including zero counts. Require ≥1.05× on multiple generations
  with no reliable active regressions >3%.
- **Observed.** Speculative QSA commit. The two example columns compare the count kernel and the #1901 tail kernel against a single tail update.
  All active cells across both sweeps have a geometric mean of 1.550×.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the round count kernel followed by #1901 on speculative calls, or #1901 alone on ordinary controls. Last column
  is the minimum ratio across all 90 timed cells including controls for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | 8 layers B1 T8 (μs) | A/B | 16 layers B4 T16 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 2.872 → 1.684 | 1.705× | 2.976 → 1.776 | 1.676× | 0.991× |
| RTX 2080 Ti | 2.531 → 1.470 | 1.722× | 2.576 → 1.499 | 1.719× | 0.994× |
| RTX 3090 | 2.260 → 1.368 | 1.652× | 2.264 → 1.388 | 1.631× | 0.996× |
| RTX 4060 Ti | 1.736 → 1.032 | 1.682× | 1.728 → 1.040 | 1.661× | 0.995× |
| RTX 4070 Ti | 1.728 → 1.032 | 1.674× | 1.737 → 1.065 | 1.632× | 0.997× |
| RTX 4070 Ti SUPER | 1.704 → 1.051 | 1.621× | 1.774 → 1.120 | 1.585× | 0.997× |
| RTX 4090 | 1.856 → 1.113 | 1.667× | 1.856 → 1.120 | 1.658× | 0.997× |
| RTX 5070 Ti | 1.664 → 1.024 | 1.625× | 1.696 → 1.024 | 1.656× | 1.000× |
| RTX 5090 | 1.728 → 1.088 | 1.588× | 1.760 → 1.087 | 1.620× | 0.999× |

- **Decision.** Pass the number of accepted drafts directly to QSA commit. The scalar and packed tail kernels add the anchor as a compile-time constant. Remove the count-only kernel and its 256-byte round allocation. Other callers retain the row-count contract. This change is based on #1901 and requires neither the PLE operator nor a revised cache layout. A trial with an unconditional runtime add cost 3.2% on a packed row-count control locally, so the final variant resolves the units at launch. Checked complete BF16 key and I32 position buffers against a CPU oracle, mixed accepted counts including -1, permuted rows, three-axis positions, packed and unaligned inputs, and both counting conventions.

### WFG11. Produce Gemma 4 vision coordinates and normalized patch rows together
- **Regime.** Gemma 4 vision towers with the two learned axial tables.
  Compare against the direct position grid in 53b0e2023 and the first
  input RMSNorm, including rectangular raster grids and D=1152.
- **Law.** A raster CTA knows both table rows and its output position.
  Keep the rounded patch pairs through RMSNorm, saving one launch and
  one global read of the entire patch plane. Coordinate output remains
  available for every subsequent two-axis rotation.
- **Frozen prediction.** 1.15–1.35× on small grids and 1.05–1.2× at
  2,304 patches. The larger grids may cross the standalone vector
  route when the working set leaves L2.
- **Acceptance.** Byte-exact residual, normalized activations and XY
  metadata against the complete existing operator sequence. Check an
  independent numerical oracle and repeated measurements on multiple
  generations. Require ≥1.05× and no consistent losses above 3% in
  the released regime.
- **Observed.** 1.435× geometric mean over
  486 active cells, 1.507× at patches≤576 and
  1.275× over 153 displaced-row controls.
  A uses the 53b0e2023 direct axial grid plus plain RMSNorm. Two ABBA sweeps per cell. Each leg is the
  median of nine CUDA Graph replays. The table shows medians of
  leg-pair means across sweeps, with geometric mean and minimum
  over each GPU's active cells.

| GPU | D1152 24×24 (μs) | A/B | D1152 48×48 (μs) | A/B | Mean | Min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 9.056 → 5.920 | 1.530× | 37.919 → 29.312 | 1.294× | 1.510× | 1.131× |
| RTX 2080 Ti | 11.872 → 7.173 | 1.655× | 42.426 → 31.967 | 1.327× | 1.519× | 1.066× |
| RTX 3090 | 6.272 → 4.200 | 1.493× | 24.832 → 20.576 | 1.207× | 1.414× | 1.082× |
| RTX 4060 Ti | 7.021 → 4.759 | 1.475× | 20.629 → 13.984 | 1.475× | 1.393× | 0.974× |
| RTX 4070 Ti | 5.504 → 3.616 | 1.522× | 14.144 → 9.984 | 1.417× | 1.394× | 0.983× |
| RTX 4070 Ti SUPER | 5.120 → 3.456 | 1.481× | 13.312 → 9.977 | 1.334× | 1.416× | 0.982× |
| RTX 4090 | 4.223 → 2.944 | 1.434× | 9.216 → 7.168 | 1.286× | 1.440× | 1.026× |
| RTX 5070 Ti | 4.864 → 3.318 | 1.466× | 11.732 → 8.704 | 1.348× | 1.425× | 0.973× |
| RTX 5090 | 3.813 → 2.285 | 1.669× | 7.169 → 5.636 | 1.272× | 1.407× | 1.048× |

- **Decision.** Use the new route for 768–1,536 features in multiples of 128 and at most 3 Mi values. Larger planes repeatedly lost in the fully displaced 1,536×2,304 control and fell to 0.77× warm at 1,536×5,184 on RTX 4060 Ti. The initial coordinate writer lost about 5% cold on some smaller cases, so the final kernel stages axis rows and writes each coordinate as an int2. The displaced control can be close to parity even where warm inputs gain 40%.

### WFG07. Hold the standardized Gemma 4 vision pool in registers
- **Regime.** The 3×3 soft-token reduction at four to six 256-lane
  feature stripes, including 1152 hidden channels in the 31B tower.
- **Law.** GV02 already unrolls the spatial cells and interleaves four
  stripes. Resolve the number of stripes for the normalization epilogue,
  retain BF16-rounded FP32 values in registers through the warp reduction
  and remove both shared-memory transfers of H floats. Keep partial
  features and both BF16 boundaries in the original order.
- **Frozen prediction.** 1.07–1.3× over the prior GV02 implementation
  (53b0e2023), most visible at 64–256 output tokens and channel counts
  that exceed a four-stripe chunk. Measure the non-unrolled master
  control separately.
- **Acceptance.** Byte-exact outputs across all controls and the public
  FP64 checks. Require 1.05× on multiple generations versus both
  baselines, with no reliable active loss over 3%.
- **Observed.** Gemma 4 vision tower, 3×3 soft-token reduction. The table compares to the stronger GV02 kernel.
  All active cells across both sweeps have a geometric mean of 1.198× against GV02.
  The same scope gave 2.333× against the dynamic 3×3 pool from be4cf0f8b.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is GV02 (53b0e2023), with four feature tiles interleaved at K=3. Last column
  is the minimum ratio across all 36 active GV02 comparisons for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H1152 T64 (μs) | A/B | H1152 T256 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 4.774 → 4.390 | 1.087× | 7.872 → 7.008 | 1.123× | 1.000× |
| RTX 2080 Ti | 3.097 → 2.919 | 1.061× | 6.952 → 6.795 | 1.023× | 0.983× |
| RTX 3090 | 3.720 → 2.810 | 1.324× | 5.757 → 4.704 | 1.224× | 0.995× |
| RTX 4060 Ti | 2.690 → 2.211 | 1.216× | 6.464 → 6.492 | 0.996× | 0.976× |
| RTX 4070 Ti | 2.567 → 1.953 | 1.314× | 5.189 → 3.574 | 1.452× | 1.057× |
| RTX 4070 Ti SUPER | 2.662 → 2.026 | 1.314× | 4.183 → 3.504 | 1.194× | 1.155× |
| RTX 4090 | 2.713 → 2.031 | 1.336× | 3.637 → 3.072 | 1.184× | 1.125× |
| RTX 5070 Ti | 2.538 → 2.222 | 1.142× | 3.539 → 3.245 | 1.091× | 0.999× |
| RTX 5090 | 2.605 → 2.284 | 1.140× | 3.611 → 3.364 | 1.073× | 0.992× |

- **Decision.** GV02 in 53b0e2023 already unrolls the spatial reduction and interleaves four feature stripes. Its speedup is excluded from these gains. The new path carries four to six standardized feature values per thread in registers through the RMS reduction, with a 2-D CTA grid, bounded 32-bit addresses and only a final stripe predicate. All other shapes use the shared-row path. The first register-only version dropped to 0.702× on Quadro GV100. 2-D indexing helped Blackwell but six stripes still dropped to 0.821× on Volta. Bounding addresses and leaving prior stripes unconditional recovered the long register schedule. There are small losses in individual cells, including H=1408 T=256, despite the overall win. Checked all output and guard bytes against both prior implementations, including partial stripes with just one extra channel. Additional correctness controls exercise H=1 through 8192 and windows 1, 2 and 3.

### W3S03 (2026-12-28) — parallel Gemma 4 prefill route publication

- **Regime.** Gemma 4 MoE prefill, 17–4096 tokens, selection and local counts.
- **Counted law.** Eight ranks already reside in every lane. One lane issues all eight
  scale reads, local atomic reservations and 24 output stores. Distribute these across
  eight lanes and keep each route's existing normalization and expert tie order.
- **Frozen gate.** Expect 1.08x median from fewer transactions. Require median >=1.05x
  across GPU families and no repeatable >2% losses on concentrated, tied or spread routes.
  Require exact IDs, same floating weights, bijective local ranks and exact tile counts.
- **Measured.** CUDA graph ABBA, two repetitions, nine GPUs from GV100 to RTX 5090,
  18 slice sizes from 1 to 4096 including short final slices, spread/tied/clustered routes.
  Bounding partial loads by the actual prefill split count plus rank-parallel publication
  gave 1.209x median (1.097–1.493x), all 486 cells >=1.05x. On RTX 4060 Ti and 5090
  respectively the split bound alone gave 1.074x and 1.050x median, parallel stores alone
  1.081x and 1.155x in exploratory 17–4096 sweeps. Host IDs, normalization, counts and
  rank bijection passed. IDs and FP32 weights also matched the old kernel bit for bit.
  Pre-Ampere runs exercise this kernel in isolation only. No grouped GEMMs timed.

### NA17. Interleave the four sparse probability rows owned by a warp

- Gap-map regime and counted law. A warp executes up to four serial softmax max-sum pairs, each with a ten-shuffle dependency chain. Expose row-level ILP and keep recurrent states local, committing only final statistics.
- Prediction before timing. 1.1–1.5x speedup for DSA with 8–16 heads and multiple tiles. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

Once a warp needs a fourth row, retain the four recurrent maxima and
normalizers in registers. Interleave independent reductions and publish
statistics once per split. Padded rows can compute because their fragments
cannot contribute to a live output. The scan direction, max/sum trees and
probability rounding stay fixed. All four row groups overwrite P.

Keep the old loop at 1–12 heads. Forcing four rows at four heads lost about
5% in an exploratory run. Test the transition at twelve and thirteen and
an odd tail against the CPU oracle. Time both sides of the enabled domain
(13 and 16), including neutral splits, shuffled pages and both KV formats.
Throughput varies at very small grids and some individual samples regress.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA15 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| gv100 | 1080 | 98.532 | 91.837 | 1.073× | 0.976× | 560 | 5 |
| 2080ti | 1080 | 73.665 | 69.085 | 1.066× | 0.940× | 815 | 61 |
| 3090 | 1080 | 30.323 | 27.828 | 1.090× | 0.971× | 896 | 36 |
| 4060ti | 1080 | 32.820 | 30.048 | 1.092× | 0.924× | 850 | 54 |
| 4070tis | 1080 | 24.610 | 22.746 | 1.082× | 0.959× | 797 | 63 |
| 4070ti | 1080 | 26.906 | 24.432 | 1.101× | 0.957× | 904 | 41 |
| 4090 | 1080 | 18.149 | 16.790 | 1.081× | 0.951× | 815 | 56 |
| 5070ti | 1080 | 22.495 | 20.487 | 1.098× | 0.872× | 814 | 43 |
| 5090 | 1080 | 16.483 | 15.183 | 1.086× | 0.834× | 747 | 92 |
| All | 9720 | 31.685 | 29.193 | 1.085× | 0.834× | 7198 | 451 |
| 13 heads | 4860 | 30.261 | 27.826 | 1.088× | 0.834× | 3697 | 188 |
| 16 heads | 4860 | 33.175 | 30.627 | 1.083× | 0.872× | 3501 | 263 |
| Multiple tiles | 6480 | 57.817 | 52.320 | 1.105× | 0.834× | 5652 | 105 |

### NA20. Write out sparse attention records by pair

- Gap-map regime and counted law. Every DSA output thread scatters 16 individual values into records with a 258-float stride. Write adjacent pairs together and bypass redundant reads of the scale.
- Prediction before timing. 1.05–1.15x speedup for short sparse attention with many empty splits. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

Each MMA thread owns adjacent dimensions. Store them as float2 into
the aligned workspace (stride 258 floats) or as a packed BF16 pair
for a direct output. An output view offset by one BF16 keeps individual
stores. The division and rounding remain independent per element.

Time the aligned split records and direct outputs, checking every byte
against NA17 at 1, 4, 8, 12, 13 and 16 heads. Both head regimes, physical
slot order, shuffled pages, ragged and zero counts, and both codecs are
included. In the one-head case the write saving is small, and a long
gather can hide it almost completely. This is a store optimization only.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA17 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| gv100 | 4536 | 60.701 | 59.368 | 1.022× | 0.855× | 1258 | 1418 |
| 2080ti | 4536 | 42.853 | 40.845 | 1.049× | 0.867× | 1615 | 802 |
| 3090 | 4536 | 17.528 | 16.054 | 1.092× | 0.924× | 2417 | 272 |
| 4060ti | 4536 | 18.277 | 16.385 | 1.115× | 0.932× | 2370 | 208 |
| 4070tis | 4536 | 14.291 | 12.572 | 1.137× | 0.917× | 2616 | 183 |
| 4070ti | 4536 | 15.080 | 13.491 | 1.118× | 0.951× | 2544 | 194 |
| 4090 | 4536 | 10.943 | 9.561 | 1.145× | 0.905× | 2770 | 158 |
| 5070ti | 4536 | 13.273 | 11.999 | 1.106× | 0.946× | 2712 | 523 |
| 5090 | 4536 | 10.311 | 9.314 | 1.107× | 0.898× | 2810 | 377 |
| All | 40824 | 18.619 | 16.952 | 1.098× | 0.855× | 21112 | 4135 |
| Up to 32 selected keys | 11664 | 8.497 | 7.286 | 1.166× | 0.867× | 8441 | 633 |
| 1024+ selected keys | 11664 | 56.105 | 54.351 | 1.032× | 0.894× | 2717 | 1949 |
| Direct result | 9576 | 67.070 | 62.706 | 1.070× | 0.855× | 3394 | 1448 |
| Split records | 31248 | 12.572 | 11.353 | 1.107× | 0.894× | 17718 | 2687 |
| 1 head | 6804 | 14.355 | 14.225 | 1.009× | 0.855× | 650 | 1604 |
| 8+ heads | 27216 | 20.980 | 18.390 | 1.141× | 0.894× | 18897 | 1421 |

### W3F20. Retain the working score row across DSA histogram passes
- **Regime and cost law.** Each query block currently runs up to five global passes over a score row. Cache order keys in registers, pack the four shifts around this shared data and retain stable positions. Use the existing histogram and cutoff and compare to the strongest W2 selector. Also test whether closing an exact prefix improves the cached path.
- **Frozen prediction.** 1.15–1.6× for score rows of 2K–16K keys, where 2–16 values fit per thread. Keep the existing selector for larger rows or register pressure. Include equal scores, coarse buckets, broad exponents and ordinary floating scores.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Follow-up prediction.** A much shorter occupied prefix than the host envelope left unused comparisons and too few resident CTAs in the 16-word version. Select bounded four- or eight-word windows from the row length, test a 2049-key prefix under the larger envelopes again. Expect at least 1.10× below 8192 occupied keys without harming long generic calls.
- **Observed.** 1.177× geometric mean over 648 GPU and shape pairs. Minimum 0.997×. Before is the complete published selector at 147dff5a5. After keeps its exact set and order contracts. The columns use n, n−1, … visible keys, K=2048. Score generation and subsequent sparse attention are excluded.
- **Method.** CUDA Graph replays with six calls per sample in the active range. Four generated score families include random normal, identical, quantized and broad-exponent inputs. Every active envelope, batch and distribution has one counted result. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | 4096 keys T1 normal in μs | 8192 keys T32 flat in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 12.203 → 10.199 | 36.011 → 34.729 | 1.136× | 1.016× |
| RTX 2080 Ti | 8.987 → 7.640 | 26.257 → 25.899 | 1.119× | 0.997× |
| RTX 3090 | 8.360 → 6.691 | 13.141 → 10.203 | 1.203× | 1.105× |
| RTX 4060 Ti | 6.229 → 5.033 | 9.895 → 7.912 | 1.199× | 1.080× |
| RTX 4070 Ti | 6.304 → 4.980 | 9.836 → 7.595 | 1.209× | 1.110× |
| RTX 4070 Ti SUPER | 6.315 → 5.067 | 9.984 → 7.680 | 1.201× | 1.103× |
| RTX 4090 | 6.296 → 5.013 | 9.728 → 7.467 | 1.193× | 1.094× |
| RTX 5070 Ti | 5.061 → 4.355 | 8.984 → 7.144 | 1.176× | 1.051× |
| RTX 5090 | 5.167 → 4.483 | 9.256 → 7.217 | 1.165× | 1.057× |

- **Decision.** Apply with K≥2048 and K < max_keys ≤ 8192. The two-tile minimum and row-based staging avoid the unused register windows that slowed small K under overestimated envelopes. Declined controls, including pre-gate trials at 1025 keys, reached 0.926× in the final suite. An earlier fixed 16-word version fell to 0.528× on a much shorter occupied prefix, so it was dropped.

### W3S31 (2026-12-28) — resolve small Gemma group metadata in one CTA

- **Regime.** Gemma 4's small-token grouping stage (2–16 routed tokens, up to 128
  tokens supported internally).
- **Counted law.** Every call allocates 32 warps and two shared arrays for 1024
  assignments. At 16 tokens, half the CTA is idle and each warp can retain its
  assignments until the group offset handoff. Test lane-local inverse maps with
  one live warp per token and a compact block scan for touched experts. Use the
  existing prefill parallel publication as a separate comparator.
- **Frozen gate.** Expect 1.25x over the existing grouping stage through 16 tokens.
  Require >=1.05x over parallel-only publication, stable IDs, weights, unique
  experts and an exact inverse permutation (slot order within an expert is free).
  Preserve wider groups and the dependency protocol.
- Lane-local map handoff and a smaller CTA failed to beat parallel assignment.
  Try contiguous four-expert ownership instead. For each rank, compare the
  surviving local maxima, then elect the first tied lane by ballot. Contiguous
  ownership makes lane order equal expert order. Preserve original raw logits
  for the softmax, including ties and signed zeros. Check against both published
  code and the stronger parallel-only comparator across 1–128 tokens.
- The four-expert ownership screen beat parallel-only publication in Small-T.
  Test a shared helper on the two-split prefill path relative to W3S03. Include
  raw tie, NaN and signed-zero controls. Keep the separately benchmarked decode
  block-ranker unchanged because its selection and expert projection form one
  different launch.
- **Measured.** Two ABBA runs on nine GPUs. Small-T at 2–16 tokens reached
  1.540x (450/450 at 1.05x), or 1.386x against parallel-only assignment
  (427/450, minimum 0.998x). The prefill kernel against W3S03 measured 1.427x,
  all 810 at 1.05x. Restricting to the public token ranges, 1080/1080 reached
  1.05x with a 1.441x median. Exact IDs, weights and map invariants including
  tied and nonfinite scores. No repeatable loss below 0.98x.

### NA68. Publish normalized merge weights with a single warp handoff

- Gap-map regime and counted law. For up to a warp of live splits the block-wide maximum and sum can be computed without CTA scratch. Warp zero owns weights and denominator, other warps still fetch the column stages. Keep the sum reduction order.
- Prediction before timing. 1.05–1.2x speedup for causal BF16 and quantized CTA merges. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

The block still stages the numerator in parallel and keeps the original
FMA order. For up to 16 allocated splits only warp zero computes the
maximum and denominator. Publish weights and total in a single CTA
barrier. Larger capacities retain the full original kernel, compiled
separately. The 1–8 nonrotated byte-cache cases keep NA08's separate
register-only kernel. These calls are excluded from this table.

Exercise the old BF16 and quantized CTA kernels, masks, gates,
per-token aligned partitioning, batch rows, partial blocks, zero-sum
splits, and both value rotations. Compare all output bytes. The
19–32 split pilot reduced the benefit and is excluded from dispatch.
The public test compares both launch paths with the independent
pre-staging ordered reference, including NaNs in zero-weight splits.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA08 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| gv100 | 648 | 6.335 | 5.827 | 1.087× | 0.958× | 537 | 23 |
| 2080ti | 648 | 5.063 | 4.658 | 1.087× | 0.980× | 515 | 6 |
| 3090 | 648 | 4.400 | 4.044 | 1.088× | 0.943× | 511 | 15 |
| 4060ti | 648 | 4.372 | 3.942 | 1.109× | 0.928× | 542 | 11 |
| 4070tis | 648 | 3.430 | 3.148 | 1.090× | 0.933× | 508 | 19 |
| 4070ti | 648 | 3.509 | 3.190 | 1.100× | 0.949× | 533 | 17 |
| 4090 | 648 | 2.895 | 2.696 | 1.074× | 0.949× | 465 | 22 |
| 5070ti | 648 | 3.013 | 2.796 | 1.078× | 0.927× | 473 | 32 |
| 5090 | 648 | 2.543 | 2.385 | 1.066× | 0.945× | 424 | 33 |
| All | 5832 | 3.799 | 3.496 | 1.086× | 0.927× | 4508 | 178 |
| BF16 | 3456 | 3.927 | 3.642 | 1.078× | 0.927× | 2550 | 126 |
| Natural scales | 2376 | 3.620 | 3.295 | 1.099× | 0.958× | 1958 | 52 |
| 9–16 splits | 2592 | 3.968 | 3.715 | 1.068× | 0.927× | 1633 | 159 |

### NA72. Move a complete short column panel directly to its owner registers

- Gap-map regime and counted law. On full-width CTAs each output thread can issue one contiguous read per split and merge directly. Bypass shared transpose and its two handoffs on rows that fit in a register panel.
- Prediction before timing. 1.05–1.35x speedup for full-width 9–16 split BF16 and natural merges. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

Follow NA68's statistics warp with a different data path for the
numerator. On 256-column CTAs at capacities 8–16 each owner issues
one scalar load per live split and keeps the column panel locally.
The numerator no longer visits the 16 KiB transpose and requires no
inter-warp exchange. Keep the sum serial and skip zero-weight splits
before using partials. Do not speculatively consume NaNs.

The earlier NA08 is a separate single-warp kernel. Its nonrotated
quantized calls at capacities through eight retain precedence.
The changed cases are full CTAs with one owner per output element,
including BF16 and rotated outputs. The pilot on 1–7 splits had
individual regressions and those calls retain NA68's shared staging.
The 64-column schedule is also unchanged. Compare the output against
the parent in each timing, and against the independent pre-staging
reference in the production merge-order test.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA68 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| gv100 | 330 | 6.491 | 5.371 | 1.209× | 0.983× | 322 | 2 |
| 2080ti | 330 | 5.337 | 4.539 | 1.176× | 0.971× | 265 | 9 |
| 3090 | 330 | 4.580 | 3.870 | 1.184× | 0.977× | 311 | 2 |
| 4060ti | 352 | 4.225 | 3.481 | 1.214× | 1.028× | 351 | 0 |
| 4070tis | 330 | 3.444 | 2.867 | 1.201× | 1.030× | 324 | 0 |
| 4070ti | 352 | 3.383 | 2.803 | 1.207× | 1.028× | 346 | 0 |
| 4090 | 302 | 3.015 | 2.543 | 1.186× | 1.000× | 295 | 0 |
| 5070ti | 330 | 3.072 | 2.589 | 1.187× | 1.005× | 325 | 0 |
| 5090 | 302 | 2.658 | 2.298 | 1.156× | 0.998× | 280 | 4 |
| All | 2958 | 3.886 | 3.262 | 1.192× | 0.971× | 2819 | 17 |
| BF16 | 1512 | 4.217 | 3.512 | 1.201× | 0.971× | 1458 | 7 |
| Natural scales | 1446 | 3.568 | 3.019 | 1.182× | 0.977× | 1361 | 10 |

### NA49. Match D256 partial dynamic shared bytes to direct operands

- Gap-map regime and counted law. After NA39 both planes are direct in WR1. Halve the unused key and value footprints and adjust store offsets to raise CTA residency without changing the split schedule.
- Prediction before timing. 1.05–1.4x speedup for D256 WR1 FP8 under multiwave decode. Compare with
  be4cf0f8b unless a stronger parent is named below. Use Volta through Blackwell
  where the op is supported, including RTX 4090, 4070 Ti SUPER and GV100 as
  initial checks. The bounds estimate issue and latency savings on the full kernel.
- Gate. Exact bytes, including skipped destinations. Require >=1.05x geometric
  mean in the affected regime on a group of at least two GPUs. Reject repeatable
  losses exceeding 2% on fallback paths. Record misses and restricted variants.

## Scope

The single-warp-row D256 hardware FP8 partial reads both K and V
directly after NA39. Pack their two planes and move the score exchange
down. Keep the existing planner, grid and split count. Use a separate
physical tile only when the grid has at least 32 independent (batch
row, KV head) groups. Its shared storage fits below the default ceiling.
The original launch, specialization and allocation are unchanged for
smaller grids. Prefill, thin decode, BF16 and D128 stay on their paths.

## Revision and controls

The first version used batch >= 4. It averaged 1.231× in that
profile, but a small number of heads left too little independent work.
The worst comparison was 0.792×. The new
criterion uses the grid's z extent. It was chosen after that sweep,
then challenged on six unseen context lengths and irregular numbers
of rows and heads. In the new regime that pilot reached 1.314×
on 9216 comparisons. Retaining only the old dynamic allocation
on small grids was insufficient. They now use the original kernel too.

Run the final specialization over 27648 comparisons. 14976
of these call the same baseline function below 32 groups (mean
1.001×). For enabled cases with up to eight batch rows the
geometric mean is 1.284×, for four rows with eight heads
1.244×. The table covers only enabled calls. The six target
GPUs have hardware FP8 conversion. This is a producer measurement.

## Correctness

Compare all split outputs, maxima and sums byte for byte with NA39.
Batches use distinct queries and positions on a shared KV binding.
Sweep slot and page addressing, full and sliding attention, runtime
and fixed groups, one to 32 rows and contexts 47 to 8001. Public KV
binding tests include separate histories at three and four rows with
eight KV heads and adjacent sequence positions.

#### Measurements

Synthetic CUDA Graph kernel timing on the listed GPUs against the NA39 parent.
Two ABBA passes with different seeds. Each leg uses the median of seven
warm CUDA event times with reused buffers. Compute the ratio of the two leg
means per comparison, then geometric means across comparisons. The minimum
is a single comparison. Host dispatch time and end-to-end effects are outside
this measurement. The test compares candidate and reference bytes before timing.
Some measurements ran alongside CPU compilation, with serialized GPU work.

| GPU or domain | Comparisons | Before µs | After µs | Ratio | Lowest | ≥1.05× | <1× |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4060ti | 2112 | 44.289 | 32.380 | 1.368× | 0.992× | 2092 | 13 |
| 4070tis | 2112 | 29.155 | 21.622 | 1.348× | 0.991× | 2106 | 3 |
| 4070ti | 2112 | 30.941 | 22.728 | 1.361× | 1.009× | 2108 | 0 |
| 4090 | 2112 | 19.939 | 15.308 | 1.303× | 0.956× | 2054 | 26 |
| 5070ti | 2112 | 25.567 | 19.560 | 1.307× | 1.045× | 2110 | 0 |
| 5090 | 2112 | 15.544 | 12.683 | 1.226× | 0.975× | 2064 | 4 |
| All | 12672 | 26.106 | 19.809 | 1.318× | 0.956× | 12534 | 46 |
| Up to eight rows | 3840 | 18.793 | 14.636 | 1.284× | 0.993× | 3791 | 2 |
| Four rows, eight KV heads | 384 | 13.640 | 10.962 | 1.244× | 1.004× | 372 | 0 |
| Exactly 32 groups | 1920 | 18.103 | 14.313 | 1.265× | 0.956× | 1838 | 21 |

### WFG06. Avoid per-thread parameter copies for Gemma 4 vision QKV
- **Regime.** The general vision preparation kernel receives the three
  strided pointers and lengths by value and selects one of them per warp.
- **Law.** Taking the address of a dynamically indexed by-value parameter
  can force each thread to materialize a local copy. Explicitly immutable
  grid parameters let every warp read the same argument storage. No new
  launch geometry or arithmetic, including on unusual dimensions.
- **Frozen prediction.** The tiled WFG05 experiment moved from 1.02× to
  7× with the parameter change. Predict 2–6× for the original warp kernel
  alone at D=72 and 2304 patches. Compare WFG05 separately to this kernel.
- **Acceptance.** Byte-for-byte Q/K/V on standard and unusual dimensions,
  separate and packed projections, ≥1.05× on multiple generations without
  repeatable losses above 3%.
- **Extension.** Dense and Nemotron QKV have the same dynamically indexed
  parameter arrays. Test this same qualifier without changing any position,
  cache or normalization logic against the selected launch geometry of
  be4cf0f8b. Predict 1.15–2.0× from launches over multiple rows, preserving
  the represented cache payloads and scales. Include it here only if
  supported by the same performance and exactness criteria.
- **Single-patch control.** The qualifier alone at D=256, T=1 lost
  7–8% on SM120. Select the Q/K/V parameter members with constant indices
  in each branch to avoid indirect indexing as well. Expect 1.0–1.2×
  at one patch, retaining large gains for full grids.
- **Observed.** D=72, 16 heads, packed QKV. Both columns include all three outputs.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the original vision QKV warp kernel from be4cf0f8b. Last column
  is the minimum ratio across all 88 timed cells for that GPU.

### WFQ02. Apply packed Qwen vision QKV biases in the rotary pass
- **Regime.** Qwen vision blocks apply a per-channel bias to a contiguous
  QKV plane just before rotating the strided Q and K views.
- **Law.** A combined pass updates each element once, saving reads and
  writes of Q and K. Round the bias addition before rotation and preserve
  the packed V values exactly. Reuse the rotation across heads and Q/K.
- **Frozen prediction.** 1.25–1.7× for D=72 against the selected add_bias
  and cc4403641 rotary kernels at 100–2304 patches.
- **Acceptance.** Compare all Q, K and V values bytewise over both axes
  with arbitrary position IDs. Require ≥1.05× across generations and no
  repeatable losses above 3% on enabled geometries.
- **Observed.** D=72, 16 heads, packed QKV. Both columns include all three outputs.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the optimized add_bias in 37ef88e3e and selected RoPE in cc4403641. Last column
  is the minimum ratio across all 49 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | 108 patches (μs) | A/B | 2304 patches (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 43.494 → 9.574 | 4.543× | 911.552 → 159.553 | 5.713× | 1.026× |
| RTX 2080 Ti | 52.670 → 8.722 | 6.039× | 1134.462 → 156.915 | 7.230× | 1.042× |
| RTX 3090 | 30.170 → 6.306 | 4.784× | 628.760 → 99.966 | 6.290× | 1.038× |
| RTX 4060 Ti | 22.373 → 9.224 | 2.425× | 429.030 → 165.629 | 2.590× | 1.040× |
| RTX 4070 Ti | 15.060 → 5.884 | 2.559× | 274.170 → 95.187 | 2.880× | 1.038× |
| RTX 4070 Ti SUPER | 15.459 → 5.581 | 2.770× | 285.049 → 87.866 | 3.244× | 1.035× |
| RTX 4090 | 10.854 → 3.891 | 2.789× | 183.886 → 46.219 | 3.979× | 1.036× |
| RTX 5070 Ti | 12.537 → 4.993 | 2.511× | 221.146 → 79.690 | 2.775× | 1.051× |
| RTX 5090 | 7.184 → 2.696 | 2.665× | 113.246 → 34.042 | 3.327× | 1.049× |

- **Decision.** Mark the by-value plane arrays as immutable grid parameters. Select each source, stride, output and weight using constant member indices. This avoids materializing a private parameter copy for each thread. The arithmetic and grid stay unchanged for every supported head width. The same qualifier in dense QKV yielded only 0.975–1.003× over 75 local controls and was dropped. Checked both separate and packed projections, including D=32,68,256 and 13-head controls.

### WFG05. Reuse 2-D rotation coefficients in Gemma 4 vision QKV
- **Regime.** The 31B tower uses D=72 with 16 heads and packed QKV or
  separate projections. Other variants may use D=64, 80, 96 or 128.
- **Law.** The original warp computes power and trig once per Q or K
  head, often twice per lane for D>64. Reuse a computed coefficient
  across at least Q and K. Keep the 32-lane norm partition and original
  FP32 frequency and rotation order.
- **Frozen prediction.** 1.4–2.2× at D=72 over be4cf0f8b on pictures
  above 100 patches, including 53b0e2023's corrected position order.
- **Acceptance.** Match all three outputs bitwise on both separate and
  packed projection strides, including nonstandard positions and grids.
  Require ≥1.05× on multiple generations without repeated losses above
  3% on enabled cases.
- **First attempt.** Coefficient sharing alone reached only 1.022× on
  2304 patches and lost 4% for one patch on RTX 4070 Ti. Dynamic indexing
  into the by-value plane array may force per-lane copies. Try immutable
  grid parameters and compare against an equally qualified generic kernel.
  Predict 1.2–2.0× from avoiding copies, then 1.1–1.5× from sharing.
- **Correction.** On SM120 the first tile changed the second rotation
  output by up to 5 BF16 bit-pattern steps near cancellation. Disassembly
  showed the tile fused the sine instead of the cosine term. Pin both
  sums to the reference's sine multiplication followed by cosine FMA.
  Expect unchanged performance and exact matches.
- **Observed.** D=72, 16 heads, packed QKV. Both columns include all three outputs.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is the optimized generic vision QKV warp kernel from WFG06. Last column
  is the minimum ratio across all 70 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | 108 patches (μs) | A/B | 2304 patches (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 9.574 → 5.441 | 1.760× | 159.901 → 82.943 | 1.928× | 1.248× |
| RTX 2080 Ti | 9.058 → 6.395 | 1.416× | 161.581 → 124.620 | 1.297× | 1.190× |
| RTX 3090 | 6.621 → 4.004 | 1.654× | 100.096 → 55.680 | 1.798× | 1.216× |
| RTX 4060 Ti | 9.327 → 4.807 | 1.940× | 165.600 → 76.690 | 2.159× | 1.008× |
| RTX 4070 Ti | 5.880 → 3.072 | 1.914× | 95.061 → 44.143 | 2.153× | 1.015× |
| RTX 4070 Ti SUPER | 5.566 → 3.123 | 1.782× | 87.750 → 41.081 | 2.136× | 1.147× |
| RTX 4090 | 3.901 → 2.253 | 1.732× | 46.197 → 22.255 | 2.076× | 1.240× |
| RTX 5070 Ti | 4.991 → 2.949 | 1.693× | 79.557 → 39.882 | 1.995× | 1.216× |
| RTX 5090 | 2.730 → 2.256 | 1.210× | 34.084 → 17.695 | 1.926× | 1.105× |

- **Decision.** Each tile handles four adjacent heads at a single position. Its warps reuse one set of sine and cosine values across both Q and K. The original reduction and normalization still run once per head. The generic WFG06 kernel handles other widths or head counts exceeding the Y grid. Explicit cosine FMA after the rounded sine product corrects the SM120 mismatch observed during development. This measures only the incremental gain above WFG06. Checked all three planes for separate and packed projections, including D=64,72,80,96,128 and untimed tail heads and large position IDs.

### AW. BF16 append for all sequences of a paged batch

- Correctness prerequisite discovered while checking AQ. The supported QSA shape W=4, B=3,
  D=256, two KV heads at 5K on 5090 and 5070 Ti leaves sequences 1 and 2 unwritten on
  both rounds. The old attention oracle decodes the cache to form its answer, so it could
  agree even with the missing writes. A separate W=513, B=2 probe was outside the BF16
  execution contract. That combination must keep going through existing validation.
- Law: one warp reads and writes 2 x 256 x 2 bytes each way per KV head. For three
  sequences of 4/3/4 rows the old one-dimensional grid writes only 8 of 22 heads.
  Keep the single-sequence kernel and put the sequence on grid.z as INT8 already does.
- Frozen 2026-12-27: 22 KiB of input and 22 KiB of stores, below 0.06 us of DRAM time on
  3090/5070 Ti/5090 (gpu_facts.json), still one launch and less than one wave. Expect
  1–5 us on a warm device. No speed claim against a kernel doing incomplete work.
- Accept only exact BF16 keys and rounded FP16 values for every live row in both rounds,
  FP64 attention checks and no change to the single-sequence launch. Test
  `ninferno_qwen4_qsa_test ctx5000_T4_B3`, plus all-live and uneven batches.
- **Decision.** Keep. Three sequences passed at W=1, 4 and 8 after the fix on 5070 Ti.
  Check the contents of the appended keys and values against the inputs before trusting
  the attention oracle. The QSA suite also caught a second failure: a partial final pool
  could feed NaNs to PV, even at zero probability. With an unwritten suffix filled with
  0xff, the original sparse route failed both rounds at W=4, B=2. Zero tiles past the
  live end before multiplication. The 5090 memcheck run of this case reported zero
  errors. The timings here do not count correcting missed writes as an optimization.

### AQ. A long BF16 QSA prompt takes two rows' selected keys together
- **Regime.** Qwen4 35B-A3B, BF16 KV, 16 query heads over 2 KV heads, D = 256, sm_80 and up.
  The masked prefill call at W >= 512 rows and N - W/2 >= 24 x 2052 keys, N the envelope's
  maximum. BF16 KV is explicit. Decode, INT8 and FP8 stay as they are.
- **Weight.** Ten calls a chunk. [QSA section 6](qwen4-qsa.md) measured 86 ms a layer over a
  24 Ki-token prompt in chunks of 2048 on an RTX 4070 Ti, against 20.4 ms on INT8's row kernel.
- **Law.** The BF16 tile multiplies every key before it applies the row mask. QK and PV cost
  4 x 16 x 256 x W x (N - W/2) FLOPs. The 86 ms give 57.5 TFLOP/s, 72 % of 60 SMs at
  2.61 GHz and 512 FLOPs a clock. On consumer Blackwell take 4096 FLOPs per 8.5 SM clocks
  ([gap map](gap-map.md)), 170 SMs at 2407 MHz and 70 at 2452 from `gpu_facts.json`.
- **Variant.** One CTA a KV head and two rows. Their 16 query heads fill one MMA. Keep the union
  of at most 2 x 513 four-key blocks in shared memory, apply each row's own mask and causal
  bound and finish in the CTA. Four warps share D, each doing QK, so the worst product count
  is 2.5 x 4104 keys a row. At the cut this is below a quarter of the dense tile's. The K and V
  loads of W = 2048 are 4.30 to 8.61 GB depending on overlap, 2.4 to 4.8 ms at 1792 GB/s,
  4.8 to 9.6 ms at 896 GB/s, before L2 reuse. Allow up to twice the streaming time for
  scattered reads, softmax and one CTA per SM on these boards.
- **Prediction (frozen 2026-12-27).** Masked call in ms at W = 2048, spreads 0.1 and 1.0,
  baseline `be4cf0f8b` to the pair. At 65,536 keys RTX 5090 12–20 to 4–10, RTX 5070 Ti
  30–47 to 9–20. At 131,072 keys RTX 5090 25–40 to 4–10, RTX 5070 Ti 60–94 to 9–20.
  A 16,384-key control stays dense. Expect at least 5 % more prompt tokens/s on a long
  (64–128 Ki-token) Qwen4 35B-A3B BF16 KV prompt, without prefix reuse.
- **Prototype.** ABBA, same build options, both boards,
  `ninferno_qwen4_qsa_test --bench 65536 2048 bf16 0.1 fast 16`, repeat at both spreads and
  the other lengths. Read the masked time. Separately time complete prompts on real weights.
- **Cost.** One BF16 kernel instance, about 76 KiB shared per CTA, no scratch or extra launches.
- **Acceptance / refutation (frozen).** Each long cell saves at least half the lower predicted
  gain, from the slow end of the pair against the fast end of the baseline. Require at least
  5 % higher measured prompt throughput on one such real workload. Reject a repeatable loss
  above 1 % outside the regime. Preserve the FP64 BF16 criterion of `ninferno_qwen4_qsa_test`,
  all masks and cache bytes, and exact-mode bytes. For the changed summation require mean
  KLD against the same exact FP8 reference over the affected positions <= 1.10 times the
  baseline's (decision 194). BF16 KV itself has no exact mode.
- **Method.** RTX cards, Release, CUDA 13.4, ABBA vs `be4cf0f8b`. Each time is the mean
  of two runs per build. CUDA graph with 40 iterations and 128 MiB of writes before
  each timed call. The fixture uses synthetic scores. The serving check uses real weights.
- **A/B.** The matched masked op (including KV append), us, 2048 rows. Use
  `--bench` and read the masked field. The lab used the `--bench-mask` mode from AT
  to skip timing unrelated operations.
  Two adjacent queries need not select the same pools. The higher spread reduces overlap.
  These follow-up cells include the tail guard below.

| Card | 16K / 0.1 control | 64K / 0.1 | 128K / 1.0 |
|---|---:|---:|---:|
| 3090 | 9517.9 → 9497.6 | 39901.6 → 5553.3 | 80784.7 → 8806.6 |
| 5070 Ti | 6648.6 → 6645.8 | 27394.5 → 4341.9 | 55640.0 → 6961.2 |
| 5090 | 3347.5 → 3345.2 | 13694.8 → 1875.2 | 27803.0 → 2943.3 |

The initial comparison guarded the partial pool inside the pair only. At 64K / 1.0 and 128K / 0.1 it
measured 13696 → 2963 and 27797 → 2043 us on 5090, 27316 → 6883 and 55474 → 4754 on 5070 Ti.
The DRAM prediction overstated the cost. Nsight Compute for one 64K / 0.1 pair launch
reported 98.8% L2 hits on both Blackwell boards, 180 registers and 8.33% occupancy.
A different row does not imply a DRAM miss. The sampled score distributions are synthetic.
On a real Qwen4 35B-A3B IQ2 request with 60001 input tokens the 5070 Ti trace contained 60
pair launches. The INT8 default uses a different attention kernel.

**AQ quality replication, frozen 2026-12-27.** The 1,024-target pilot at 100352 tokens
(source, IQ3 on 5090) missed the relative KLD bound: 0.001685 to 0.001937, even as
top-1 moved from 99.41 to 99.90 %. Keep this finding. With the same binaries and
unchanged 1.10 bound, measure the target-weighted mean over the pilot and a further 4096
targets per corpus (source at 98304, wikitext at 65536, pg19 at 120832, zhwiki at 100352).
Report each domain and the holdout separately. No fitting the dispatch to a corpus.

The lab used the perplexity driver's public score call on only the last stride, using
the same input ids for all three builds, fast BF16 versus common exact FP8, top 64,
2048-row prefill, IQ3_XXS on 5090. The regular whole-file PPL includes earlier positions.
The suffix mean KLD moved from 0.001859 to 0.001909 on source, 0.005399 to 0.005432 on
wikitext, 0.009412 to 0.009430 on pg19 and 0.009868 to 0.010344 on zhwiki. The holdout
ratio was 1.022. Including the pilot, the means were 0.006343 → 0.006494 (1.024x). The pg19 top-1 rate fell 95.04% → 94.58%.
The largest p99 change was zhwiki, 0.0992 → 0.1192.

- **Decision.** Keep for review for one sequence, fast BF16 only. The aggregate passed
  but the pilot missed. This changes rounding and has no guarantee of identical tokens.
  Tested against the FP64 oracle at and across the width and length cuts. Preserve the
  contract refusal for multiple wide rows. A 16K control and four-row calls stay dense.

The 3090 flagged software thermal slowdown in one sample at 52 C in the follow-up.
No sampled hardware slowdown. Short greedy responses matched on IQ2 and IQ3
smoke prompts. This does not resolve the distribution shift.

### WL01. Specialize the scalar A16 fallback by codec

- Gap: Family::Scalar, decode and short projections with K off the MMA
  step or a BF16 input off 16-byte alignment (generic_resolve.cpp).
  Compare only where the scalar path is the selected route. This does
  not compete with aligned register MMA, ring or Volta tiles.
- The warp for each output visits ceil(K/32) columns per lane. Each
  visit passes a runtime codec to a 37-way decode. The same choice is
  known on the host. A constant decoder lets the compiler hoist its
  planes and overlap independent reads by unrolling four visits.
  Keep each lane's FMA chain, warp sum and epilogue order. Handle a
  final partial visit independently. Cost: one instance per codec.
- Frozen 2026-12-27. Expect time ratios 0.25–0.65 for direct codecs,
  0.45–0.85 for codebook codecs. Require >=1.05x geometric mean and no
  repeatable loss >2% on eligible calls, bitwise output agreement and
  the public Op oracle. Compare against be4cf0f8b, same compiler and
  SM. CUDA graph ABBA with paired medians, 37 codecs, odd activation
  offset, widths 1–8, Store, residual and both gate functions.
- Result 2026-12-27. GV100, 2080 Ti, 3090, 4070 Ti, 4070 Ti Super,
  4090, 5070 Ti and 5090. Each GPU ran 199 cases twice, each A or B
  the median of ten warm graph replays. A replay has 32 calls below
  one million products (K × N × T), two otherwise. In the 3,184
  comparisons the geometric mean speedup was 2.238x, 1.162x worst
  (1.159x worst individual pair). All final output bytes agreed.
  The IQ formats averaged 1.939x (time ratio 0.516), the rest 2.334x
  (0.428). Isolated Q4 G64, K2816 N2048 T1, 5090, first run:
  28.672 to 8.192 microseconds.
- The 37 formats ran with a one-BF16 offset for K2816 T1 store,
  K2560 T2 residual, K2048 T3 SiLU, K5120 T4 GELU and K768 T8
  squared ReLU. Seven also tested K131 and K4097 at natural alignment.
  The test uses an independent FP64 product and the A16 criterion.
  Synthetic data, repeated addresses, GPU time only. Aligned tile
  performance and selection are unchanged. The sm_89 object grew
  from 243,304 to 991,192 bytes.

### WS03. Sample greedy rows without group tickets

- **Regime.** Greedy multiblock sample, T = 1 to 64, 32K to 524288 BF16 rows, sm70 to sm120a.
  DECISIONS records 0.75 ms of sampling per 64-column pass, with no greedy breakdown.
- **Law.** Up to 32 blocks of 1024 threads each contribute just 32 keys, issue a fence and
  increment the same address. One 1024-thread group can hold every partial key. The 512-byte
  stride still costs one sector per key. A second read and atomic queue disappear.
- **Variant.** Let only group zero of a greedy row fold the partials. No change to partials,
  physical strides or token-count side effects.
- **Prediction (frozen 2026-12-27).** 0.55 to 0.94 of be4cf0f8b time per board and width.
  Exact tokens and counts, >=1.05x per target cell, reject repeatable >2% outside loss.
  Graph ABBA on 4070 Ti then across architectures.

- **GPU A/B.** be4cf0f8b vs the changed kernel. Two CUDA graph ABBA runs per board, eight

### WS02. Merge the sorted sampling groups

- **Regime.** The BF16 sampling and speculative group kernels, T = 1 to 64, sm70 to sm120a.
  DECISIONS records 0.75 ms of sampling per 64-column pass with no group breakdown.
- **Law.** Both stages feed 32 already sorted sublists through a full 2048-key sort, unpacking
  each position with a runtime division. Only 64 keys survive. A tree of 31 pairwise truncated
  merges needs five levels, moving 1984 surviving keys in all, without a division. The 1024
  threads already cap residency at one or two groups per SM (gpu_facts).
- **Variant.** Take mirrored pairs, keep their higher halves and order those by shuffle. Preserve
  the ticket protocol across groups, filters, RNG and columns. No new workspace.
- **Prediction (frozen 2026-12-27).** 0.25 to 0.90 of be4cf0f8b time per board and width for
  K=1,20,40,64, positive temperature. Exact picks and distributions, >=1.05x per target cell,
  reject repeatable >2% outside loss. Graph ABBA on 4070 Ti then across architectures.

- **GPU A/B.** be4cf0f8b vs the changed kernel. Two graph ABBA runs per GPU, four on the
  2080 Ti to recheck a variable greedy control, eight
  identical launches per graph, median of seven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Seeded synthetic logits, no claim
  about end-to-end inference. Checked partial keys against a CPU sort, exact picks, counts,
  distributions where exposed, and counter reset against the old kernels.
- **Observed.** 126/126 target cells reached 1.05x.
  Greedy raw and adjusted inputs cover 32768, 131069, 151936, 202048, 262144 and 524288 tokens,
  one or eight columns, plus 64 columns at 32768. Eight positive-temperature controls per
  board use K=1,20,40,64 on 131069 and 151936 tokens. Keep the one-group route.
  The strongest gains, up to 2.60x at high column counts, exceeded the forecast. The
  model counted the ticket queue but omitted the smaller number of resident groups needed
  to finish useful work. This interpretation has no independent profiler confirmation.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 14 | 4.40 | 3.23 | 1.134 | 1.424 | 1.667 | 1.005 |
| 2080 Ti | 14 | 4.05 | 2.95 | 1.245 | 1.586 | 2.131 | 0.994 |
| 3090 | 14 | 3.13 | 2.14 | 1.223 | 1.576 | 2.210 | 1.000 |
| 4060 Ti | 14 | 2.97 | 1.91 | 1.267 | 1.706 | 2.600 | 1.000 |
| 4070 Ti | 14 | 2.85 | 1.71 | 1.287 | 1.714 | 2.363 | 0.999 |
| 4070 Ti Super | 14 | 2.48 | 1.75 | 1.269 | 1.560 | 2.100 | 0.998 |
| 4090 | 14 | 2.54 | 1.77 | 1.216 | 1.472 | 1.773 | 1.000 |
| 5070 Ti | 14 | 2.51 | 1.61 | 1.435 | 1.695 | 2.301 | 1.000 |
| 5090 | 14 | 2.57 | 1.56 | 1.410 | 1.646 | 1.889 | 0.999 |
- **Observed.** 558/558 target cells reached 1.05x.
  27 ordinary, 31 speculative and four sparse speculative groups per board over 32768 to
  524288 tokens, 1 to 64 columns, K=1,8,20,40,64, including adjusted greedy verification.
  All target cells fall within the forecast. The 2080 Ti greedy control at 262144 tokens
  measured 0.976x and 0.979x, then 0.988x and 1.012x. Retain all runs. The four-run ratio is
  0.988x. Keep the bounded tree at both group levels.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 62 | 43.58 | 18.59 | 1.680 | 2.397 | 3.255 | 0.992 |
| 2080 Ti | 62 | 38.19 | 17.32 | 1.567 | 2.393 | 3.682 | 0.988 |
| 3090 | 62 | 24.90 | 11.21 | 1.592 | 2.196 | 2.599 | 1.000 |
| 4060 Ti | 62 | 21.03 | 10.27 | 1.612 | 2.278 | 2.644 | 1.005 |
| 4070 Ti | 62 | 20.34 | 9.89 | 1.606 | 2.187 | 2.621 | 1.004 |
| 4070 Ti Super | 62 | 19.67 | 9.07 | 1.595 | 2.146 | 2.589 | 1.005 |
| 4090 | 62 | 19.50 | 9.05 | 1.570 | 2.142 | 2.543 | 0.998 |
| 5070 Ti | 62 | 19.60 | 8.28 | 1.551 | 2.417 | 3.428 | 1.002 |
| 5090 | 62 | 17.34 | 7.29 | 1.523 | 2.367 | 3.344 | 1.003 |

### WS04. Cooperate on filtered sampling weights

- **Regime.** Sample and speculative sampling positive-temperature groups, K=20,40,64, T=1 to
  64 on sm70 to sm120a. Within WS02, group time on 4070 Ti grew by over 2 us from K=1 to K=64.
- **Law.** Thread zero computes up to 64 exponentials, three ordered sums and up to 64 scalar
  divisions by the retained mass via a common reciprocal. One prefix sum equals the retained
  mass. Parallelize only independent calculations, skip the full sum when top-p is off and keep
  the prefix additions and draw in order. The extra barriers cost at short widths.
- **Prediction (frozen 2026-12-27).** 0.70 to 0.94 of WS02 time for K=20 to 64 per board,
  unchanged short K and greedy. Same exact and >=1.05x ABBA gate as WS02. Never trade a rounding
  change for speed. No new caller-owned storage.

### WS04a. Compute each retained prefix in its original order

- **Regime and law.** WS04's cooperative exponentials alone missed the gate (1.004x on a
  speculative K=20 cell). On the same group calls, let each of up to 64 lanes accumulate its own
  prefix in original FP32 order, then decide support membership using the previous prefix and
  count the survivors. This replaces the serial filter and normalization and removes divisions
  from the decision path. Costs up to 2080 adds per group, but only 64 dependent adds per lane.
- **Prediction (frozen 2026-12-27).** Same WS04 ABBA gates and exact results. Predict 0.65–0.93
  of WS02 time for K >= 20, parity for shorter lists by retaining the scalar path.

### WS04b. Keep singletons direct and bound the loop body

- **Regime and law.** WS04a cleared 306/306 targets but lost up to 4.7% in short-list controls.
  A second scalar implementation and a fully unrolled 64-key scan add code to all paths. Keep
  one direct singleton calculation. Run a loop of eight additions at a time for larger lists,
  with the same FP32 prefix order and no duplicate serial filter.
- **Prediction (frozen 2026-12-27).** Same WS04 ABBA gates and exact results. Predict 0.65–0.93
  of WS02 time for K >= 20, 0.92–1.02 in short-list controls.

- **GPU A/B.** WS02 (1a992bc2a) vs the changed kernel. Two graph ABBA runs per GPU, four on
  the 4060 Ti for a greedy control. Eight
### WS01. Shortlist within one sampling tile

- **Regime.** BF16 sample and speculative sampling partials, T = 1 to 64 over the 512-row
  multiblock tiles, sm70 to sm120a. DECISIONS records 0.75 ms of sampling in a 64-column pass.
- **Law.** A sample sorts all 512 keys to emit at most 64. The speculative implementation sorts
  eight lists of 64, then serializes up to 64 dependent reads and winner ballots in eight lanes.
  A shared load on sm89 takes 24.132 clocks (isa_facts), before those ballots. The compute and
  communication after each tile's 1 KiB of input dominate.
- **Variant.** Rank pairs of keys by warp shuffle, halve the number of sorted lists three times
  with fixed-width merges and retain only their leading 64. Use tile-local BF16 keys where exact.
- **Prediction (frozen 2026-12-27).** On each board and width, 0.30 to 0.90 of time at K=20,40,64.
  For speculative K below 16 the old ballot loop may win and should remain if so. No scratch ABI
  change. Exact keys, ids and counts, >=1.05x per target cell, reject repeatable >2% outside loss.
  Compare be4cf0f8b and candidate via graph ABBA on 4070 Ti then across architectures.

### WS01a. Keep the survivor in registers

- **Regime and law.** WS01 lost 9% on an adjusted greedy control and 12% on adjusted speculative
  K=1 in its first 4070 Ti run. Writing both children used 14 lists of 64 keys, 7 KiB per
  partial block for FP32 keys, and loaded each survivor again. Retain the even child in registers,
  staging only the odd child, seven lists and the same three barriers. WS02 uses 15 such lists.
- **Prediction (frozen 2026-12-27).** Cut another 3–15% from positive-temperature WS01 and
  WS02 on each board. Same ABBA and gates against be4cf0f8b. This is a refinement of both.

### WS01b. Greedy control on the sampler tile and a short adjusted list

- **Regime and law.** WS01a did not recover the greedy loss. Test the original list merge and
  remove the 5+5 chained 64-bit lane exchanges of the greedy control. Reduce high words and the
  low words of the winners, using the existing lanes_max (shuffles before sm80). Retain the
  shorter ballot-based speculative FP32 path when the cap fits a half-warp.
- **Prediction (frozen 2026-12-27).** Same WS01 gates against be4cf0f8b. Positive temperature
  raw keys at 0.30–0.90 of time. Aim for 0.80–1.02 in greedy controls on sm80+, parity on earlier
  boards. Compare adjusted speculative K=1,8,20 separately.

### WS01c. Compact the greedy tile, specialize only the reduction primitive

- **Regime and law.** WS01b missed the control bound on sm70/75 (up to 13.1%, adjusted), and
  one 4070 Ti Super greedy shape (3.9%, raw). The older ISAs pay for two serial shuffle chains,
  one for each word, rather than a pair of hardware reductions. Use the same 32-bit BF16 keys
  in raw greedy rows. For adjusted scores before sm80 compare both words together and use the
  actual eight warp winners in the final tree, cutting that chain from five to three steps.
- **Prediction (frozen 2026-12-27).** Same WS01 gates against be4cf0f8b. Positive temperature
  raw keys at 0.30–0.90 of time, controls at 0.80–1.02, each board. Compare both ordinary and
  speculative controls separately, including the small adjusted lists.

### WS01d. Adjusted greedy row tie order by ballot

- **Regime and law.** WS01c recovered all raw greedy controls, but adjusted greedy on sm70/75
  still lost up to 10.3%. Count the winner once in each warp by the maximum high word. A pair
  of ballots resolves its tied ids: lower half then upper, lowest lane within each. This order
  follows the partial's two striped loads. Cross-warp ties still use the full key.
- **Prediction (frozen 2026-12-27).** Same WS01 targets and ABBA. Greedy controls 0.80–1.02 of
  baseline, including an additional penalty test. Reject repeatable >2% outside loss.

### WS05. Skip count lookups and draft history on a bias-only row

- **Regime and law.** Adjusted speculative and ordinary BF16 sampling partials, T = 1 to 64.
  For a row applying only logit bias, the old adjustment can read an occurrence count and
  scans up to T−1 draft ids per token despite applying no count-based penalty. WS01 measured
  a substantial fixed cost on these rows. Exit after the bias (including the finite ban) if
  all three count-based penalties are inactive.
- **Prediction (frozen 2026-12-27).** 0.60–0.92 of WS01 time on speculative bias rows with T >= 8,
  0.85–1.02 on ordinary rows. Exact keys, ids, counters and probabilities. 1.05x per target cell,
  no repeatable >2% outside loss. Graph ABBA on sm89 then sm70 to sm120a, actual penalties as a
  control. No workspace change.

### WS01e. Bound history work on adjusted partials

- **Regime and law.** WS01d did not fix adjusted greedy losses on pre-redux architectures. Keep
  the original paired reduction on those devices. A genuine penalty reads the same prefix for
  both stripe tokens, a total of 2C dependent draft loads at prefix length C. Put four draft
  loads in flight together in a loop and include WS05's zero-history branch for bias alone.
- **Prediction (frozen 2026-12-27).** Same WS01 gates against be4cf0f8b. Positive temperature
  0.30–0.90 of time, controls at 0.80–1.02, each board. WS05 is part of this proposal unless
  validated independently. Exact keys, counts, ids and probabilities.

### WS01f. Issue both stripes before computing adjusted scores

- **Regime and law.** WS01e met the Turing controls but missed three Volta penalty cases,
  by up to 9.2%. Each thread reads two BF16 logits with optional FP32 biases and counts.
  Issue both sets of independent reads before computing either score. Count both stripe ids
  in one prefix loop to halve the history reads. Reuse the scalar penalty formula.
- **Prediction (frozen 2026-12-27).** Same WS01 gates against the unchanged partials in WS02.
  Adjusted positive-temperature ordinary and long speculative lists at 0.30–0.90 of time,
  greedy and short adjusted speculative controls at 0.75–1.02. Retain all other WS01 cases.

- **GPU A/B.** WS02 (1a992bc2a) vs the changed partials. Two CUDA graph ABBA runs per board, eight
  identical launches per graph, median of seven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Seeded synthetic logits, no claim
  about end-to-end inference. Checked partial keys against a CPU sort, exact picks, counts,
  distributions where exposed, and counter reset against the old kernels.
- **Observed.** 306/306 target cells reached 1.05x.
  17 ordinary, 16 speculative and one sparse speculative target per board at K=20,40,64.
  Keep the bounded prefix loop. It computes at most 2080 adds for the prefix masses. Its
  4070 Ti single-block controls also matched all 10752 token and count results at K=1 to 64.
  The slowest 4060 Ti greedy control, 131069 tokens, measured 0.973x and 0.969x, then 0.996x
  and 0.997x in the repeats. Include all four. Consumer Blackwell exceeded the speed forecast
  at large K. The ordered one-lane loop cost more there than assumed. The reason is unprofiled.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 34 | 23.58 | 21.20 | 1.059 | 1.184 | 1.493 | 0.990 |
| 2080 Ti | 34 | 21.12 | 19.14 | 1.089 | 1.184 | 1.429 | 0.985 |
| 3090 | 34 | 14.55 | 13.26 | 1.087 | 1.195 | 1.517 | 0.981 |
| 4060 Ti | 34 | 13.59 | 11.82 | 1.065 | 1.152 | 1.410 | 0.984 |
| 4070 Ti | 34 | 11.71 | 9.85 | 1.068 | 1.184 | 1.414 | 0.984 |
| 4070 Ti Super | 34 | 10.81 | 9.93 | 1.083 | 1.189 | 1.417 | 0.980 |
| 4090 | 34 | 11.05 | 9.39 | 1.081 | 1.187 | 1.512 | 0.985 |
| 5070 Ti | 34 | 11.64 | 8.07 | 1.188 | 1.415 | 2.007 | 0.982 |
| 5090 | 34 | 10.94 | 7.70 | 1.184 | 1.442 | 2.011 | 0.984 |
- **Observed.** 513/513 target cells reached 1.05x.
  32 ordinary and 25 speculative targets per board, K=1,8,20,40,64 on 32768 to 524288
  tokens. Greedy rows and adjusted speculative lists of up to 32 are the 19 controls. The latter
  keep the old ballot merge for a whole warp of ranks, a conservative extension beyond the
  half-warp prototype. Raw keys use 32 bits and adjusted keys retain the entire FP32 score.
  The bias bypass (WS05) belongs to this change. It has no separate speed claim. Keep the
  paired load, the original separate shared regions and the bounded tree. The largest gain,
  5.056x on Turing, exceeded the forecast. Replacing the complete serial winner loop matters
  more than estimated without native warp reductions. This explanation is not profiler-verified.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 57 | 31.30 | 15.97 | 1.225 | 2.056 | 3.580 | 0.998 |
| 2080 Ti | 57 | 36.93 | 15.33 | 1.444 | 2.572 | 5.056 | 1.015 |
| 3090 | 57 | 20.73 | 10.57 | 1.263 | 2.099 | 3.787 | 1.021 |
| 4060 Ti | 57 | 30.94 | 14.77 | 1.234 | 1.999 | 3.737 | 1.035 |
| 4070 Ti | 57 | 19.23 | 9.85 | 1.262 | 2.009 | 3.569 | 1.017 |
| 4070 Ti Super | 57 | 17.41 | 9.02 | 1.271 | 2.013 | 3.598 | 1.011 |
| 4090 | 57 | 10.75 | 5.88 | 1.227 | 1.919 | 3.700 | 1.037 |
| 5070 Ti | 57 | 15.32 | 7.38 | 1.255 | 2.084 | 3.882 | 1.054 |
| 5090 | 57 | 8.68 | 4.33 | 1.212 | 2.070 | 4.202 | 1.069 |

### WS06. Omit the token-logprob histogram for sampled-only rows

- **Regime.** Serving logprobs on BF16 rows with no requested alternatives, T=1 to 16,
  sm70 to sm120a. No isolated weight in the gap map. Source in token_logprobs.cuh.
- **Law.** A 1024-thread group clears 4096 bins and issues one match by bin per warp per
  1024 rows even for an empty list. With 262144 tokens that is 8192 warp matches on -1.
- **Variant.** Skip the unused histogram and match when K=0. Keep the online summation order.
- **Prediction (frozen 2026-12-27).** 0.68–0.94 of be4cf0f8b time per board and width for K=0.
  Exact outputs, >=1.05x per target cell, reject repeatable >2% outside loss. Graph ABBA on
  4070 Ti then across architectures.

### WS07. Restrict the last logprob digit to its known token interval

- **Regime.** BF16 serving logprobs K=1 to 20, T=1 to 16 from 32768 to 1048576 tokens.
  Same measurement gap and ABBA gates as WS06. No dispatch by board or model.
- **Law.** The third 12-bit radix digit is entirely an inverted id. The preceding digit fixed
  all but its low 12 bits. Only one aligned 4096-token interval can match the prefix. The old
  pass tests the entire vocabulary, one to 256 times that interval.
- **Prediction (frozen 2026-12-27).** 0.70–0.93 of baseline per positive-K cell by removing
  almost one of four full passes. No workspace change.

### WS08. Rank the final logprob alternatives in parallel

- **Regime.** BF16 serving logprobs with K=20 across the WS07 shapes, sm70 to sm120a.
- **Law.** One thread currently performs up to 190 dependent insertion shifts and reads up to
  20 logits. Every key is unique because it contains the id. Up to 20 lanes can each compute
  their final rank by independent comparisons and write their own id and logprob.
- **Prediction (frozen 2026-12-27).** 0.55–0.94 of WS07 time at K=20, the largest margin at
  32768 rows. Same ABBA and exact gates as WS06. K=0,1,5 controls.

### WS09. Pipeline the logprob input pass

- **Regime.** BF16 serving logprobs as WS06/07, T=1 to 16 and K=0,1,5,20.
- **Law.** The first online pass makes one dependent sum update per 1024 values. One CTA
  serves the whole column. Issue four independent BF16 loads ahead, keeping the online updates
  and histogram in order. For 262144 rows, 64 batches replace 256 loop issues.
- **Prediction (frozen 2026-12-27).** 0.65–0.93 of the best preceding measured version per
  cell, same exact gates and ABBA as WS06. No workspace change.

- **GPU A/B.** be4cf0f8b vs the changed kernel. Two CUDA graph ABBA runs per board, eight
  identical launches per graph, median of seven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Seeded synthetic logits, no claim
  about end-to-end inference. Checked the full output including untouched
  rows against the old kernel, plus ids by a CPU sort and values by an FP64 log-softmax.
- **Observed.** 189/189 target cells reached 1.05x.
  Keep the interval restriction alone. All 189 targets land within the predicted band.
  Per GPU this covers K=1,5,20 at 32768, 131069, 131073, 151936, 202048, 262144 and
  1048576 tokens, T=1 to 16. The same seven K=0 rows are controls.
  Other 4070 Ti trials missed their gates. Skipping histogram work (WS06) gained at most 1.4%
  when only the sampled token was requested. Parallel output ranks (WS08) gained at most 4.2%
  at K=20. The compiler-only unroll (WS09) gained at most 4%. None ships in this change.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 21 | 297.41 | 247.01 | 1.140 | 1.214 | 1.308 | 1.023 |
| 2080 Ti | 21 | 217.75 | 182.79 | 1.149 | 1.202 | 1.274 | 1.017 |
| 3090 | 21 | 223.19 | 185.69 | 1.125 | 1.213 | 1.279 | 1.000 |
| 4060 Ti | 21 | 160.96 | 133.23 | 1.125 | 1.216 | 1.283 | 0.999 |
| 4070 Ti | 21 | 164.19 | 135.85 | 1.125 | 1.219 | 1.302 | 0.997 |
| 4070 Ti Super | 21 | 167.90 | 138.56 | 1.121 | 1.222 | 1.287 | 1.000 |
| 4090 | 21 | 164.12 | 135.29 | 1.124 | 1.221 | 1.286 | 1.000 |
| 5070 Ti | 21 | 159.06 | 133.38 | 1.084 | 1.199 | 1.260 | 1.000 |
| 5090 | 21 | 160.78 | 134.84 | 1.080 | 1.200 | 1.266 | 0.998 |
### WS09a. Stage four logit loads before ordered updates

- **Regime and law.** WS09's compiler-only unroll gained at most 4% on the 4070 Ti. Explicitly
  separate four coalesced BF16 loads from the dependent sum and atomic histogram. A 262144-row
  column then has 64 groups of independent loads before the original ordered updates.
- **Prediction (frozen 2026-12-27).** Same WS09 regime and gates. 0.60–0.91 of WS07 time for
  K=0, 0.75–0.95 for K>0 at all widths.

### WS10. Pipeline logprob radix and shortlist reads

- **Regime and law.** WS07 positive K. One full pass for the second radix digit and another
  for the final candidate list, 256 dependent loops each at 262144 rows. Neither pass updates
  the online sum. Stage four keys at once before the match and atomic count, then retain key
  ordering at output. The limited third pass is at most four iterations.
- **Prediction (frozen 2026-12-27).** 0.65–0.91 of the best WS07/09 time per board and width for
  K=1,5,20. K=0 is a control. Same graph ABBA and exact requirements as WS06.

### WS10a. Count directly in id order for the final lookups

- **Regime and law.** WS09a helped sampled-only rows by 1.30–1.63x, WS10 helped long
  positive-K rows by 1.18–1.28x and only 1.01x at 32768 tokens on a 4070 Ti. The last
  4096-bin histogram is over ids, so each bin can hold at most one token. Read four consecutive
  ids per thread in increasing order and scan their match counts directly. Drop the histogram
  clear and all atomics for that digit. Couple it to the explicit four-key staging from WS09a
  and WS10 as one optimization of the logprob scans.
- **Prediction (frozen 2026-12-27).** Same WS07 ABBA and exact requirements. 0.60–0.90 of
  WS07 time for K=0, 0.70–0.94 for K=1,5,20, including 32768 rows.

### WS10b. Match only participating histogram lanes

- **Regime and law.** Alternative to WS10a, same explicit staging and gate. Among 32 lanes,
  unmatched logits need neither a histogram group nor an atomic. Ballot the active lanes
  first, then match equal bins only among participants. Predict 0.60–0.90 of WS07 time for
  K=0, 0.70–0.94 for K=1,5,20, including 32768 rows (frozen 2026-12-27).

### WS10c. Count the dense first digit without matching every distinct bin

- **Regime and law.** WS10a and WS10b still missed the 32768-token cells (1.01 to 1.03x).
  For the first digit most logits have different bins. A match for every group competes with
  direct shared atomics. Compare four staged loads plus one direct histogram update per token
  against a single common-bin shortcut (one atomic only when a whole warp agrees). Keep the
  ordered LSE and WS07's id bound. Test both direct and scanned id counts for the last digit.
- **Prediction (frozen 2026-12-27).** Same WS07 ABBA and exact requirements. 0.60–0.90 of
  WS07 time for K=0, 0.65–0.93 for K=1,5,20, including 32768 rows. Check repeated-bin inputs
  separately and reject a consistent >2% loss.

### WS10d. Share a bounded BF16 read loop across logprob passes

- **Regime and law.** On a 4070 Ti, WS10c's direct first-digit counter and four loaded keys
  improved positive K by 1.46–2.11x and K=0 by 1.32–1.63x. Retain WS07's interval. Issue four
  stripes of coalesced BF16 reads before each pass consumes them in original order. Compare
  one common loop with direct high-digit updates against a whole-warp equal-bin shortcut.
  Include a flat row and a one-CTA-sized tail so contention and short-loop costs are visible.
- **Prediction (frozen 2026-12-27).** Same exact and ABBA gates against WS07. 0.45–0.87 of
  WS07 time for rows >=32768. At smaller sizes reject a consistent >2% loss.

### WS10e. Separate the tail and collapse equal-bin updates

- **Regime and law.** WS10d missed flat positive-K controls on sm70/75 (0.906–0.952x)
  where dense updates contended for a single histogram bin. Collapse an entire equal-bin warp
  to one atomic. A 1025-row sampled-only control also lost up to 5%. Feed fewer than four
  stripes directly into the original consume order instead of staging and padding four.
- **Prediction (frozen 2026-12-27).** Same WS10d gates against WS07. 0.48–0.90 of time per
  target, parity on small controls. One generic path, no board names or workspace changes.

### WS10f. Finish sampled-only requests in the LSE reduction

- **Regime and law.** WS10e recovered flat distributions. On a 1025-row control asking for no
  alternatives it still cost 3 to 8% on some GPUs. Skip the unused histogram initialization,
  write the sampled token from the lane that just computed the LSE, and stop there when K=0.
  This removes three block barriers and 4096 shared writes in a sampled-only row.
- **Prediction (frozen 2026-12-27).** Same WS10d ABBA gates against WS07. 0.40–0.90 of time per
  target, parity or faster on small controls. Keep the same FP32 reduction order and exact bytes.

- **GPU A/B.** WS07 (2579317c3) vs the changed kernel. Two CUDA graph ABBA runs per board, eight
  identical launches per graph, median of seven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Seeded synthetic logits, no claim
  about end-to-end inference. Checked the full output including untouched
  entries against the old kernel, plus ids by a CPU sort and values by an FP64 log-softmax.
- **Observed.** 288/288 target cells reached 1.05x.
  Keep the shared four-stripe loop, uniform high-digit shortcut and sampled-only exit.
  The 32 targets per board cover 32768 to 1048576 tokens, T=1 to 16, K=0,1,5,20, including
  repeated bins, near-flat values and padded tails. Controls at 1025 and 8201 rows reached
  1.015x or better. The fastest targets slightly exceeded the 2.50x forecast. Another 160
  untimed cases per trial cover small rows, odd tails, mixed K and signed zeros.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 32 | 192.91 | 133.73 | 1.260 | 1.461 | 2.009 | 1.025 |
| 2080 Ti | 32 | 146.85 | 98.28 | 1.275 | 1.539 | 2.109 | 1.015 |
| 3090 | 32 | 147.92 | 90.51 | 1.415 | 1.648 | 2.297 | 1.038 |
| 4060 Ti | 32 | 108.58 | 65.23 | 1.425 | 1.640 | 2.314 | 1.038 |
| 4070 Ti | 32 | 110.39 | 65.58 | 1.438 | 1.648 | 2.335 | 1.042 |
| 4070 Ti Super | 32 | 114.10 | 66.89 | 1.423 | 1.669 | 2.323 | 1.037 |
| 4090 | 32 | 112.41 | 66.68 | 1.441 | 1.658 | 2.344 | 1.044 |
| 5070 Ti | 32 | 111.56 | 63.63 | 1.502 | 1.990 | 2.525 | 1.019 |
| 5090 | 32 | 113.79 | 63.77 | 1.525 | 2.001 | 2.510 | 1.017 |

### WS14. Bypass scoring when a speculative row cannot choose

- **Regime and law.** speculative_prepare_draft_columns, one warp per row. Whole chains
  and rows without room cannot place a side token. Yet the kernel computes powf and shares
  for every draft before it avoids the choice loop. Skip tree construction altogether.
  Existing output fallback already chooses the clipped chain and preserves padding.
- **Prediction (frozen 2026-12-27).** 0.06–0.65 of be4cf0f8b time for whole or zero-room
  rows with K=4 to 15 and ranks 2 to 16. Exact nine outputs. Graph ABBA on 4070 Ti then all
  architectures, >=1.05x per target cell, no consistent >2% outside loss.

### WS15. Find the first copied draft disagreement with a warp ballot

- **Regime and law.** A copied chain may share its first 15 draft tokens. Replace a uniform
  loop with one candidate per lane and locate the first mismatch by its lowest set bit.
  No lookup on rows with zero copy extent. Test copies with short and long common prefixes.
- **Prediction (frozen 2026-12-27).** 0.70–0.94 of WS14 time for >=4 common places, 0.96–1.02
  elsewhere. Same correctness and ABBA gates.

### WS16. Stage the drafter's independent shares in parallel

- **Regime and law.** K=4 to 15, one row per CTA. Before scoring a tree a warp can compute
  the shares of any draft independently. Assign a warp to each place. Store the power-weighted
  normalized shares, token and matched rank once. Warp zero still computes chain probabilities
  and selections in their original order, sharing that work across the two trees.
- **Prediction (frozen 2026-12-27).** 0.45–0.87 of the best WS14/WS15 time on rows with >=4
  actual drafts, no consistent >2% loss at smaller extents or bypasses. Same ABBA and exact
  gates. No new workspace, other kernel launch or model-specific parameter.

### WS16a. Keep the existing copy fork and increase the timing batch

- **Regime and law.** WS15 improved the 4070 Ti by 1.00–1.04x and is discarded. WS14 and
  WS16 reached 2.65–7.17x and 1.14–1.53x respectively. One short control in each fell to
  0.947x or 0.958x. Retain the original serial copy-fork test. Time 64 graph launches per
  sample to resolve the shortest calls.
- **Prediction (frozen 2026-12-27).** Same WS14 and WS16 exact and ABBA gates. 0.06–0.65
  of be4cf0f8b time for WS14, then 0.45–0.90 of WS14 time for WS16.

### WS14b. Bypass a single guaranteed draft

- **Regime and law.** WS14 missed one short choose control (0.952x 4070 Ti). Without copies
  and with room for one token, the first own draft always wins. Its chance bounds every
  other choice and breaks equal chances first. With zero chance or zero extent, the existing
  chain fallback still applies. Also move the bypass before the fork and copy work.
- **Prediction (frozen 2026-12-27).** Same WS14 gates, now also 0.30–0.80 of original time for
  one available column without a copy. Preserve the copy path even for a single free column.

### WS16b. Reserve parallel normalizations for rows needing choices

- **Regime and law.** WS16a cost 3–5% on zero-room controls. Let extra warps exit before
  synchronization on bypass rows. For ordinary rows still write each place's shares once.
- **Prediction (frozen 2026-12-27).** Same WS16 gates against WS14b. 0.45–0.90 on targets.

### WS16c. Measure parallel normalization before adding the bypass

- **Regime and law.** WS14b fixed the short row, but two other short controls lost 2.5–2.7%.
  WS16b with WS14b passed all 30 choice targets and all bypass controls on the 4070 Ti.
  Test normalization on its own first. Whole rows and zero-room rows still perform their
  original choice construction, so skipping it can be timed incrementally against parallel
  normalization. Include extra one-column cases both with and without a competing copy.
- **Prediction (frozen 2026-12-27).** Same exact gates. WS16c against be4cf0f8b 0.45–0.90
  for K>=4. WS14c against WS16c 0.10–0.75 for whole, empty and guaranteed drafts. WS17
  against WS14c 0.65–0.95 for positive choices on sm80+. No consistent >2% outside loss.

### WS16d. Use a single preparation stage for speculative draft choices

- **Regime and law.** Changing the stack order left small losses on the 4070 Ti. Applying
  WS16c alone cost 2.9% at K=1,T=2. WS14c after it cost 2.8% at K=4,T=5. Measure and ship
  one stage that computes only the shares a row may need, comparing directly to be4cf0f8b.
  Include whole and zero-room rows, a guaranteed draft, copied single choices, repeated
  choices, zero shares and copies with first, last or no disagreement.
- **Prediction (frozen 2026-12-27).** Same exact gates. WS16d against be4cf0f8b 0.08–0.91
  for K>=4 and for bypass rows. WS17 against WS16d 0.65–0.95 for positive choices on sm80+.
  K=2 and K=3 are controls. No consistent >2% outside loss.

- **GPU A/B.** be4cf0f8b vs the changed kernel. Two CUDA graph ABBA runs per board, 64
  identical launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Synthetic choices and copies. All
  nine outputs compared byte-for-byte against the original kernel. Whole chains and empty
  rows also checked on the CPU. Another 180 untimed mixed-row cases per trial covered every
  draft count from 1 to 15 and ranks 2,5,8,16. These are isolated kernel timings.
- **Observed.** 387/387 target cells reached 1.05x.
  Keep a single preparation stage. The 43 targets per board include whole chains, empty
  rows, copied and independent choices, tied and zero shares, a single guaranteed draft and
  a single competing copy. B=1 to 64 and T=2 to 32. The K=2 copy control on the two Blackwell
  boards slowed slightly (0.981–0.982x, one 0.9798x repeat). K=3 improved on all boards.
  The combined version stayed within the forecast.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 43 | 12.46 | 9.39 | 1.122 | 1.294 | 8.336 | 1.014 |
| 2080 Ti | 43 | 9.59 | 6.96 | 1.137 | 1.322 | 7.484 | 1.033 |
| 3090 | 43 | 9.53 | 6.78 | 1.117 | 1.324 | 7.706 | 1.012 |
| 4060 Ti | 43 | 6.99 | 4.94 | 1.122 | 1.331 | 7.448 | 1.015 |
| 4070 Ti | 43 | 7.09 | 4.99 | 1.127 | 1.332 | 7.583 | 1.015 |
| 4070 Ti Super | 43 | 7.06 | 5.08 | 1.126 | 1.335 | 7.477 | 1.013 |
| 4090 | 43 | 7.20 | 5.12 | 1.130 | 1.335 | 7.159 | 1.015 |
| 5070 Ti | 43 | 7.64 | 5.63 | 1.125 | 1.279 | 7.676 | 0.981 |
| 5090 | 43 | 7.74 | 5.75 | 1.118 | 1.279 | 7.585 | 0.982 |

### WS17. Reduce a positive chance and the winning rank in hardware

- **Regime and law.** Draft column selection on sm80+. A positive finite FP32 has the same
  order as its unsigned bits. Replace the two five-shuffle reductions per winning choice
  with native integer warp maximum and minimum. Retain the same sequential accumulation,
  tie order and the original shuffle paths on sm70/75.
- **Prediction (frozen 2026-12-27).** 0.65–0.95 of WS16b time for positive rows selecting
  >=4 columns. Same exact and ABBA gates against the strongest draft baseline.

- **GPU A/B.** WS16d vs the changed kernel. Two CUDA graph ABBA runs per board, 64
  identical launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Synthetic choices and copies. All
  nine outputs compared byte-for-byte against the original kernel. Whole chains and empty
  rows also checked on the CPU. Another 180 untimed mixed-row cases per trial covered every
  draft count from 1 to 15 and ranks 2,5,8,16. These are isolated kernel timings.
- **Observed.** 175/175 target cells reached 1.05x.
  Only sm80+ selects the native reductions. On each of seven such GPUs, the 25 targets are
  positive-choice rows with 4 to 15 drafts and T=5 to 32. The other 20 cases per GPU,
  including zero shares, short rows and bypasses, are controls. On the two older boards
  all 45 cells per GPU retained the original shuffles. List them as fallback controls only.
  All target ratios stayed within the forecast.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 0 | – | – | – | – | – | 0.998 |
| 2080 Ti | 0 | – | – | – | – | – | 0.996 |
| 3090 | 25 | 9.34 | 7.39 | 1.174 | 1.243 | 1.283 | 1.069 |
| 4060 Ti | 25 | 6.80 | 5.38 | 1.176 | 1.238 | 1.281 | 1.066 |
| 4070 Ti | 25 | 6.97 | 5.44 | 1.176 | 1.240 | 1.285 | 1.064 |
| 4070 Ti Super | 25 | 6.88 | 5.44 | 1.175 | 1.239 | 1.277 | 1.061 |
| 4090 | 25 | 6.99 | 5.55 | 1.174 | 1.236 | 1.275 | 1.058 |
| 5070 Ti | 25 | 7.91 | 6.39 | 1.149 | 1.207 | 1.252 | 1.041 |
| 5090 | 25 | 7.91 | 6.40 | 1.151 | 1.206 | 1.252 | 1.044 |

### WS23. Match group launches to the pairwise merge

- **Regime and law.** Sample and speculative group finalizers after WS02 and WS04b. The
  pairwise merge of 32 descending lists uses 16 warps at its widest point. The current CTA
  still schedules 32 warps for a 2048-element block sort. Launch 512 threads instead of 1024
  except when ordinary greedy sampling needs more than 512 partials in its single group
  (WS03). Keep logical list counts, workspace, ticket order and launch bounds unchanged.
- **Prediction (frozen 2026-12-27).** 0.40–0.90 of WS04b time for grids of at least 64 CTAs
  over 32768 to 262144 tokens, near parity to 0.90 at smaller grids. Exact picks, support,
  accepted outputs and counters, no consistent >2% outside loss. Graph ABBA on 4070 Ti then
  all boards. Test the combined WS03 greedy path including 262145 and 524288 tokens.

### WS23a. Require enough CTAs to benefit from the smaller launch

- **Regime and law.** WS23 lost on the 5090 at 262144 tokens and T=1 (greedy 0.877x).
  The grid had only 16 blocks and no occupancy pressure. At 64 to 160 blocks, large GPUs
  often gained less than 5%. At 256 or more blocks all measured positive-K grids passed.
  Apply the smaller launch only above that crossover on all architectures. Keep 1024
  threads for ordinary rows with more than 512 partials. The WS03 greedy single-group path
  never merges lists. Measure it as a control, including its unchanged 524288-token limit.
- **Prediction (frozen 2026-12-27).** Same WS23 gates. 0.40–0.91 on active 256+ CTA merge
  grids, parity outside. Add 4, 8, 13 and 16 groups, including the exact grid floor, to
  check the revised crossover. Compare against the combined WS03 and WS04b baseline.

### WS23b. Resolve the shortest greedy control

- **Regime and law.** WS23a leaves the 32768-token, one-request greedy control at the
  original 1024 threads. On the 4060 Ti, its first two trials nevertheless gave 0.929x
  and 0.963x (1.408 to 1.524 us). A single event timing quantum across eight launches
  is comparable to the gap. Recheck ordinary greedy controls with longer graphs and a
  warm-up while retaining both original measurements.
- **Prediction (frozen 2026-12-27).** Same compiled kernels and geometry. 128 launches per
  graph, eleven event samples. The unchanged calls should be at parity within 2%.

### WS23c. Limit the smaller grid to speculative finalization

- **Regime and law.** WS23a missed eight ordinary positive targets on GV100 and lost
  8.8% in its 131069-token, 32-column greedy call. Drop the ordinary dispatch change.
  Speculative regular and sparse calls reached the target on all boards in WS23a. Measure
  independent scratch and counters for B=1 to 8, T=4 to 16. Include shorter active extents
  and raw greedy, where the launched grid can be much wider than the useful work.
- **Prediction (frozen 2026-12-27).** Same WS23 gates against WS04b alone. 0.40–0.95 of
  original time for full speculative merge grids >=256 CTAs. No consistent >2% outside loss.
  Exact distributions, reset counters, lengths, picks and accepted tokens for every row.

### WS23d. Schedule the active prefix before padded speculative columns

- **Regime and law.** WS23c reached >=1.05x in all 540 full-grid targets, but shortened
  extents on a 256-block launch lost up to 10.2% on Ada. A request-major launch can put
  many padding CTAs before useful work in later requests. Schedule columns across all
  requests first, keeping the group index contiguous. Also check a conservative 512-CTA
  floor separately. Add empty, alternating and short extents around both grid boundaries.
- **Prediction (frozen 2026-12-27).** Same WS23c gates against WS04b, including 0.40–0.95
  for full grids in the selected regime and no consistent >2% outside loss.

- **GPU A/B.** WS04b (62ff72748) vs the changed kernel. Two CUDA graph ABBA runs per board, eight
  identical launches per graph, median of seven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Timed speculative finalizers only, with
  synthetic sorted partial lists and distinct 256-byte-aligned workspaces per request.
  Checked the entire scratch buffer, counters and accepted outputs against the original.
- **Observed.** 990/990 target cells reached 1.05x.
  Keep WS23d, including the transposed launch only on grids of 256+ CTAs. All targets
  passed. The slowest time ratio was 0.951. The 66 ordinary and 44 sparse targets per GPU
  span B=1 to 8, T=4 to 16, 131069 to 262144 tokens, adjusted greedy or K=1,20,32,40,64
  (sparse through 32). The 192 controls cover small grids, unadjusted greedy, short,
  empty and mixed prefixes. No extra launches or workspace.
  The longer WS23b check recovered the unchanged 4060 Ti ordinary control to 0.999x
  or better, and confirmed the 131069-token GV100 ordinary greedy loss (0.898x).
  All ordinary sampling launch changes were dropped. The separate 512-CTA floor retained
  fewer winning cases, so the column-first launch remained the candidate.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 110 | 45.71 | 33.14 | 1.153 | 1.410 | 1.836 | 0.993 |
| 2080 Ti | 110 | 41.93 | 27.83 | 1.246 | 1.530 | 1.808 | 0.996 |
| 3090 | 110 | 34.00 | 24.92 | 1.223 | 1.450 | 1.810 | 0.982 |
| 4060 Ti | 110 | 53.50 | 31.02 | 1.459 | 1.691 | 1.871 | 0.993 |
| 4070 Ti | 110 | 32.87 | 21.03 | 1.252 | 1.575 | 1.836 | 0.993 |
| 4070 Ti Super | 110 | 30.73 | 20.30 | 1.321 | 1.565 | 1.830 | 0.993 |
| 4090 | 110 | 19.62 | 14.60 | 1.113 | 1.416 | 1.750 | 0.982 |
| 5070 Ti | 110 | 22.73 | 15.09 | 1.205 | 1.550 | 1.857 | 0.992 |
| 5090 | 110 | 14.26 | 10.77 | 1.052 | 1.322 | 1.712 | 0.997 |

### WS24. Drop empty levels from the final sampling merge

- **Regime and law.** After all group tickets arrive one CTA combines up to 32 lists.
  For 131069 tokens there are eight lists, for 202048 there are thirteen. The original
  full 32-list tree performs five levels regardless. Round active lists up to a power of
  two. Skip levels that would only merge with zero padding.
- **Prediction (frozen 2026-12-27).** 0.55–0.94 of the strongest WS23 time on positive
  supports with <=16 groups, subject to diminishing returns at large column counts. Same
  exact and ABBA gates. Cover odd tails, one group, greedy and the full 32-group limit.

### WS24a. Specialize only the final merge levels

- **Regime and law.** WS24's dynamic list count lost up to 7.3% on large controls and
  barely changed 13- or 16-group targets. Keep the first stage unchanged. At the final
  merge only, select a compile-time bound of 2, 8, 16 or 32 lists to avoid dynamic checks
  inside the tree. Retain the same sorted-list and scratch ABI for the other operators.
- **Prediction (frozen 2026-12-27).** Same WS24 gates. 0.60–0.94 for <=16 groups, no
  consistent >2% outside loss.

### WS25. Merge only the required half-warp lists

- **Regime and law.** WS23 group kernels, positive K=1 to 32. The 64-key merge loads at
  most 32 useful entries per list but still shuffles two registers per lane, storing and
  rereading 32 padded values at every level. Compare one 32-key list with the reverse
  of its sibling, then use a single descending 32-entry shuffle network. Keep the full
  64-key merge above K=32, and preserve the existing partial-tile and workspace layout.
- **Prediction (frozen 2026-12-27).** Same exact gates. 0.45–0.92 of the strongest WS23/24
  time at K=1 to 32 across ordinary, speculative and sparse groups, including large grids.
  No consistent >2% outside loss.

### WS25a. Recheck narrow lists across both launch geometries

- **Regime and law.** WS24a missed 1.05x in twelve of sixty 4070 Ti positive cells and is
  deferred. The WS25 half-list network reached 1.20–1.70x over 72 cells in the original
  WS23 geometry. Compare it to WS23a including the restored large CTAs on short grids.
- **Prediction (frozen 2026-12-27).** Same WS25 gates. 0.45–0.92 at K=1,8,20,32, including
  ordinary, speculative and sparse sampling. Keep the 64-key network as a control.

### WS25b. Preserve the full-width shuffle order

- **Regime and law.** WS25 in the initial geometry missed 21 narrow-list cells on the two
  Blackwell cards and wide controls slowed to 0.961x. Keep the original relative ordering of
  both shuffles in the full-width path, which also serves partial tiles. Recheck against the
  WS23d geometry on group finalizers. If the narrow layout still costs time on sm120, retain
  the original network for that generation and verify unchanged code there.
- **Prediction (frozen 2026-12-27).** Same WS25 gates. 0.45–0.93 for positive K=1,8,20,32
  on the enabled path. Exact distribution, picks and support, no consistent >2% outside loss.

### WS25c. Keep the 64-key path on Blackwell

- **Regime and law.** WS25b reduced two-key work on sm89. On sm120 it reached only
  1.012–1.047x in several speculative cells and wide-list controls fell to 0.938x. The
  architecture gate below sm120 removes the extra branch on both tested Blackwell boards.
  The original full list also remains the default for the separate partial tile sorter.
- **Prediction (frozen 2026-12-27).** Same WS25 gates. 0.45–0.93 of baseline at K=1,8,20,32
  on sm70 to sm89. Verify the unchanged sm120 route and all wide-list controls.

### WS25d. Enter the full-width path first

- **Regime and law.** WS25c reached 1.123–1.640x in all 616 narrow tests. Seven wide
  ordinary controls on Turing fell to 0.975–0.979x. The keyed order is a CTA-uniform
  runtime choice. Put the existing full-width path first to reduce potential overhead
  on the wider lists while retaining the same shared-memory and register contract.
- **Prediction (frozen 2026-12-27).** Same WS25 gates. 0.45–0.93 on active narrow lists,
  no consistent >2% loss at K=40 or K=64. Start by rechecking both Turing and Blackwell.

### WS25e. Keep the wide ordinary network before Ampere

- **Regime and law.** Changing branch order in WS25d reduced Turing's minimum to 0.968x.
  Keep the original ordinary layout below sm80. Speculative narrow lists still reached
  1.123x or better on both older architectures. Exclude all Blackwell builds pending a
  separate measurement for that generation.
- **Prediction (frozen 2026-12-27).** Same WS25 gates against WS23d with WS03. 0.45–0.93
  of baseline for ordinary narrow lists on Ampere/Ada and speculative narrow lists before
  Blackwell. Verify the unchanged layouts and the wider supports as controls.

- **GPU A/B.** WS23d with WS03 vs the changed kernel. CUDA graph ABBA twice per board, eight
  identical launches per graph, median of seven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Seeded synthetic logits, no claim
  about end-to-end inference. Checked partial keys against a CPU sort, exact picks, counts,
  distributions where exposed, and counter reset against the old kernels.
- **Observed.** 512/512 target cells reached 1.05x.
  Each active board covers 28 ordinary speculative and eight sparse speculative cells,
  K=1,8,20,32. Five Ampere/Ada boards also cover 52 ordinary sampling cells each.
  Vocabularies span 32768–524288 including odd sizes, 1–64 columns, with raw and adjusted
  inputs. The 838 controls include every Blackwell call, all ordinary pre-Ampere fast
  paths, wider supports and greedy modes. The first pair of runs gave 0.972–0.979x on
  three greedy controls under 1.9 us. Include all four runs for 4070 Ti Super and 5090.
  One unchanged 5090 greedy call at 262144 tokens still averaged 1.502 to 1.535 us
  (0.979x, individual ratios 0.949–0.996). A separate CUDA 13.2 sm120a build gave
  byte-identical ordinary finalizer text sections (44288 bytes) for both variants.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 36 | 25.10 | 19.57 | 1.120 | 1.304 | 1.494 | 0.992 |
| 2080 Ti | 36 | 22.61 | 17.71 | 1.163 | 1.274 | 1.437 | 0.992 |
| 3090 | 88 | 13.60 | 10.29 | 1.196 | 1.407 | 1.640 | 0.986 |
| 4060 Ti | 88 | 16.04 | 10.75 | 1.189 | 1.412 | 1.637 | 0.990 |
| 4070 Ti | 88 | 11.69 | 8.61 | 1.196 | 1.402 | 1.626 | 0.991 |
| 4070 Ti Super | 88 | 11.02 | 8.05 | 1.182 | 1.390 | 1.634 | 0.989 |
| 4090 | 88 | 8.76 | 6.71 | 1.180 | 1.374 | 1.593 | 0.986 |
| 5070 Ti | 0 | – | – | – | – | – | 0.987 |
| 5090 | 0 | – | – | – | – | – | 0.979 |
### WS26. Hold draft chances in registers during repeated selection

- **Regime and law.** WS17 scans all places x (ranks+1) positive-FP32 chances for every
  selected column. On a 15-draft, 16-rank row with room for 31 tokens a warp can load
  7905 chances through shared memory. Stripe at most 32, 64, 128 or 256 values across
  one warp. Load them once and clear the winner in that lane's registers. Keep the
  shared scan above 256 values. Compare chance first and flattened position second.
- **Prediction (frozen 2026-12-27).** Against WS17, 0.55–0.91 of baseline in non-empty
  selection with room >=4, at least four draft places and 1–256 values per tree, including
  early and late conflicts. Require exact tokens, side positions, RoPE, lengths and copy
  metadata, >=1.05x per target cell, no consistent >2% outside loss. Check whole and empty
  rows, identical copies, ties, zeros, small budgets and larger copy trees as controls.

### WS26a/WS27b. Check both draft-column stages independently

- **Regime and law.** WS26 reached 1.060–1.558x on the 4070 Ti. One empty control
  measured 0.979x. WS27a over WS26 reached 1.048–1.203x but missed 1.05x on a two-rank
  late fork. Repeat independently at larger batch, rank and tree widths. Longer capture
  and an explicit device check of every admissible quotient address the control and
  rounding questions.
- **Prediction (frozen 2026-12-27).** Same WS26 gates. For WS27b use the same gates
  as WS27a with >=8 ranks. Verify all 4864 index/slot pairs with device arithmetic.

### WS26b. Keep bypasses independent of the stripe choice

- **Regime and law.** WS26a missed a Turing four-draft tie at 1.0499x and one
  4060 Ti empty row fell to 0.978x. Return from whole or empty rows before any
  normalization and scheduling state. Use the same output mapping on both paths.
  At one or two stripes, no inner-loop bound test is needed after the preload.
- **Prediction (frozen 2026-12-27).** Same WS26 gates, including the original four-place
  target floor. Keep the two original comparisons for context.

- **GPU A/B.** WS17 vs the changed kernel. Two CUDA graph ABBA runs per board, 64
  identical launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Synthetic choices and copies. All
  nine outputs compared byte-for-byte against the original kernel. Whole chains and empty
  rows also checked on the CPU. Another 180 untimed mixed-row cases per trial covered every
  draft count from 1 to 15 and ranks 2,5,8,16. These are isolated kernel timings.
- **Observed.** 378/378 target cells reached 1.05x.
  The 42 targets per GPU cover 4–15 places, 2–16 choices, 4–31 slots available and
  B=1 to 64. Cover ties and early/late conflicts. Check 51 controls per GPU including
  long copy trees beyond 256 values, zeros, whole and empty rows and budget one.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 42 | 16.93 | 14.69 | 1.068 | 1.173 | 1.374 | 0.992 |
| 2080 Ti | 42 | 12.39 | 11.01 | 1.051 | 1.163 | 1.346 | 0.995 |
| 3090 | 42 | 9.36 | 8.17 | 1.063 | 1.220 | 1.555 | 0.995 |
| 4060 Ti | 42 | 6.78 | 5.88 | 1.060 | 1.216 | 1.554 | 0.995 |
| 4070 Ti | 42 | 6.86 | 6.00 | 1.060 | 1.217 | 1.555 | 0.996 |
| 4070 Ti Super | 42 | 6.91 | 6.14 | 1.060 | 1.218 | 1.549 | 0.995 |
| 4090 | 42 | 6.97 | 6.11 | 1.057 | 1.213 | 1.548 | 0.995 |
| 5070 Ti | 42 | 8.03 | 6.47 | 1.106 | 1.323 | 1.704 | 1.028 |
| 5090 | 42 | 8.03 | 6.56 | 1.103 | 1.317 | 1.697 | 1.024 |

### WS27. Decode the winning place without a variable division

- **Regime and law.** Every selected chance uses a variable division and remainder to
  recover its place and side. The flattened index is below 32*17 and slots <= 17.
  Multiply by ceil(65536 / slots) once per winner and shift by 16. The upward error is
  less than 544/65536 < 1/17, so this gives the exact quotient for the operator's domain.
- **Prediction (frozen 2026-12-27).** Against WS26, 0.82–0.95 of baseline for non-empty
  trees with >=7 columns available. Keep WS26 gates, test all valid slot/index pairs.

### WS27a. Use a midpoint for the flattened index

- **Regime and law.** WS27 reached 1.030–1.242x on 4070 Ti but the integer reciprocal
  cost whole and empty rows 3.6%. At most 544 chances, 2–17 slots and an integral index
  give (index + 0.5) / slots a margin of at least 1/34 from the next integral boundary.
  The margin exceeds two FP32 ulps by over three orders of magnitude. Truncating this
  quotient from fast division therefore recovers the exact place.
- **Prediction (frozen 2026-12-27).** Same WS27 gates over >=7-column conflicts and
  draft-only trees. Keep identical-copy cases as controls after three WS27 misses.

### WS27c. Limit the midpoint quotient to Ampere and Ada

- **Regime and law.** WS27b reached 1.053–1.203x across five Ampere and Ada boards. Both
  Blackwell midpoint medians were below 1.04x and all-zero controls fell to 0.973x.
  GV100 controls lost up to 2.5% and Turing missed a late fork at 1.045x. Retain the
  original division on those generations. Avoid changing the candidate arithmetic.
- **Prediction (frozen 2026-12-27).** Same WS27b gates on Ampere/Ada. Verify identical
  outputs and unchanged controls for the other four boards, including all-zero rows.

### WS27d. Preserve fallback arithmetic in its original branch

- **Regime and law.** Hoisting integer place recovery before the side test in WS27c
  slowed GV100 all-zero controls to 0.977x. Keep the exact integer operations at their
  original use sites on fallback generations.
- **Prediction (frozen 2026-12-27).** Same WS27c gates over WS26b. Verify all 4864
  slot/index pairs and unchanged fallback code.

- **GPU A/B.** WS26 vs the changed kernel. Two CUDA graph ABBA runs per board, 64
  identical launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Synthetic choices and copies. All
  nine outputs compared byte-for-byte against the original kernel. Whole chains and empty
  rows also checked on the CPU. Another 180 untimed mixed-row cases per trial covered every
  draft count from 1 to 15 and ranks 2,5,8,16. These are isolated kernel timings.
- **Observed.** 185/185 target cells reached 1.05x.
  On Ampere and Ada test 37 targets per GPU covering 8–16 ranks, room for at least 7
  columns, ties and both early and late conflicts. Other cells including all 93 per GPU
  on the older and newer architectures are controls. Each trial also compares 4864 slot
  and index pairs using device arithmetic against the integer quotient and remainder.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 0 | – | – | – | – | – | 0.996 |
| 2080 Ti | 0 | – | – | – | – | – | 0.991 |
| 3090 | 37 | 8.86 | 8.14 | 1.056 | 1.121 | 1.201 | 0.995 |
| 4060 Ti | 37 | 6.40 | 5.84 | 1.055 | 1.119 | 1.200 | 0.983 |
| 4070 Ti | 37 | 6.48 | 5.93 | 1.054 | 1.120 | 1.201 | 0.993 |
| 4070 Ti Super | 37 | 6.67 | 6.05 | 1.054 | 1.120 | 1.198 | 0.993 |
| 4090 | 37 | 6.59 | 6.06 | 1.054 | 1.117 | 1.198 | 0.994 |
| 5070 Ti | 0 | – | – | – | – | – | 0.993 |
| 5090 | 0 | – | – | – | – | – | 0.994 |
| Quadro GV100 | 7.556 → 2.416 | 3.127× | 7.648 → 2.448 | 3.124× | 2.021× |
| RTX 2080 Ti | 6.278 → 1.947 | 3.225× | 6.504 → 2.013 | 3.231× | 1.981× |
| RTX 3090 | 5.456 → 1.608 | 3.393× | 5.712 → 1.608 | 3.552× | 2.048× |
| RTX 4060 Ti | 4.128 → 1.184 | 3.486× | 4.359 → 1.208 | 3.608× | 2.058× |
| RTX 4070 Ti | 4.124 → 1.196 | 3.448× | 4.336 → 1.232 | 3.519× | 2.079× |
| RTX 4070 Ti SUPER | 4.255 → 1.256 | 3.389× | 4.592 → 1.304 | 3.521× | 2.289× |
| RTX 4090 | 4.416 → 1.264 | 3.495× | 4.711 → 1.272 | 3.704× | 2.707× |
| RTX 5070 Ti | 3.648 → 1.152 | 3.167× | 3.808 → 1.184 | 3.216× | 1.868× |
| RTX 5090 | 3.680 → 1.152 | 3.194× | 3.904 → 1.214 | 3.216× | 2.756× |

- **Decision.** Replace the two independent RMSNorm calls and two pitched copies in the Nemotron-H MTP input path with one grid. Each CTA keeps the source row in registers and writes directly into its half of the interleaved projection input. Both gains and both reductions stay independent. The existing composition remains the fallback for unsupported layouts, including odd widths and unaligned inputs. Checked both halves of every packed token, input and gain ordering, unsupported and overlapping layouts, and direct FP64 formulas.

### WFN08. NemoChonk MTP shared-input normalization
- **Regime.** Shortcut MTP produces attention and routed inputs from the same hidden vector with different RMS gains.
- **Law.** Two separate RMS norms read the same input and reduce its sum of squares twice. Sharing both the load and reduction cuts traffic from twelve to ten bytes per hidden feature and exposes one output pair per gain.
- **Frozen prediction.** 1.45–1.9× on short calls. Prefill benefit may be smaller if the extra gain raises register pressure.
- **Acceptance.** Compare against `be4cf0f8b` in identical CUDA Graphs, ABBA medians.
  Require byte-identical outputs, ≥1.05× on multiple GPU generations for the two-gain read, and no
  repeatable loss over 3% elsewhere. Report misses and any fallback cases.
- **Follow-up after the cross-GPU A/B.** At D=2688 T=512 the Quadro GV100
  measured 0.96× across both rounds. Try fetching the second gain after
  reduction on wide grids using the existing RMSNorm prefetch threshold.
  This removes up to ten packed words held across the reduction. Predict
  1.05–1.35× on this long-grid regime, unchanged timings for short calls.
- **Observed.** D=3072, one or eight tokens.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is be4cf0f8b. Last column
  is the minimum ratio across all 30 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | T=1 (μs) | A/B | T=8 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 5.180 → 3.136 | 1.652× | 5.204 → 3.172 | 1.641× | 1.152× |
| RTX 2080 Ti | 4.795 → 2.777 | 1.727× | 4.923 → 2.852 | 1.726× | 1.192× |
| RTX 3090 | 3.120 → 1.664 | 1.875× | 3.152 → 1.688 | 1.867× | 0.997× |
| RTX 4060 Ti | 2.400 → 1.260 | 1.905× | 2.400 → 1.247 | 1.924× | 1.132× |
| RTX 4070 Ti | 2.427 → 1.292 | 1.878× | 2.416 → 1.276 | 1.893× | 1.096× |
| RTX 4070 Ti SUPER | 2.352 → 1.236 | 1.903× | 2.464 → 1.348 | 1.828× | 1.073× |
| RTX 4090 | 2.656 → 1.398 | 1.900× | 2.688 → 1.447 | 1.858× | 1.235× |
| RTX 5070 Ti | 1.760 → 1.120 | 1.571× | 1.888 → 1.248 | 1.513× | 0.990× |
| RTX 5090 | 1.824 → 1.120 | 1.629× | 1.920 → 1.293 | 1.485× | 1.083× |

- **Decision.** The shortcut MTP attention and routed inputs share the same source and epsilon, but have different RMS gains. Load the source once and use a single reduction, then write both disjoint output rows. On grids with more than 170 rows the second gain is loaded after the reduction to reduce register pressure. Keep independent norms as the fallback. This change builds on WFN07 and affects a separate normalization site. Checked both independent gains on the shared normalized row, disjoint outputs and FP64 formulas.

### WFN09. NemoChonk MTP residual output normalization
- **Regime.** Shortcut MTP adds the routed and shared output to the attention residual before final RMSNorm.
- **Law.** The original sum, normalization and D2D copy move sixteen bytes per feature. Keeping a BF16-rounded sum in registers and emitting only the normalized output in place takes eight. One block owns the entire row across the reduction.
- **Frozen prediction.** 1.7–2.5× on short calls, 1.3–1.8× at prefill size.
- **Acceptance.** Compare against `be4cf0f8b` in identical CUDA Graphs, ABBA medians.
  Require byte-identical outputs, ≥1.05× on multiple GPU generations for the MTP final norm, and no
  repeatable loss over 3% elsewhere. Report misses and any fallback cases.
- **Observed.** D=3072, one or eight tokens.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is be4cf0f8b. Last column
  is the minimum ratio across all 30 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | T=1 (μs) | A/B | T=8 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 4.880 → 3.672 | 1.329× | 5.088 → 3.724 | 1.366× | 0.987× |
| RTX 2080 Ti | 4.257 → 3.038 | 1.401× | 4.448 → 3.089 | 1.440× | 1.068× |
| RTX 3090 | 3.536 → 1.632 | 2.167× | 3.680 → 1.680 | 2.190× | 1.792× |
| RTX 4060 Ti | 2.684 → 1.229 | 2.183× | 2.832 → 1.228 | 2.306× | 1.843× |
| RTX 4070 Ti | 2.696 → 1.252 | 2.153× | 2.816 → 1.280 | 2.200× | 1.796× |
| RTX 4070 Ti SUPER | 2.871 → 1.287 | 2.231× | 3.059 → 1.376 | 2.223× | 1.873× |
| RTX 4090 | 2.944 → 1.328 | 2.217× | 3.126 → 1.360 | 2.299× | 1.925× |
| RTX 5070 Ti | 2.720 → 1.504 | 1.809× | 2.784 → 1.536 | 1.812× | 1.589× |
| RTX 5090 | 2.752 → 1.471 | 1.871× | 2.880 → 1.598 | 1.803× | 1.602× |

- **Decision.** Keep the shortcut MTP residual sum in registers, round it to BF16, reduce exactly that value and overwrite the source only after the row reduction. The original additive kernel, separate normalization and D2D copy remain available as a fallback. This change depends on WFN08 but measures a separate normalization site. Checked a BF16-rounded FP32 addition before the FP64 reference norm, input preservation for rejected aliasing and byte comparison with the unfused chain.

### WS29. Omit the always-empty copy slot in unopposed draft trees

- **Regime and law.** With no copied token there is no conflict or extra choice per
  draft. The last slot of each place is always zero. Use exactly ranks consecutive
  entries, keep the same own-first order and probability clipping, and skip evaluating
  any copy weights. Treat an absent pointer and a per-row zero length identically.
- **Prediction (frozen 2026-12-27).** Against WS27c over WS26, 0.65–0.92 of baseline
  for draft-only trees of at least four places, including ties and zero shares.
  Require >=1.05x per target, unchanged nine outputs and no consistent >2% outside loss,
  including identical and conflicting copies, small budgets and bypasses.

### WS29a. Cover every draft rank and stripe boundary

- **Regime and law.** WS29 reached 1.114–1.300x on 4070 Ti. The compacted list can
  cross 32-, 64-, and 128-entry stripe boundaries, particularly with 16 ranks.
  Exercise every permitted 2–16 rank count and every 1–15 draft extent.
- **Prediction (frozen 2026-12-27).** Same WS29 gates on all boards. Add untimed mixed
  rows at every rank and measure powers of two plus 3, 5, 9 and 15 ranks. Verify ties,
  absent copy metadata, explicit zero counts and dirty tail positions.

### WS29b. Rebase the compacted draft tree on WS26b and WS27d

- **Regime and law.** WS26b now emits bypass rows early and WS27d restored the
  disabled quotient branch. Compare the compacted list directly to this combination.
- **Prediction (frozen 2026-12-27).** Same WS29 and WS29a gates. Include all zero-share
  and non-null, zero-count controls.

- **GPU A/B.** WS27d vs the changed kernel. Two or eight CUDA graph ABBA runs per board, 64
  identical launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Synthetic choices and copies. All
  nine outputs compared byte-for-byte against the original kernel. Whole chains and empty
  rows also checked on the CPU. Another 675 untimed mixed-row cases per trial covered every
  draft count from 1 to 15 and every rank from 2 to 16. These are isolated kernel timings.
- **Observed.** 432/432 target cells reached 1.05x.
  Each board has 48 targets spanning absent copy inputs, ties and all-zero scores
  with explicit zero counts. K=4 to 15, ranks 2 to 16, T=5 to 32 and B=1 to 64.
  Controls cover 87 cases per GPU including copied rows with short and long shared
  prefixes. An empty 2080 Ti control measured 0.855x then 1.018x on the first two
  trials. Include all eight trials on that board.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 48 | 8.58 | 7.51 | 1.115 | 1.177 | 1.474 | 0.991 |
| 2080 Ti | 48 | 6.43 | 5.71 | 1.098 | 1.158 | 1.431 | 0.983 |
| 3090 | 48 | 5.00 | 4.13 | 1.107 | 1.168 | 1.382 | 0.995 |
| 4060 Ti | 48 | 3.69 | 3.02 | 1.103 | 1.160 | 1.365 | 0.995 |
| 4070 Ti | 48 | 3.71 | 3.07 | 1.102 | 1.156 | 1.362 | 0.993 |
| 4070 Ti Super | 48 | 3.79 | 3.12 | 1.101 | 1.159 | 1.356 | 0.989 |
| 4090 | 48 | 3.78 | 3.18 | 1.101 | 1.154 | 1.352 | 0.995 |
| 5070 Ti | 48 | 4.28 | 3.66 | 1.080 | 1.114 | 1.261 | 0.985 |
| 5090 | 48 | 4.37 | 3.76 | 1.079 | 1.112 | 1.258 | 0.989 |

### WS30. Compute unopposed draft prefix chances in parallel

- **Regime and law.** WS29b retains a serial loop in warp zero even though all K<=15
  preparation warps remain available. Let each warp multiply its earlier normalized
  own shares in the original left-to-right order, then write that place's contiguous
  choices once. Unroll at most 14 prior factors. Avoid changes in reduction or tie order.
- **Prediction (frozen 2026-12-28).** Against WS29b, 0.58–0.91 of baseline at K>=4
  with room>=4 for unopposed rows, including ties and zero scores. Keep exact nine
  outputs and >=1.05x per target. Check conflicting copies and smaller budgets as
  controls, no consistent >2% outside loss.

- **GPU A/B.** WS29b vs the changed kernel. Two CUDA graph ABBA runs per board, 64
  identical launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Synthetic choices and copies. All
  nine outputs compared byte-for-byte against the original kernel. Whole chains and empty
  rows also checked on the CPU. Another 675 untimed mixed-row cases per trial covered every
  draft count from 1 to 15 and every rank from 2 to 16. These are isolated kernel timings.
- **Observed.** 432/432 target cells reached 1.05x.
  Each board has 48 targets spanning absent copy inputs, ties and all-zero scores
  with explicit zero counts. K=4 to 15, ranks 2 to 16, T=5 to 32 and B=1 to 64.
  Controls cover 87 cases per GPU including copied rows with short and long shared
  prefixes. Keep the parallel prefix on every measured generation.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 48 | 7.51 | 6.74 | 1.072 | 1.167 | 1.704 | 0.985 |
| 2080 Ti | 48 | 5.67 | 5.13 | 1.072 | 1.155 | 1.647 | 0.990 |
| 3090 | 48 | 4.12 | 3.62 | 1.087 | 1.161 | 1.505 | 0.996 |
| 4060 Ti | 48 | 3.03 | 2.68 | 1.085 | 1.151 | 1.493 | 0.995 |
| 4070 Ti | 48 | 3.07 | 2.70 | 1.084 | 1.157 | 1.487 | 0.994 |
| 4070 Ti Super | 48 | 3.11 | 2.79 | 1.086 | 1.155 | 1.485 | 0.996 |
| 4090 | 48 | 3.18 | 2.81 | 1.080 | 1.154 | 1.464 | 0.997 |
| 5070 Ti | 48 | 3.69 | 3.21 | 1.102 | 1.205 | 1.603 | 0.995 |
| 5090 | 48 | 3.76 | 3.26 | 1.101 | 1.195 | 1.596 | 0.995 |

### WS28. Score competing draft and copy trees concurrently

- **Regime and law.** Once normalizations are available, competing trees use the
  same immutable choices and probabilities. With two or more draft warps and a first
  differing place, assign one warp to each tree. Keep the original accumulation order
  inside each tree, store one score and two lengths for the competitor, then select
  by total score and chain length. Keep one-warp rows serial.
- **Prediction (frozen 2026-12-27).** Against WS27c over WS26, 0.53–0.87 of baseline
  for early and late conflicts with four or more drafts and room >=4. Require >=1.05x
  per target and identical nine outputs, no consistent >2% outside loss. Include equal
  copies, no-copy rows, whole and empty budgets, zero shares and single-warps.

### WS28a. Give each warp just one tree

- **Regime and law.** WS28 improved every 4070 Ti fork by 1.149–1.394x but the dynamic
  tree loop lost up to 11.5% on single trees. Eliminate the loop and all dynamic local
  indexing into two-element arrays. Guarantee a second warp, even on one-draft rows.
  Only the second warp writes a shared summary and only when a conflict exists.
- **Prediction (frozen 2026-12-27).** Same WS28 gates. Add a single-draft copy conflict
  and an identical single-draft copy to the controls. Verify any change in launch size.

### WS28b. Resolve the drafter and copy roles at compile time

- **Regime and law.** WS28a still lost 9.9% in single-tree controls. Inside one warp
  the tree role never changes. A compile-time role can remove copy-only cases on the
  draft path and use fixed offsets for shared storage. Keep the two-warp minimum.
- **Prediction (frozen 2026-12-27).** Same WS28 gates with WS28a controls.

### WS28c. Separate unopposed trees and parallelize the shared-prefix check

- **Regime and law.** WS28b lowered the worst single-tree loss to 6.2% but did not
  remove it. Start from the compacted WS29b layout and use a single mismatch ballot
  on the at-most-fifteen drafted tokens shared by both branches. Keep the two warp
  roles static and give early bypass rows their original publication path.
- **Prediction (frozen 2026-12-27).** Same WS28a gates on top of WS29b.

### WS28d. Keep own-token loads out of the side scratch

- **Regime and law.** WS28c improved early/late conflicts by 1.205–1.653x but the
  no-copy ties fell to 0.953x. The dispatch reads token_of only for side winners.
  Do not repeat draft loads for own slots. The ordinary publication path still gets
  each own token from its actual chain. Keep a single warp for a one-draft row if
  a second warp cannot improve that case.
- **Prediction (frozen 2026-12-27).** Same WS28c gates. Recheck all bypasses.

### WS15b. Measure prefix disagreement after register caching

- **Regime and law.** WS29b changed selection cost enough to recheck the previously
  deferred mismatch ballot. Test one comparison per lane only when the two trees
  overlap. The earliest mismatch is the lowest set bit, including ties and short copies.
- **Prediction (frozen 2026-12-28).** Against WS29b, 0.60–0.93 of baseline for >=4 common
  positions, require >=1.05x per target. Exact nine outputs. Check early mismatches,
  short copies and unopposed trees as controls, no consistent >2% outside loss.

### WS28e. Evaluate parallel forks after per-place prefix work

- **Regime and law.** WS28d lost up to 5.9% in bypass controls. The isolated WS15b
  prefix ballot alone also missed its target (0.997–1.107x). WS30 moved unopposed
  probability work before the fork. Compare both parallel approaches against the
  faster baseline while preserving each unopposed prefix computation.
- **Prediction (frozen 2026-12-28).** Same WS28c gates over WS30, 0.53–0.87 on early
  and late K>=4 conflicts and no consistent >2% outside loss.

### WS28f. Use one score loop on both warps

- **Regime and law.** WS28e reached 1.200–1.648x on conflicting rows but slowed ties
  to 0.936x on the 4070 Ti. Share a single selection body across the draft and copy
  warps now that WS30 moved the unopposed tree construction outside that body.
- **Prediction (frozen 2026-12-28).** Same WS28e gates, two or more warps on every row.

### WS31. Pack copy-only tails into a dense own-choice stripe

- **Regime and law.** Once a copy diverges from a draft, each remaining copied
  place has only its chain choice. A copied extension past the drafter has the same
  property. Omit the zero side slots in those tails and classify a tail winner as
  own. Keep the earlier places in rank order so tie semantics are unchanged.
- **Prediction (frozen 2026-12-28).** Against WS30, 0.62–0.94 of baseline for >=8
  copied-only places at 8 or more ranks. Require >=1.05x per target, exact nine
  outputs and no consistent >2% outside loss in whole, empty and unopposed rows,
  shorter copies and late mismatches.

### WS32. Construct copied-place factors once, score positions concurrently

- **Regime and law.** WS28f still lost up to 19.2% on unopposed controls. WS31 omitted
  empty slots in the copy tail but missed six of thirteen targets. Instead stage the
  K<=15 drafter factors and <=31 copy survival factors once. For each competing tree,
  distribute its places over the existing warps. Multiply all earlier factors in order,
  with two separate products at the draft fork. Warp zero still picks the winners.
- **Prediction (frozen 2026-12-28).** Against WS30, 0.45–0.91 of baseline in identical
  and conflicting copies at K>=4 and room>=4. Require >=1.05x per target. Exact nine
  outputs including tie handling, copied counts and positions. No consistent >2% outside
  loss in empty, whole and unopposed rows, smaller budgets or shorter copies.

### WS32a. Finish both trees before selection

- **Regime and law.** WS32 reached 1.051–1.412x on the 4070 Ti but the barrier
  between scoring passes cost unopposed controls up to 15.6%. At a conflict the
  draft tree has at most 15 places and a copy has at most 31. Append space for
  exactly 15 places to the shared work area and distribute both sets of positions
  across existing warps. Return all but warp zero before either selection pass.
- **Prediction (frozen 2026-12-28).** Same WS32 gates. Preserve the one-warp case and
  early unopposed path.
- **Observed.** WS32a missed two of 48 copied cells on the 4070 Ti and
  short-copy controls measured as low as 0.839x. Defer the extra shared scratch.

### WS33. Keep the winning draft-tree record in scalar registers

- **Regime and law.** WS30 indexes three two-element arrays by a runtime tree ordinal.
  A CUDA 13.2 sm89 compilation reports 24 bytes of stack, equal to the six fields.
  Keep the first score, length and side count, and update that single record only if
  the second tree wins on score or chain length. Keep first-tree ties.
- **Prediction (frozen 2026-12-28).** Against WS30, 0.78–0.94 for K>=4 and room>=4
  with at least one choice. Require >=1.05x per target. Exact nine outputs, no consistent
  >2% outside loss in whole, empty and shorter chains. Check ptxas stack sizes directly.
- **Observed.** The sm89 stack frame did fall from 24 to zero bytes. Registers
  increased from 45 to 48. The 4070 Ti median ratio was just 1.010x over 96 targets.
  Do not change the winner record.

### WS34. Load copied metadata once across the warp

- **Regime and law.** Every copied tree fits one 32-lane warp. The serial selection
  loop issues repeated per-position loads of the copied token, own token and miss
  chance. Load the three arrays once by place, find disagreement with one ballot, and
  broadcast the selected place as each tree advances.
- **Prediction (frozen 2026-12-28).** Against WS30, 0.63–0.91 on copied rows with
  K>=4 and room>=4. Require >=1.05x per target. Exact nine outputs, no consistent
  >2% outside loss in whole, empty and unopposed rows, smaller budgets or shorter copies.

### WS34a. Fetch the optional count alongside the row limits

- **Regime and law.** WS34 reached 1.071–1.235x on 48 copied cells. Rows with copy
  metadata but a zero active count lost up to 4.2%, while absent-pointer rows improved.
  Fetch the count, if present, independently of the whole-chain and room checks.
  The public wrapper validates all row counts whenever it supplies copy inputs.
- **Prediction (frozen 2026-12-28).** Same WS34 gates. In particular test non-null,
  zero-count rows separately from absent metadata. No extra reads of inactive tokens.

### WS35. Isolate independent count and limit loading

- **Regime and law.** WS34a reached 1.073–1.134x on whole and empty controls where
  the new copy shuffle is never needed. Test moving the optional, validated count
  alongside the extent and room independently, then measure WS34 incrementally.
- **Prediction (frozen 2026-12-28).** Against WS30, 0.79–0.94 on whole or empty rows
  with copy metadata, no consistent >2% outside loss in all other cases. Require
  >=1.05x per target. Check the incremental WS34a over that baseline at >=1.05x for
  K>=4 and room>=4 copied rows. If either misses its gates, keep one coupled change.

### WS34b. Avoid metadata fetches for copy-only places

- **Regime and law.** WS35 alone missed the target on GV100 and twice measured
  1.02–1.04x there. WS34 over WS35 missed ten cells and hurt Blackwell controls.
  Keep one combined change. The joint version reached 1.05x in 429/432 cells,
  missing at 1.043–1.047x with a first-place conflict, 31 columns of room and
  16 ranks. A copy-only suffix has no side token. Fetch just the miss chance there.
- **Prediction (frozen 2026-12-28).** Same WS34 gates over WS30. Recheck all controls,
  then test denser copied tails if the longest early conflict still misses.

### WS34c. Visit one slot per copied tail in the long-list scan

- **Regime and law.** WS34b only changed the longest 4070 Ti early fork from 1.088x
  to 1.088x. For lists above 256 entries the shared path still scans every padded
  slot on every pick. Scan only fully populated places and assign at most one copied
  tail place per lane. Keep original flat offsets, with no change to winner decoding.
- **Prediction (frozen 2026-12-28).** Against WS30, 0.30–0.94 for K>=4 and room>=4
  copied rows. Same gates. Add lengths above the 256-entry threshold, including
  non-power-of-two rank counts and short draft prefixes.

### WS34d. Keep one uniform shuffle sequence in all copied places

- **Regime and law.** WS34c improved long tails but hurt unopposed Blackwell controls
  to 0.940x and three short early conflicts per Blackwell GPU measured 1.041–1.047x.
  Restore the uniform WS34a shuffle and store schedule at every copied place. Keep
  the long shared scan bounded to the live slots. Recheck Blackwell first.
- **Prediction (frozen 2026-12-28).** Same WS34c gates on all nine boards. No per-model
  or per-rank routing.

- **GPU A/B.** WS30 vs the changed kernel. Two CUDA graph ABBA runs per board, 64
  identical launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Synthetic choices and copies. All
  nine outputs compared byte-for-byte against the original kernel. Whole chains and empty
  rows also checked on the CPU. Another 675 untimed mixed-row cases per trial covered every
  draft count from 1 to 15 and every rank from 2 to 16. These are isolated kernel timings.
- **Observed.** 594/594 target cells reached 1.05x.
  Each board has 66 targets spanning identical, late-fork and early-fork copies.
  K=4 to 15, ranks 2 to 16, T=5 to 32 and B=1 to 64. Include 117 controls per GPU,
  covering zero active copies with non-null metadata, absent metadata, zero and tied
  choices, one draft, whole chains and empty budgets. Keep a single combined change
  for copied trees. Earlier independent steps missed their gates.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 66 | 23.55 | 21.18 | 1.063 | 1.123 | 1.447 | 0.989 |
| 2080 Ti | 66 | 17.19 | 15.45 | 1.067 | 1.126 | 1.418 | 0.987 |
| 3090 | 66 | 10.60 | 9.18 | 1.115 | 1.193 | 1.804 | 1.014 |
| 4060 Ti | 66 | 7.63 | 6.58 | 1.119 | 1.192 | 1.812 | 1.002 |
| 4070 Ti | 66 | 7.73 | 6.65 | 1.119 | 1.196 | 1.815 | 1.015 |
| 4070 Ti Super | 66 | 7.85 | 6.78 | 1.121 | 1.202 | 1.813 | 1.015 |
| 4090 | 66 | 7.87 | 6.78 | 1.117 | 1.194 | 1.811 | 1.014 |
| 5070 Ti | 66 | 9.67 | 8.30 | 1.092 | 1.194 | 1.630 | 1.009 |
| 5090 | 66 | 9.81 | 8.40 | 1.089 | 1.193 | 1.636 | 1.009 |

### WS36. Assign one verification entry to each launched lane

- **Regime and law.** Verification input and ID launchers both create ceil((K+1)/32)
  blocks of one warp per row. The grid-stride loop can never execute twice. Use one
  bounded index, combine anchor and padded cases, and keep the draft load conditional
  on the live prefix. Verify with and without positions.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.80–0.94 for K=1–31 and
  B=1–64. Require >=1.05x per target. Include longer rows with several CTAs, negative
  and excessive extents, untouched padding and absent positions. Exact CPU and GPU
  results. No consistent >2% outside loss in those controls.

### WS36a. Specialize verification ID loads and position writes

- **Regime and law.** WS36 lost up to 5.6% on 4070 Ti. The caller knows whether
  positions are requested. Use two template instantiations and a compile-time
  warp width on the direct launch. Load anchors and bases independently of extent.
- **Prediction (frozen 2026-12-28).** Same WS36 gates, including the original small
  draft targets and larger grid controls.

### WS36b. Specialize the positions path only

- **Regime and law.** WS36a improved positions by 1.065–1.098x but slowed ID-only
  calls to 0.943–0.979x on the 4070 Ti. Keep the existing ID route. For positions
  load anchor and base concurrently, then use one lane per live entry.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.80–0.95 when positions
  are requested at K=1–127 and B=1–64. Require >=1.05x per target. Include extra
  rows at B=512 plus unchanged ID launches as controls, no consistent >2% outside loss.

### WS36c. Give a whole verification row one CTA

- **Regime and law.** WS36b reached 1.063–1.096x on the 4070 Ti but three Turing
  calls at K=33 B=64 gave 1.040–1.046x. Let up to four warps share the same CTA
  for a request. Each entry then needs no x-block index. Retain the grid-stride
  kernel for longer rows and for IDs only, where direct sizing lost throughput.
- **Prediction (frozen 2026-12-28).** Same WS36b gates, add K=128–1024 controls.

- **GPU A/B.** be4cf0f8b vs the changed kernel. Two CUDA graph ABBA runs per board, 128
  identical launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Each trial also ran 274 mixed
  cases covering every K from 1 to 137. Exact GPU and CPU reference checks of
  guarded ID and position outputs, including under- and over-range extents and null
  position buffers. These timings isolate preparation of synthetic rows.
- **Observed.** 648/648 target cells reached 1.05x.
  Each board has 72 positions targets. K=1,4,7,15,31,32,33,127. B=1,8,64.
  Full, empty and half extents. Also 82 controls per board covering ID-only calls,
  B=512 and K=128,255,1024.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 72 | 1.54 | 1.42 | 1.070 | 1.090 | 1.292 | 0.991 |
| 2080 Ti | 72 | 1.23 | 1.13 | 1.073 | 1.086 | 1.182 | 0.997 |
| 3090 | 72 | 1.16 | 1.06 | 1.072 | 1.090 | 1.253 | 0.997 |
| 4060 Ti | 72 | 0.90 | 0.82 | 1.077 | 1.094 | 1.267 | 0.997 |
| 4070 Ti | 72 | 0.90 | 0.82 | 1.084 | 1.097 | 1.238 | 0.994 |
| 4070 Ti Super | 72 | 0.95 | 0.86 | 1.084 | 1.102 | 1.285 | 0.995 |
| 4090 | 72 | 1.01 | 0.92 | 1.081 | 1.092 | 1.348 | 0.993 |
| 5070 Ti | 72 | 0.94 | 0.81 | 1.132 | 1.160 | 1.469 | 0.998 |
| 5090 | 72 | 0.98 | 0.80 | 1.118 | 1.153 | 1.466 | 0.994 |

### WS41. Select and scatter the accepted hidden column in one launch

- **Regime and law.** Dense and Qwen DFlash and the shared MTP verify tail select
  one BF16 hidden column per request, then scatter it to the continuation slots.
  Combining the two copies removes one kernel launch and one read of D*B values
  while retaining both outputs. A 128-thread CTA moves 1024 features with aligned
  vector accesses, otherwise use scalar 256-thread tiles.
- **Prediction (frozen 2026-12-28).** Against WS18 (c8d55a07d) plus tiled scatter
  BD06 (68d44842a), 0.35–0.80 for D=1024–16384, B=1–16 and T=2–32. Require >=1.05x
  per target. Exact BF16 bits and unchanged non-destination slots, source, indices
  and guards. Include odd widths, independently misaligned bases, invalid selectors,
  larger batches and the packed WS18 threshold. No consistent >2% outside loss.

- **GPU A/B.** WS18 plus BD06 vs fused selection. Two CUDA graph ABBA runs per board, 64
  identical pairs or fused launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Seeded, synthetic BF16 bit
  patterns. The CPU oracle checks both outputs, untouched slots and guards, source
  and both index arrays. Tests compare the two kernels as one operation with the
  fused launch. No claim about end-to-end inference.
- **Observed.** 567/567 target cells reached 1.05x.
  Each board has 63 targets over 1024–16384 features, one to sixteen rows and
  2–32 verify columns. The 38 controls cover odd sizes, each misaligned base,
  invalid selectors and larger batches across the WS18 packing threshold.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 63 | 3.04 | 1.69 | 1.627 | 1.800 | 1.949 | 1.170 |
| 2080 Ti | 63 | 2.68 | 1.37 | 1.756 | 1.984 | 2.247 | 1.360 |
| 3090 | 63 | 2.14 | 1.21 | 1.581 | 1.788 | 1.912 | 1.260 |
| 4060 Ti | 63 | 1.70 | 0.94 | 1.346 | 1.801 | 2.006 | 1.194 |
| 4070 Ti | 63 | 1.65 | 0.91 | 1.479 | 1.792 | 2.020 | 1.263 |
| 4070 Ti Super | 63 | 1.71 | 0.95 | 1.458 | 1.790 | 1.933 | 1.257 |
| 4090 | 63 | 1.85 | 1.01 | 1.561 | 1.838 | 1.977 | 1.304 |
| 5070 Ti | 63 | 1.63 | 0.95 | 1.491 | 1.729 | 1.909 | 1.202 |
| 5090 | 63 | 1.70 | 0.99 | 1.612 | 1.735 | 1.903 | 1.269 |
### WFI08. Normalize three independent Inkling 2 input planes in one launch
- **Regime.** Full layers and message-controlled loops need RMSNorm over
  separate Q, K and V inputs at C=2304, with shared or distinct gains.
- **Law.** Unlike dual gains over one input, each plane has a separate
  sum of squares. A three-plane grid assigns one reduction to each row
  across all planes without materializing contiguous QKV buffers.
- **Frozen prediction.** 1.5–2.4× on 1–8 tokens over three selected RMSNorm
  launches, preserving the existing dispatch and reduction order.
- **Acceptance.** Verify every BF16 output bit against the best existing
  kernel for the shape. Require ≥1.05× on multiple device generations
  with no repeatable losses over 3% on enabled shapes.
- **Follow-up after the nine-GPU grid.** Repeating the same source three times at D=2304 T=512 cost 16% and 12% on RTX 2080 Ti. Share the reduction when all source addresses coincide and load secondary gains after that reduction. Expect 1.15–1.65× at T=512. Distinct sources keep independent reductions.
- **Second revision.** Sharing one reduction on a repeated 2304-wide
  source helped Turing at 512 rows but reduced GV100 and RTX 3090 to
  0.899× and 0.943×. Keep the existing serial kernels on long identical
  inputs past the established prefetched-grid limit. Expect parity there.
  Distinct inputs remain eligible at all lengths.
- **Observed.** Distinct input and gain planes at C=2304.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is three selected RMSNorm launches on WFN09. Last column
  is the minimum ratio across all 90 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | T=1 (μs) | A/B | T=512 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 7.465 → 2.616 | 2.853× | 28.671 → 25.631 | 1.119× | 0.997× |
| RTX 2080 Ti | 6.654 → 2.167 | 3.071× | 29.004 → 27.397 | 1.059× | 0.983× |
| RTX 3090 | 4.447 → 1.547 | 2.875× | 19.597 → 18.198 | 1.077× | 0.998× |
| RTX 4060 Ti | 3.368 → 1.154 | 2.918× | 12.166 → 9.521 | 1.278× | 1.000× |
| RTX 4070 Ti | 3.327 → 1.145 | 2.906× | 9.527 → 6.740 | 1.414× | 0.998× |
| RTX 4070 Ti SUPER | 3.304 → 1.177 | 2.806× | 9.308 → 6.848 | 1.359× | 1.000× |
| RTX 4090 | 3.641 → 1.245 | 2.924× | 7.613 → 5.216 | 1.460× | 0.992× |
| RTX 5070 Ti | 3.222 → 1.050 | 3.067× | 8.688 → 6.095 | 1.425× | 1.000× |
| RTX 5090 | 3.267 → 1.092 | 2.992× | 6.700 → 4.380 | 1.530× | 0.999× |

- **Decision.** Assign three separate source planes to the Y axis of a single grid. Each CTA keeps the selected RMS reduction order for the row width. Long repeated inputs retain the original independent grids after shared and interleaved experiments both lost on some hardware. The Inkling 2 full-layer and message paths use the new op when eligible. Single-input layers still use one existing norm. Builds on WFN09. Checked all three BF16 planes against ordinary RMSNorm, including shared sources, shared gains, ragged widths, and the 2048-wide reduction.

### WS43. Issue the MTP transition's step metadata in parallel

- **Regime and law.** Every Qwen MTP round prepares up to 63 alignment columns
  and a pitched position, rope position and active flag for each autoregressive
  step. One lane writes the entire step sequence after alignment. Use one lane
  per step in that same warp and expose all read-only row metadata together.
  A second warp handles steps above 32 without a cross-warp dependency.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.30–0.90 of time at
  verify width 4–64 and draft depth at least 3. Require >=1.05x per target. Include
  depth 1–2 and shorter copy rounds as controls. Exact pitch gaps, boundary
  positions, invalid tails and empty budgets. No consistent >2% outside loss.

### WS43a. Extend MTP transition checks to shallow drafts and short copies

- **Regime and law.** WS43 reached 1.168–3.859x on the 4070 Ti and its 32 controls
  also improved by at least 1.117x. Exercise the normal in-range workload separately
  from invalid-input robustness checks, plus shallow and reduced-depth MTP.
- **Prediction (frozen 2026-12-28).** Same WS43 gates. Also require >=1.05x on
  valid depth 1–2 and reduced-depth calls. Check every valid K and D combination
  against a CPU implementation on noncontiguous step pitches.

- **GPU A/B.** Original MTP vs per-lane MTP. Two CUDA graph ABBA runs per board, 128
  pairs or fused launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Each trial also ran every
  legal (K, depth) pair on a batch of five including clipped acceptance and
  exhausted budgets. Compare all integer outputs, pitch gaps, guards and read-only
  inputs against a CPU implementation. Timings use valid acceptance counts and
  isolate the transition on synthetic inputs.
- **Observed.** 1152/1152 target cells reached 1.05x.
  Each board has 96 depth >=3 targets and 32 shallow cases. K=1–63, B=1,3,8,64.
  The depth >=3 cells ran 1.111–4.151x faster. Depth 1–2 gained 1.065–1.335x.
  Deep rounds can beat the predicted range because pitched stores now overlap.
  Keep the per-lane schedule for all legal depths and widths.

| GPU | Cells | A us | B us | Min | Median | Max |
|---|---:|---:|---:|---:|---:|---:|
| GV100 | 128 | 2.08 | 1.49 | 1.109 | 1.381 | 4.151 |
| 2080 Ti | 128 | 1.69 | 1.28 | 1.065 | 1.314 | 3.852 |
| 3090 | 128 | 1.57 | 1.12 | 1.120 | 1.387 | 3.905 |
| 4060 Ti | 128 | 1.20 | 0.85 | 1.115 | 1.383 | 3.847 |
| 4070 Ti | 128 | 1.20 | 0.86 | 1.115 | 1.382 | 3.861 |
| 4070 Ti Super | 128 | 1.28 | 0.91 | 1.113 | 1.387 | 3.690 |
| 4090 | 128 | 1.33 | 0.96 | 1.105 | 1.355 | 3.572 |
| 5070 Ti | 128 | 1.28 | 0.98 | 1.070 | 1.302 | 3.710 |
| 5090 | 128 | 1.30 | 1.00 | 1.072 | 1.293 | 3.760 |

### WS44. Fuse MTP continuation and next-round setup

- **Regime and law.** Gemma 4 and Nemotron-H execute the continuation write and
  next-round preparation back to back through mtp_verify_accept. Neither output
  feeds the other. Assign the first block of each request to the WS43 metadata
  calculation and the rest to WS41's vector or scalar hidden copies. Remove one
  launch with no new scratch and preserve the distinct accepted and side selectors.
- **Prediction (frozen 2026-12-28).** Against both optimized launches WS41 and WS43,
  0.40–0.80 on widths 1024–16384, request counts 1–16 and K=1–63. Require >=1.05x
  per target. Misaligned, odd and larger workloads as controls with no consistent
  >2% outside loss. Exact hidden bytes, destination slots, pitched AR metadata,
  alignment ids, guards and read-only input arrays.

- **GPU A/B.** WS41 and WS43 vs one launch. Two CUDA graph ABBA runs per board, 64
  pairs or fused launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. CPU oracle for both
  output groups, including distinct side selectors, guarded BF16 slots and pitched
  step metadata. Each trial also checks every K with a short copy round. Timings
  isolate a synthetic pair of operators.
- **Observed.** 675/675 target cells reached 1.05x.
  Each GPU has 75 targets over D=1024–16384, B=1–16 and K=1–63 plus 38 controls
  with independently misaligned pointers, invalid selectors, odd or narrow inputs
  and larger batches. Include both full and reduced-depth MTP.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 75 | 3.01 | 1.52 | 1.643 | 1.939 | 2.043 | 1.215 |
| 2080 Ti | 75 | 2.47 | 1.27 | 1.789 | 2.089 | 2.145 | 1.186 |
| 3090 | 75 | 2.25 | 1.17 | 1.717 | 1.907 | 2.003 | 1.242 |
| 4060 Ti | 75 | 1.74 | 0.90 | 1.478 | 1.909 | 2.009 | 1.169 |
| 4070 Ti | 75 | 1.72 | 0.88 | 1.576 | 1.923 | 2.021 | 1.259 |
| 4070 Ti Super | 75 | 1.81 | 0.93 | 1.530 | 1.899 | 2.035 | 1.231 |
| 4090 | 75 | 1.89 | 0.98 | 1.575 | 1.920 | 1.990 | 1.371 |
| 5070 Ti | 75 | 1.80 | 0.95 | 1.631 | 1.873 | 2.076 | 1.276 |
| 5090 | 75 | 1.83 | 1.00 | 1.704 | 1.856 | 2.069 | 1.465 |

- **Decision.** Keep the fused transition for callers with independent continuation
  tensors. On sm89, the compiled CUDA text for the standalone metadata path (1280
  bytes) and both standalone hidden kernels (896 bytes each) is byte-identical to
  the WS43 parent. No measured cell falls outside the predicted time band.

### WS45. Place accepted Qwen side drafts and emit both continuations together

- **Regime and law.** Qwen target verification with side drafts places an ID and
  hidden column before selecting the accepted hidden and storing it twice. The
  final selection is always the last column's value after placement. Perform the
  optional move and both required outputs from the same load. Move publication
  before the unrelated feature, key and Qwen4 bookkeeping ops. They use IDs and
  slot indices, not the selected or continuation tensors.
- **Prediction (frozen 2026-12-28).** Against WS18 side placement plus WS41 fused
  selection and scatter, 0.40–0.80 for D=1024–16384, B=1–16 and T=4–32. Require
  >=1.05x per target. Include side and unchanged rows, mixed lists, narrow,
  misaligned and large calls with no consistent >2% outside loss. Exact hidden
  columns, IDs, selected and stored slots with guards and CPU reference.

- **GPU A/B.** WS18 placement plus WS41 vs fused. Two CUDA graph ABBA runs per board, 64
  pairs or fused launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Seeded, synthetic BF16 bit
  patterns. The CPU oracle checks IDs, source and destination columns, selected
  and stored buffers, all indices and surrounding guards. These timings isolate
  the two operations and do not measure end-to-end inference.
- **Observed.** 1404/1404 target cells reached 1.05x.
  Each board has 156 targets over 1024–16384 features, one to sixteen rows and
  4–32 verify columns. Each width includes one all-side B=1 replay with a new seed
  in place of a mixed single-request call. The 41 controls cover uneven widths,
  each misaligned base, invalid selectors and larger batches around WS18's threshold.
  Keep the combined launch on the side path. Non-side calls remain unchanged.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 156 | 3.10 | 1.79 | 1.468 | 1.736 | 2.007 | 1.071 |
| 2080 Ti | 156 | 2.51 | 1.31 | 1.568 | 1.916 | 2.138 | 1.070 |
| 3090 | 156 | 2.41 | 1.36 | 1.485 | 1.777 | 1.865 | 1.169 |
| 4060 Ti | 156 | 1.87 | 1.05 | 1.338 | 1.778 | 1.900 | 1.172 |
| 4070 Ti | 156 | 1.85 | 1.04 | 1.413 | 1.776 | 1.851 | 1.218 |
| 4070 Ti Super | 156 | 1.90 | 1.09 | 1.417 | 1.750 | 1.852 | 1.222 |
| 4090 | 156 | 2.05 | 1.15 | 1.543 | 1.792 | 1.938 | 1.321 |
| 5070 Ti | 156 | 1.85 | 1.11 | 1.361 | 1.661 | 1.753 | 1.203 |
| 5090 | 156 | 1.89 | 1.16 | 1.371 | 1.636 | 1.738 | 1.263 |

### WS39. Resolve greedy side drafts and token counts on one warp

- **Regime and law.** The non-sparse greedy acceptance path scans the draft chain,
  looks up a possible side token, clears the output and commits a prefix on one
  thread. For at most 31 drafts, determine the first failed position and first
  matching side with two ballots. Commit one token per lane and keep atomic updates
  for repeated tokens. Longer K retains the original scalar algorithm.
- **Prediction (frozen 2026-12-28).** Against WS25e and WS23d, 0.30–0.91 on raw
  greedy rows with 4–31 drafts, K=1–3 as controls. Target both small-vocabulary
  single-block and grouped launches. Exact padding, token counts, anchors, accepted
  lengths, moved-from/to positions and last columns, including duplicate sides.
  Require >=1.05x per target. Include longer rows and adjusted or sampled controls
  with no consistent >2% outside loss.

### WS37. Emit sparse greedy acceptance from already verified targets

- **Regime and law.** Sparse speculative acceptance admits K=1–15 and B=1–8.
  Every target before the first disagreement equals its draft. Read live targets
  up through the terminal lane, ballot the first mismatch, shuffle its token to
  the anchor lane, and publish the target prefix directly. Avoid the second target
  lookup and second draft lookup. Preserve zero padding and extent clamping.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.65–0.91 on raw greedy rows
  with positive extents from one to fifteen. Require >=1.05x per target. Exact ids,
  counts, lengths, accepted counts and anchors. Empty and invalid extents plus
  the mixed-mode group route are controls, no consistent >2% outside loss.

### WS37a. Verify shared greedy emission in the grouped fallback

- **Regime and law.** WS37 measured 1.184–1.335x on 72 local direct acceptance
  targets. The same warp routine can run in a mixed-mode speculative group. Compare
  both forms from the same translation unit, including the latest WS25e and WS23d
  group changes in both builds.
- **Prediction (frozen 2026-12-28).** Same WS37 gates. Add both 202048 and 248077
  token domains with raw, adjusted and positive-temperature groups. Treat all grouped
  paths as controls. Check exact workspace and acceptance outputs.

### WS37b. Limit target reuse to the direct acceptance kernel

- **Regime and law.** Changing the shared helper gave 1.181–1.336x on all direct
  4070 Ti targets but cost one grouped 248077-token raw greedy call 2.8% in both
  trials. Inline the verified-prefix write only in the dedicated 1–8 warp launch
  and retain the original grouped helper. Check both group layouts.
- **Prediction (frozen 2026-12-28).** Same WS37 and WS37a gates. Require >=1.05x
  throughout the 72 direct targets and no consistent >2% outside loss.

### WS40. Simplify the full-vocabulary greedy group exit

- **Regime and law.** WS39 sped up a small-vocabulary helper, but the grouped
  verification kernels only improved in a subset of shapes and missed their gates.
  Dense and Qwen DFlash pass a dynamic execution envelope, so even raw sparse rows
  go through these grouped kernels. Fetch the row config before the extent gate.
  A raw row only needs group zero of column zero. Defer side bounds and active-column
  loads for other paths until after the raw exit.
- **Prediction (frozen 2026-12-28).** Against WS25e and WS23d, 0.60–0.91 on raw
  full-vocabulary groups at K>=4 and <=31, sparse or ordinary. Require >=1.05x per
  target, exact acceptance and side metadata with repeated tokens, no consistent
  >2% outside loss including positive and adjusted controls. Recheck actual callers.

### WS40a. Resolve side acceptance on the raw group owner

- **Regime and law.** WS40 improved sparse grouped calls by 1.215–1.429x on the 4070 Ti.
  The side and duplicate-side cases on one-request launches still took 0.96–0.98 of
  baseline. Let warp zero of the raw group owner use WS39's verified prefix and side
  ballots. Leave the separate small-vocabulary and raw sparse-only envelope unchanged.
- **Prediction (frozen 2026-12-28).** Same WS40 gates. Test both 248077 and 202048
  grouped domains, many-row side lists, empty and full prefixes, token counts,
  non-power-of-two batches and wider positive-temperature controls.

### WS40b. Check intermediate batches and clipped side lists

- **Regime and law.** WS40a reached 1.306–2.135x on 40 local ordinary grouped
  targets and 1.214–1.427x on four grouped sparse targets. Include intermediate
  batch sizes and clipped side lists, plus K=31/32 boundary checks.
- **Prediction (frozen 2026-12-28).** Same WS40 gates. Keep both grouped route
  comparisons paired with the original WS25e and WS23d dispatch.

### WS40c. Keep the active extent independent of the early exit

- **Regime and law.** WS40b reached 1.05x in 610/612 primary cells. Two sparse
  Blackwell cells missed and seven positive or adjusted controls repeated below
  0.98x on the 5090. Issue the extent load alongside the config. Also apply the
  WS37 target-prefix reuse to grouped sparse acceptance now that idle CTAs exit
  before the owner processes the request.
- **Prediction (frozen 2026-12-28).** Same WS40b gates. Separate ordinary, sparse
  and positive controls in the report. Compare the direct sparse path separately.

### WS40d. Avoid loading side metadata in the sparse path

- **Regime and law.** Fetching the extent for every ordinary CTA halved the
  throughput of some positive GV100 workloads. Sparse proposals cannot have a
  side list, so their end is exactly one past the extent. Eliminate the possible
  dependent read of valid columns for sparse rows and restore the deferred load
  on idle CTAs. Keep WS40c's direct verified target reuse.
- **Prediction (frozen 2026-12-28).** Same WS40b gates and domains. Expect 0.60–0.91
  of WS25e and WS23d on raw grouped rows. Include adjusted greedy ahead of top-K
  and positive-temperature controls for both layouts. No per-card selection.

### WS40e. Defer the ordinary extent to one consuming warp

- **Regime and law.** WS40d restored the GV100 gains and reached every active
  target on the eight initial boards, but the 5070 Ti at 202048 tokens, five
  columns and K=64 regressed to 0.976x over four trials. Exit idle warps alongside
  idle CTAs and place the owner-only extent load after that exit. Eliminate the
  second raw branch and keep side bounds on the regular path.
- **Prediction (frozen 2026-12-28).** Same WS40d gates. Recheck both Blackwell
  cards and the GV100 for throughput of adjusted and positive-temperature rows.

### WS40f. Read side bounds only for side columns and completion

- **Regime and law.** WS40e slowed ordinary and sparse Blackwell controls as low as
  0.964x. Recover WS40d's block-wide deferred extent. A column in the chain can
  merge before we know the end of the side list. Only a group owning completion
  needs the full end value. A side column checks its bound before reading scratch.
- **Prediction (frozen 2026-12-28).** Same WS40d gates, including the previous
  positive-temperature misses and sparse control domains.

### WS40g. Stage the ordinary extent separately on Blackwell

- **Regime and law.** WS40f restored throughput on the 4070 Ti but the 5090
  repeated three adjusted or positive controls below 0.98x. Only the ordinary
  path needs to check both the extent and a potential side array. WS40c's early
  extent removed these repeated ordinary misses on Blackwell but hurt GV100.
  Keep the WS40d deferred extent on sparse rows and on earlier generations.
- **Prediction (frozen 2026-12-28).** Same WS40d gates and comparisons. Check
  Blackwell ordinary and sparse separately. No individual board or shape gates.

### WS40h. Keep ordinary sampling on the fall-through path

- **Regime and law.** WS40g's architecture split did not resolve shifted
  Blackwell controls. Three of four 5070 Ti adjusted trials at T=16 missed
  0.98x (aggregate 0.976x). WS40d was cleaner with only one repeated ordinary
  0.976x control at T=5. Start from it, prioritize the positive path in both
  raw-exit tests and check the emitted code before another hardware trial.
- **Prediction (frozen 2026-12-28).** Same WS40d gates, including the 5070 Ti
  T=5 and T=16 misses. Keep only a statistically stable change.

### WS40i. Return completion directly from the CTA barrier

- **Regime and law.** WS40h gave identical sm120a code to WS40d. In the regular
  merge, each lane reloads a shared last-group flag set by thread zero just before
  a barrier. Return that flag through a CTA-wide vote on the same barrier instead.
  Preserve the pre-fence barrier, atomic counter and finalizer ownership. Pair
  with WS40d's raw exit without an architecture branch.
- **Prediction (frozen 2026-12-28).** Same WS40d gates, including the 5070 Ti
  T=5 and T=16 misses. Expect a small positive shift in controls, 0.97–1.00 of
  WS25e and WS23d for full positive rows.

### WS40j. Keep the prior ordinary path on Blackwell

- **Regime and law.** Changing the barrier did not resolve ordinary control losses.
  The 5090 repeated the 248077-token T=16 K=40 loss at 0.970x. Keep WS40d on
  sparse rows and on earlier ordinary groups. The original Blackwell ordinary
  path remains unchanged including its scalar commit. No shape or board tuning.
- **Prediction (frozen 2026-12-28).** WS40d gates on 492 remaining targets, plus
  the 120 excluded ordinary cells as controls. Verify byte-identical Blackwell
  ordinary device instructions. Report all repeat measurements.

### WS40k. Tie the ordinary route to the WS25e merge network

- **Regime and law.** WS40j differed from the ordinary sm120a reference only
  in two exchanged operands of one instruction (two bytes in 77,184). Preserve
  the precise predicate order and directly reuse the merge network's architecture
  boundary. WS25e compiles the full-width-only network on Blackwell (sm100+).
  On that schedule, keep the ordinary greedy path unchanged. Sparse calls stay
  eligible on every board.
- **Prediction (frozen 2026-12-28).** WS40j gates. Verify the ordinary binary and
  avoid expanding the generic change to untested Blackwell variants.

### WS40l. Keep a single lane-zero test in the scalar fallback

- **Regime and law.** Changing the outer predicate order in WS40k still permuted
  three equivalent source operands. The inlined fallback retained a second lane
  check even though the caller issues the scalar operation on lane zero only.
- **Prediction (frozen 2026-12-28).** Same WS40k gates. Check the original
  instruction bytes first, including the guard for column and group ownership.

- **GPU A/B.** WS25e (446de471f) including WS23d vs WS40l. WS03 on both sides.
  Two CUDA graph ABBA runs per board, 64 launches per graph for raw greedy,
  eight for adjusted or sampled rows. Median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Each trial checks 280 extra
  ordinary cases covering all K=1–35. A CPU oracle independently checks token
  histories, moved-from/to positions, final column, counters, all emitted tokens
  and guards. Sparse and positive cases compare keys with CPU rank order where
  applicable, and tokens, distributions and counters with the previous kernel.
  Seeded synthetic inputs. These timings isolate grouped finalization.
- **Observed.** 492/492 target cells reached 1.05x.
  Ordinary cases test K=4,7,15,31, B=1,3,8, full/early/middle acceptance and side
  or duplicate-side matches. Sparse covers T=5,8,12,16 and V=202048,248077. All
  boards run ordinary and sparse tests. The 120 Blackwell ordinary rows count
  only as controls. Other controls include clipped, mixed and empty extents, K=1
  or 32, greedy with bias, and positive-temperature support sizes 8,20,40,64.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 68 | 4.66 | 3.17 | 1.318 | 1.467 | 2.345 | 0.999 |
| 2080 Ti | 68 | 4.49 | 2.94 | 1.304 | 1.532 | 2.096 | 0.996 |
| 3090 | 68 | 3.33 | 2.09 | 1.252 | 1.429 | 2.463 | 0.997 |
| 4060 Ti | 68 | 4.14 | 2.97 | 1.364 | 1.484 | 1.731 | 0.995 |
| 4070 Ti | 68 | 3.12 | 2.08 | 1.262 | 1.463 | 2.191 | 0.996 |
| 4070 Ti Super | 68 | 2.90 | 1.95 | 1.280 | 1.441 | 2.230 | 0.994 |
| 4090 | 68 | 2.46 | 1.75 | 1.224 | 1.343 | 2.470 | 0.991 |
| 5070 Ti | 8 | 1.56 | 1.15 | 1.316 | 1.381 | 1.403 | 0.987 |
| 5090 | 8 | 1.46 | 1.14 | 1.216 | 1.294 | 1.327 | 0.983 |


- **Decision.** Keep one change for grouped ownership. The independent small-vocab
  and sparse-only envelope proposals did not establish a separate gain on active
  model paths. The dynamic envelope uses grouped launches for both Dense and Qwen
  DFlash, including their raw greedy rows. WS37's verified prefix is shared with
  the sparse-only envelope but its direct timing is excluded here.
- The full-width-only Blackwell merge schedule stays on the earlier ordinary
  path after repeated positive-control misses. Both ordinary sm120a group kernels
  matched the reference instructions in both the paired build (77,184 bytes each)
  and the production launcher with relocatable device code (76,544 each).
  Sparse groups have no side array. Keep their narrower early exit on all nine
  GPUs. The strongest ordinary gains exceed the forecast on short launches with
  a side hit, where sequential metadata traversal was also removed.
### WS46. Relocate a DFlash2 side feature inside the continuation grid

- **Regime and law.** Qwen DFlash2 side acceptance writes a verify ID, hidden
  and continuation buffers and then moves an independent BF16 feature column.
  The second source uses request-to-lane indirection and a padded lane pitch.
  When all views admit 16-byte copies, assign additional x tiles of the same
  launch to the feature lane. Keep the two original launches on incompatible
  alignments. Qwen MTP has no feature sink and stays on WS45.
- **Prediction (frozen 2026-12-28).** Against WS45 plus WS18's side column kernel,
  0.40–0.85 at D=1024–8192, F=1–6 times D, B=1–8 and T=4–16. Require >=1.05x per
  target. Include repeated and differing selections across requests, pitched
  lanes and nonidentity indices. Exact feature contents, hidden columns, IDs,
  stored and selected continuations and guards. Misaligned and odd cases are
  controls with no consistent >2% outside loss.

- **GPU A/B.** WS45 plus WS18 feature copy vs fused. Two CUDA graph ABBA runs per board, 64
  pairs or fused launches per graph, median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Seeded, synthetic BF16 bit
  patterns. The CPU oracle checks IDs, source and destination columns, selected
  and stored buffers, all indices and surrounding guards. These timings isolate
  the two operations and do not measure end-to-end inference.
- **Observed.** 1944/1944 target cells reached 1.05x.
  Each board has 216 targets with D=1024–8192, F=1,3,6 times D, B=1,4,8 and
  T=4,8,16. Full, unchanged and mixed lists, reverse lane indices and a nine-column
  pitch gap for B=4. Also 25 controls with misaligned bases, pitch, odd widths and
  larger batches. Verify feature lanes, pitch gaps and their guard regions.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 216 | 3.42 | 1.82 | 1.564 | 1.874 | 2.450 | 0.995 |
| 2080 Ti | 216 | 2.72 | 1.32 | 1.776 | 2.043 | 2.425 | 0.997 |
| 3090 | 216 | 2.62 | 1.39 | 1.432 | 1.863 | 2.172 | 0.998 |
| 4060 Ti | 216 | 2.02 | 1.07 | 1.337 | 1.879 | 2.296 | 0.997 |
| 4070 Ti | 216 | 1.98 | 1.04 | 1.437 | 1.891 | 2.246 | 0.997 |
| 4070 Ti Super | 216 | 2.08 | 1.09 | 1.561 | 1.887 | 2.236 | 0.999 |
| 4090 | 216 | 2.21 | 1.17 | 1.500 | 1.901 | 2.077 | 0.999 |
| 5070 Ti | 216 | 2.04 | 1.11 | 1.463 | 1.782 | 2.140 | 0.995 |
| 5090 | 216 | 2.12 | 1.16 | 1.412 | 1.788 | 1.911 | 0.998 |
| Quadro GV100 | 9.088 → 5.862 | 1.550× | 107.584 → 58.209 | 1.848× | 1.542× |
| RTX 2080 Ti | 6.514 → 4.434 | 1.469× | 108.635 → 62.107 | 1.749× | 1.327× |
| RTX 3090 | 5.350 → 3.328 | 1.608× | 76.832 → 41.504 | 1.851× | 1.345× |
| RTX 4060 Ti | 4.096 → 2.491 | 1.644× | 44.384 → 25.472 | 1.742× | 1.151× |
| RTX 4070 Ti | 3.725 → 2.202 | 1.692× | 29.468 → 17.024 | 1.731× | 1.692× |
| RTX 4070 Ti SUPER | 3.686 → 2.253 | 1.636× | 29.600 → 17.408 | 1.700× | 1.636× |
| RTX 4090 | 3.575 → 2.406 | 1.486× | 21.092 → 12.288 | 1.716× | 1.486× |
| RTX 5070 Ti | 3.584 → 2.249 | 1.594× | 24.576 → 14.592 | 1.684× | 1.550× |
| RTX 5090 | 3.478 → 2.348 | 1.481× | 15.031 → 8.960 | 1.678× | 1.481× |

- **Decision.** Add the Q/K biases with BF16 rounding immediately before each rotation, and bias V in the same pass. The 72-wide 16-head path retains the fixed-frequency table and the other widths retain the generic exponent formula. Other widths, partial aliases and unsupported strides fall back without launching. Qwen vision uses the combined operation for its packed projections. Checked the full packed BF16 plane after all three biases and both rotations, including large positions and the two-axis layout.

### WFE01. Plain QKV rows for Nemotron NoPE
- **Regime.** The NoPE QKV prepare in Nemotron H and any other
  Dense caller with no rotary, no bias, no query scaling and no
  normalization. All head sizes, both cache formats and column outputs.
- **Law.** Without these transforms every warp only loads and stores
  rows. Avoid the angle barrier and staging arrays, dynamically indexed
  parameter copy and unused normalization paths. Preserve the existing
  binding, storage bounds, row codec and dependent launch contract.
- **Frozen prediction.** 1.15–1.6× over dense_qkv_prepare_kernel in
  be4cf0f8b at batches of 36–512 tokens.
- **Acceptance.** Bytewise Q/K/V and scales, at least 1.05× on multiple
  generations without repeatable losses above 3%.
- **Observed.** NoPE with 32 query and eight KV heads. One BF16 slot-storage case and one byte-coded row case.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is dense_qkv_prepare_kernel in be4cf0f8b. Last column
  is the minimum ratio across all 45 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | D128 BF16 · T36 (μs) | A/B | D128 codec · T128 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.036 → 2.504 | 1.213× | 8.806 → 7.577 | 1.162× | 1.017× |
| RTX 2080 Ti | 3.040 → 2.622 | 1.160× | 5.720 → 4.629 | 1.236× | 1.012× |
| RTX 3090 | 1.966 → 1.672 | 1.176× | 4.685 → 4.093 | 1.145× | 0.982× |
| RTX 4060 Ti | 2.141 → 1.920 | 1.115× | 4.352 → 3.840 | 1.133× | 1.030× |
| RTX 4070 Ti | 1.711 → 1.586 | 1.079× | 3.737 → 3.343 | 1.118× | 0.997× |
| RTX 4070 Ti SUPER | 1.744 → 1.631 | 1.069× | 3.530 → 3.184 | 1.109× | 1.026× |
| RTX 4090 | 1.487 → 1.485 | 1.001× | 2.354 → 2.200 | 1.070× | 0.971× |
| RTX 5070 Ti | 1.733 → 1.561 | 1.111× | 3.999 → 3.909 | 1.023× | 1.000× |
| RTX 5090 | 1.490 → 1.317 | 1.132× | 2.270 → 2.044 | 1.111× | 1.000× |

- **Decision.** Specialize away the angle barrier, normalization logic, bias and temperature reads when the current arguments require no transforms. Nemotron H uses this route. Keep the existing per-token row layout, cache store bounds, codec and dependent launch contract. Calls with a temperature, bias, norm or rotary table keep the previous path. Checked all Q/K/V planes and row scales bitwise, plus untimed projection norm, partial rotary, query temperature and full-width rotary controls.

### WFE02. Exchange Dense full-rotation Q/K partners in registers
- **Regime.** Full head RoPE on Dense, including DFlash key/value-only
  and draft block projections. No query-temperature scaling or projection
  norm. Allow per-head norms, arbitrary per-plane biases and cache layouts.
- **Law.** The lane 16 positions away holds every same-index partner.
  Use warp shuffles to rotate Q/K without staged row stores, warp
  barriers or variable shared offsets. Keep FP64 angle reduction and
  the exact multiply/FMA order.
- **Frozen prediction.** 1.15–1.6× from 36 tokens over
  dense_qkv_prepare_kernel in be4cf0f8b. Other rotary widths and
  projection-wide normalization keep their original path.
- **Acceptance.** Q/K/V and scales bitwise, at least 1.05× on multiple
  generations without repeatable regressions over 3%.
- **Observed.** Dense full-width rotary with 32 query and eight KV heads. Unnormalized BF16 slot case and head-normalized column case.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is dense_qkv_prepare_kernel in be4cf0f8b. Last column
  is the minimum ratio across all 105 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | D128 BF16 · T36 (μs) | A/B | D128 column · T128 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 4.236 → 3.440 | 1.231× | 10.803 → 8.346 | 1.294× | 1.057× |
| RTX 2080 Ti | 4.487 → 3.658 | 1.227× | 9.323 → 6.714 | 1.389× | 1.046× |
| RTX 3090 | 3.177 → 2.651 | 1.199× | 7.089 → 5.596 | 1.267× | 0.984× |
| RTX 4060 Ti | 3.440 → 2.655 | 1.296× | 7.208 → 5.478 | 1.316× | 1.074× |
| RTX 4070 Ti | 2.483 → 2.143 | 1.158× | 5.879 → 4.587 | 1.282× | 1.075× |
| RTX 4070 Ti SUPER | 2.560 → 2.215 | 1.156× | 5.283 → 4.133 | 1.278× | 1.070× |
| RTX 4090 | 2.182 → 1.904 | 1.146× | 3.328 → 2.815 | 1.182× | 1.064× |
| RTX 5070 Ti | 2.585 → 2.329 | 1.110× | 5.406 → 3.970 | 1.362× | 1.069× |
| RTX 5090 | 2.335 → 2.084 | 1.120× | 3.396 → 2.780 | 1.222× | 0.990× |

- **Decision.** For full rotary width every partner belongs to the opposite half-warp at the same register index. Exchange registers directly and retain the original FP64 angle reduction and multiply/FMA order. Projection-wide normalization, partial rotary, query scaling and NoPE remain on their previous paths. Stacks on WFE01. Its NoPE selector cannot activate on any timed WFE02 row. Checked Q/K/V planes and scales bitwise including packed sources, KV-only columns, head norms, unit-offset gains and FP32 row scales.

### WFE03. Stripe the plain Dense residual update over features
- **Regime.** The last DFlash MLP branch without post- or output
  normalization. Allow any optional bias or multiplier.
- **Law.** No row reduction is needed. A single block per long vector
  needlessly limits available concurrency for short draft windows.
  Divide the row among smaller blocks of contiguous BF16 vectors.
- **Frozen prediction.** 1.1–1.5× over residual_norm_kernel in be4cf0f8b
  at 8–64 tokens for hidden widths of 4096 and above.
- **Acceptance.** Exact rounded residuals, unchanged dependent launches,
  at least 1.05× across generations without repeated losses above 3%.
- **Revision.** Local tests lost up to 15% for narrow or long
  matrices. Restrict the split to three or more blocks per row
  at most 32 tokens, keeping the previous geometry otherwise.
- **Revision.** The dependent 3072-wide grid lost 8% on SM120. Keep
  real PDL calls on the previous kernel. Restrict the split to
  windows no longer than 16, the DFlash block-width bound. Remeasure
  bias and dependent scheduling independently.
- **Observed.** Plain DFlash residual update, no bias, unit scale.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is residual_norm_kernel in be4cf0f8b. Last column
  is the minimum ratio across all 35 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H4096 · T8 (μs) | A/B | H6656 · T16 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 2.144 → 1.548 | 1.385× | 2.768 → 1.823 | 1.518× | 1.156× |
| RTX 2080 Ti | 2.097 → 1.542 | 1.360× | 2.589 → 1.831 | 1.414× | 1.198× |
| RTX 3090 | 1.387 → 1.144 | 1.213× | 1.612 → 1.267 | 1.272× | 1.059× |
| RTX 4060 Ti | 1.048 → 0.935 | 1.120× | 1.255 → 1.166 | 1.077× | 1.030× |
| RTX 4070 Ti | 1.008 → 0.899 | 1.122× | 1.188 → 1.000 | 1.188× | 1.051× |
| RTX 4070 Ti SUPER | 1.060 → 0.904 | 1.172× | 1.259 → 1.012 | 1.244× | 1.035× |
| RTX 4090 | 1.120 → 0.967 | 1.158× | 1.288 → 1.071 | 1.203× | 1.032× |
| RTX 5070 Ti | 1.088 → 0.896 | 1.214× | 1.344 → 1.024 | 1.312× | 0.982× |
| RTX 5090 | 1.151 → 0.960 | 1.199× | 1.376 → 0.960 | 1.433× | 0.988× |

- **Decision.** The last DFlash MLP branch can require only an in-place residual add. Stripe the row across CTAs of 128 lanes each, preserving a bias and residual multiplier when supplied. Rows narrower than 3072, windows longer than 16 tokens and actual programmatic dependent launches keep the original schedule. Checked the complete rounded residual and the untouched output buffer bitwise, with and without branch bias.

### WFE04. Compact Dense residual normalization for a single vector
- **Regime.** Dense target and DFlash residual normalization with
  width <=4096, including post-only, output-only and both norms.
- **Law.** One BF16 vector per lane suffices, so avoid reserving a
  second set of branch, residual, bias and gain registers. A smaller
  block at narrower widths keeps the nonzero warp order identical.
- **Frozen prediction.** 1.1–1.5× over residual_norm_kernel from
  be4cf0f8b for common 2048–4096 widths.
- **Acceptance.** Exact BF16 residuals and outputs, preserve PDL and
  optional gains. At least 1.05× across generations without repeated
  regression above 3%.
- **Revision.** A 512-thread single-vector CTA alone gained little
  near width 3072. Try a 384-thread CTA to avoid four fully idle
  warps. Predict 1.08–1.2× at the same width.
- **Revision.** Long output-only grids at width 3072 lost 4.7%.
  Dependent SM120 replays also regressed up to 12.5% at T=128.
  Keep the original kernel under PDL and for output-only widths
  above 2048. Reserve the 384-thread CTA for post-normalized rows,
  retaining the wide fallback beyond 3072.
- **Revision.** The 384-thread CTA lost 4.9% in both 512-token,
  3072-wide RTX 4090 replays with both norms. Limit this block to
  windows through 128 tokens. The biased output-only route also
  lost around 4% at T=16–32 on GV100, so keep its existing path.
- **Revision.** Repeated 2048-wide output-only runs at T=512 on
  RTX 4090 reached 0.964×. Beyond 128 tokens only retain the compact
  post-normalized path, with 256 lanes for widths through 2048.
- **Observed.** Double normalization at eight tokens and output-only normalization at 128 tokens. No bias and unit scale.
  Two A/B/B/A sweeps per GPU.
  Each leg uses the median of nine CUDA Graph replays. A and B in μs are
  medians across sweeps of the two-leg means. A is residual_norm_kernel in be4cf0f8b. Last column
  is the minimum ratio across all 168 timed cells for that GPU.
  Repeated buffers, isolated kernels and generated inputs.

| GPU | H2048 · T8 (μs) | A/B | H2048 · T128 (μs) | A/B | Lowest A/B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 3.280 → 2.944 | 1.114× | 4.416 → 4.352 | 1.015× | 0.997× |
| RTX 2080 Ti | 2.591 → 2.244 | 1.155× | 3.231 → 3.238 | 0.998× | 0.985× |
| RTX 3090 | 2.080 → 1.823 | 1.141× | 2.765 → 2.560 | 1.080× | 0.990× |
| RTX 4060 Ti | 1.520 → 1.350 | 1.126× | 2.509 → 2.099 | 1.195× | 0.993× |
| RTX 4070 Ti | 1.576 → 1.408 | 1.119× | 2.328 → 2.010 | 1.159× | 0.957× |
| RTX 4070 Ti SUPER | 1.568 → 1.391 | 1.127× | 1.894 → 1.762 | 1.075× | 0.991× |
| RTX 4090 | 1.616 → 1.434 | 1.127× | 1.943 → 1.792 | 1.084× | 0.994× |
| RTX 5070 Ti | 1.728 → 1.568 | 1.102× | 1.843 → 1.741 | 1.059× | 0.981× |
| RTX 5090 | 1.792 → 1.631 | 1.099× | 1.942 → 1.836 | 1.058× | 0.988× |

- **Decision.** Specialize the live register vector count for widths that fit a single vector per lane, with the block sized to cover the required warps. Warp sums remain in their original order, dropping only zero terms. With a post norm the compact path covers widths up to 2048 at all token counts and through 3072 up to 128 tokens. Without a post norm it handles unbiased output normalization through 2048 features and 128 tokens. Keep actual programmatic dependent launches on the existing kernel. The slowest ratio of 0.957× belongs to the unchanged fallback at H=2056, T=512 on RTX 4070 Ti. Stacks on WFE03, which only activates when neither norm is present. Checked the complete rounded residual and the optional normalized output bitwise for post-only, output-only and both norms.

### WS54. Share one lattice successor across four predecessor scores

- **Regime and law.** The K=5..15 selector lattice stages sixteen copies
  of every BF16 successor and hidden row, one per predecessor. Give each
  warp the same candidate across four predecessors. Share the successor
  vector in registers, the four products in shared memory and reduce the
  dot products in the same lane order. Position zero has just one predecessor.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.61–0.90 on
  complete lattice plus walk for batches of four or more, 0.76–1.08 for
  smaller batches. Check exact FP32 q and drafts, FP64 probabilities and
  greedy tie order across both registered vocabulary sizes. Require >=1.05x
  per target and no consistent >2% outside loss.

### WS54a. Balance lattice parallelism with predecessor reuse

- **Regime and law.** The four-predecessor implementation won all 32
  4070 Ti eight-row cases, but just eight of 32 single-row cases.
  Halve the predecessor group to expose twice as many concurrent blocks,
  keeping the same per-lane product order. Compare separate-register
  accumulators across predecessors with the simple unrolled loop.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.80–0.94 for
  the two-predecessor variant at B=1..4 and 0.72–0.90 at B=8. Same gates.

- **Rejected alone.** The two-predecessor implementation missed 14/128
  complete lattice cells on 4070 Ti, with a 1.019x floor. Retain the
  original single-predecessor scoring order as the reference.

### WS55. Produce a selector row's counter draws in parallel

- **Regime and law.** Every draw depends only on base position, seed and
  step. Give the first K lanes one draw each before following the path,
  then broadcast the proper lane on each positive-temperature selection.
  Keep the original purpose, FP32 softmax and ordered cumulative sums.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.74–0.93 on
  sampled direct steps 2..4 and sampled lattice steps 5..15. Controls are
  step 1 and greedy inputs, including null configurations. Check exact
  ranks, FP32 probabilities, mixed batch and ties, using both vocabulary
  sizes. Require >=1.05x per target and no repeated >2% outside loss.

- **Rejected alone.** No direct cell cleared 1.05x on 4070 Ti. The sampled
  K=1 minimum fell to 0.928x, while the K=15 lattice median reached only
  1.056x. The dependent edge reads remain in the per-step loop.

### WS56. Stage the selector lattice before walking its dependent path

- **Regime and law.** Every selected predecessor index depends on the
  previous step, but all edge data already exist. A CTA can stage up to
  15 KiB of edges before the serial walk. Keep position zero restricted
  to predecessor zero and skip all other (uninitialized) edges there.
  Positive rows can prepare independent draws while loading the table.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.68–0.91 on
  complete K=5..15 calls. Also isolate the walk in a separate timing pass,
  aiming for 0.45–0.78. Compare a staged-only and parallel-draw variant.
  Keep all WS55 correctness, gain and control gates.

- **Rejected alone.** Even on resident edge data, staging improved
  only 44/128 complete calls by 5% on 4070 Ti. The sampled and greedy
  loops still serialized all reductions.

### WS57. Evaluate next-rank choices before following the path

- **Regime and law.** Every lattice tile already knows all sixteen edges
  for one (step, predecessor). Compute its choice and q immediately. The
  anchor step has 15 unused predecessor slots, exactly 240 floats, enough
  for a 15-step by 16-rank transition table with no workspace growth. The
  final warp follows only integer choices and copies the selected q rows.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.45–0.75
  for the complete lattice at B=1..4 and 0.58–0.92 at B=5..8. Preserve
  the RNG key and order of all reductions. Check complete K/B grids and
  untouched direct routes. Require exact FP32 q and drafts, >=1.05x per
  target and no repeated >2% outside loss.

### WS57a. Pack only the live predecessor states and follow choices by warp

- **Regime and law.** WS57 cleared 112 of 128 cells on the local 4070 Ti,
  missing at B=8 greedy. Eliminate the fifteen inactive blocks per
  request, expose adjacent predecessors of the same column together,
  and replace division and modulus by the run-time step count with
  constant 16-way indexing. Preload draft IDs in the walk warp.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.49–0.91 on
  all complete BF16 lattice calls. Same WS57 correctness and control gates.

### WS57b. Separate launch compaction from the path transformation

- **Regime and law.** Compaction and parallel transitions together ran
  1.130–2.155x in all 128 local cells. Isolate the less expensive grid
  change first, retaining the entire serial walk, then rerace the
  transition method against it. Keep these changes together unless
  both components independently meet the target across devices.
- **Prediction (frozen 2026-12-28).** Packed-only 0.84–0.99 against
  be4cf0f8b, parallel transitions 0.54–0.89 against packed-only.

- **Decision.** Grid compaction alone reached 0.980–1.077x, median
  1.013x. It is not a separate gain. Keep it with the path transformation
  and independent token prefetch. Probe K=5 through 15, every B=1..8,
  BF16 and GGUF Q4_0, both V=202048 and 248320, greedy, sampled,
  mixed and tied rows. Also check unchanged direct calls at K=1,2,4.

- **GPU A/B.** be4cf0f8b vs the changed lattice and walk. Two CUDA graph ABBA
  runs per board, eight
  two-launch calls (32 launches for direct controls) per graph, median of
  eleven event samples after warm-up. Divide mean A
  by mean B per cell. The table gives minimum, median and maximum ratios across the target
  cells and the median times in us. Controls are separate. Seeded synthetic
  full codebooks. Check probabilities against FP64, greedy winners against
  the CPU and all draft IDs and FP32 q bytes against the original kernels.
  Replay the captured sequence and verify exact-size workspace guards. The
  timings cover the complete selector. No change to graph launch count.
- **Observed.** 12672/12672 target cells reached 1.05x.
  Primary live-domain sweep, seed 293. Qwen uses the producer's
  [0,248077) ID range inside its 248320-row table. Muse Glimmer uses all
  202048 rows. Every batch and step combination ran for both codebook
  types with four sampling distributions. Full target ratios span
  1.058–2.745x. A few wide calls fell below the forecast.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 1408 | 23.39 | 16.26 | 1.099 | 1.312 | 2.564 | 0.998 |
| 2080 Ti | 1408 | 22.26 | 17.49 | 1.071 | 1.217 | 2.207 | 0.969 |
| 3090 | 1408 | 18.49 | 13.06 | 1.115 | 1.327 | 2.512 | 0.997 |
| 4060 Ti | 1408 | 22.10 | 17.51 | 1.058 | 1.314 | 1.943 | 0.993 |
| 4070 Ti | 1408 | 16.37 | 11.77 | 1.137 | 1.377 | 2.300 | 0.995 |
| 4070 Ti Super | 1408 | 16.03 | 11.26 | 1.136 | 1.392 | 2.330 | 0.994 |
| 4090 | 1408 | 12.67 | 8.19 | 1.158 | 1.490 | 2.558 | 0.996 |
| 5070 Ti | 1408 | 16.33 | 11.73 | 1.061 | 1.297 | 2.577 | 0.994 |
| 5090 | 1408 | 12.37 | 7.46 | 1.138 | 1.479 | 2.745 | 0.995 |

- **Controls.** One of 432 direct controls, K=1 B=1 on the 2080 Ti with
  Q4_0 and positive temperature, measured 0.969x. Compiling the production
  CUDA unit at sm_75 with CUDA 13.2 before and after the patch produced
  byte-identical direct kernel text, 57088 bytes for generic and 9600 bytes
  for BF16. The A/B harness times two separately named copies. The source
  change affects only K>=5. Keep the low observation in the table.
- **Stress sweep.** Seed 73 sampled all table rows, including reserved Qwen
  IDs outside the producer range. That independent replay reached
  1.060–2.740x again on 12672/12672 targets. The same 2080 Ti control
  reached 0.970x and 0.984x, then 0.988–1.009x in eight extra direct-only
  passes. One BF16 control moved from 0.893x on pass one to 1.000x on pass
  two and median 1.000x across those eight extra passes. The stress
  sweep's minimum control ratio including all repeats was 0.985x.

### WS58. Specialize homogeneous DFlash codebook decoding

- **Regime and law.** Every selector lane reads many elements from one
  known predecessor and successor codec. Eliminate the large runtime
  decode switch for matching Q4_0 and Q8 pairs with the same production
  decoder called on a static codec. Leave mixed and other formats on
  the general implementation, keeping exact FP32 products and reductions.
- **Prediction (frozen 2026-12-28).** Against WS57 (a7e1ae532), 0.48–0.80
  for direct and lattice selector calls across both registered vocabularies,
  K=1..15 and B=1..8. Require exact FP32 probabilities and choices, >=1.05x
  in each target and no repeated >2% outside loss. Verify packed contents
  with independently generated representable FP64 references.

- **GPU A/B.** Against a7e1ae532. Two CUDA graph ABBA passes per board.
  Each graph has 32 direct calls or eight complete lattice and walk calls,
  using the median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. Report minimum, median and maximum ratios and the
  median times in us. Controls are separate. Synthetic full-size codebooks
  with independently represented weight values. Check FP64 probabilities,
  CPU greedy decisions, exact draft and q bytes and workspace guards
  after replay. Timings cover just this Op.
- **Observed.** 17280/17280 target cells reached 1.05x.
  For each GPU, every K=1..15 and B=1..8 at V=202048 and 248320
  with greedy, sampled, mixed and tied rows. The Qwen live range ends
  at 248077 exclusive. Across the nine GPUs, 8640 Q4_0 cases ran at
  1.220–2.292x and 8640 Q8 cases at 1.120–2.194x. The widest lattice
  passes on the fastest GPUs gained less than forecast. Keep both
  codecs. All 864 BF16 and Q4_0/Q8 mixed-pair controls exceeded 0.983x.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 1920 | 19.90 | 12.16 | 1.268 | 1.662 | 2.058 | 0.997 |
| 2080 Ti | 1920 | 17.40 | 12.19 | 1.239 | 1.513 | 1.830 | 0.989 |
| 3090 | 1920 | 14.94 | 9.73 | 1.225 | 1.523 | 1.925 | 0.995 |
| 4060 Ti | 1920 | 18.64 | 12.35 | 1.277 | 1.586 | 1.897 | 0.990 |
| 4070 Ti | 1920 | 12.56 | 8.57 | 1.268 | 1.547 | 1.906 | 0.992 |
| 4070 Ti Super | 1920 | 12.43 | 8.28 | 1.195 | 1.516 | 1.946 | 0.984 |
| 4090 | 1920 | 9.79 | 6.65 | 1.170 | 1.447 | 1.919 | 0.987 |
| 5070 Ti | 1920 | 14.32 | 8.57 | 1.138 | 1.785 | 2.292 | 0.995 |
| 5090 | 1920 | 10.26 | 6.16 | 1.120 | 1.594 | 2.287 | 0.988 |

### WS53. Resolve the next direct selector predecessor from staged IDs

- **Regime and law.** Qwen and Muse Glimmer DFlash2 score sixteen candidates
  for each position. The direct walk reloads the winning global ID after the
  draw. Keep the candidate IDs in shared memory alongside their scores and
  prefetch unary scores while the codebook rows are in flight. Publish the
  chosen ID before the next row overwrites the ID tile.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.79–0.93 for
  steps 2..4, B=1..8. Check all steps 1..4 and all batch sizes, greedy,
  positive temperature, mixed and tie inputs. Require identical drafts and
  FP32 probabilities, >=1.05x per target, no repeated >2% outside loss.

- **Rejected.** None of 192 K=2..4 cells cleared 1.05x on the 4070 Ti.
  Median 1.006–1.008x by step count. The dependent ID reload alone was
  not a useful optimization target.

### WS53a. Overlap direct BF16 successor reads with prior selection

- **Regime and law.** Every direct selector warp needs exactly eight BF16
  successor elements per lane. Read them coalesced into registers before
  waiting for the predecessor instead of staging and reloading 8192 bytes
  of shared memory. Preserve each lane's rank order and FP32 FMAs.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b, 0.79–0.93 for
  steps 1..4. Same WS53 gates and distributions. Generic codebooks and
  lattice launches retain their current kernels.

- **Rejected alone.** Register successor reads reached the gate on
  127/256 direct cells in the 4070 Ti first replay. The lowest ratio
  was 1.033x. Keep the existing direct path as the reference.

### WS53b. Prefetch possible predecessor products in each direct warp

- **Regime and law.** Every warp already owns one candidate. While loading
  its successor, compute the product of its predecessor codebook row and
  the next hidden vector. The winning warp supplies that product for the
  next step and writes its known token. This trades more read traffic for
  shorter dependencies in the direct BF16 selector.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b 0.62–0.87 at
  K=2..4 B=1..8, with K=1 and generic codebooks as controls. Same WS53
  gates. Investigate colder codebook rows before retaining a prefetch
  that reads additional bytes.

- **Rejected.** All 192 K=2..4 cells lost even with repeated codebook
  rows. Minimum 0.885x on local 4070 Ti and 0.886x on remote 4070 Ti.
  Do not issue speculative reads of the unselected predecessors.

### WS53c. Overlap the first anchor and successor loads

- **Regime and law.** Every warp already knows the anchor at step zero.
  Let it issue the predecessor row and hidden loads before any CTA-wide
  synchronization. Later rows can read hidden and successor data before
  waiting for the prior choice. One otherwise idle warp can prepare all
  counter uniforms while the anchor is loaded.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b 0.65–0.90 at
  K=1..4 B=1..8, with generic codebooks as controls. Same WS53 gates.

### WS53d. Trade shared products for independent warp-local evaluation

- **Regime and law.** WS53c reached the gate for all 64 K=4 cells on the
  4070 Ti but missed 99/192 shorter calls. Read predecessor and hidden
  values directly inside each scoring warp, dropping the product barrier.
  Test one or two candidates per warp. For two candidates reuse the same
  predecessor product in both accumulations.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b 0.63–0.89 at
  K=1..4. Same exactness, target and control gates as WS53.

### WS53e. Stage the complete direct suffix in registers

- **Regime and law.** Independent product loads increased traffic and
  missed the direct gate. K<=4 allows at most 32 BF16 successor elements
  per thread over the whole walk. Prefetch every step into registers,
  stage one product per feature in shared memory and let the first warp
  own the metadata and draws. Compare bounded unroll and runtime K.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b 0.60–0.87 at
  K=2..4. K=1 and generic codebooks remain unchanged. Same WS53 gates.

### WS53f. Validate the register walk on changing codebook rows

- **Regime and law.** Compiled K=2..4 register walks improved all 192
  resident 4070 Ti cases by 1.106–1.195x. Check an independent set of
  candidate and anchor IDs for every launch in the graph and displace
  cache lines outside the CUDA event. Keep the same score and FMA order
  and compare rotated outputs against their own baseline.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b 0.65–0.91 on
  changing BF16 codebook rows at K=2..4. Require the previous WS53 gates
  on both reused and rotated inputs. Include all batch sizes and both
  registered vocabularies, respecting the Qwen producer's live ID limit.

### WS53g. Coalesce suffix transfers into aligned 16-byte segments

- **Regime and law.** Changing IDs exposed a bandwidth limit as B*K
  increased. The first 4070 Ti pass ranged from 0.990x to 1.185x versus
  1.106–1.190x when reusing the rows. Restore the aligned 16-byte load
  shape of the current production kernel, staging up to 32 KiB of full
  successor rows while keeping predecessor products and IDs unchanged.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b 0.75–0.91 at
  K=2..4 on both changing and reused BF16 codebook rows. Same WS53f gates.

- **Rejected.** Unaligned shared storage in the first prototype was fixed
  before measurement. Even after explicit 16-byte alignment, the coalesced
  shared suffix lost on every reused cell and 189/192 changing-input cells.

### WS53h. Limit direct lookahead by outstanding codebook traffic

- **Regime and law.** Every step for one batch row issues 8192 successor
  bytes and at most 512 predecessor bytes. Limit the register walk to
  eight total columns (64 KiB of successor reads). A broad launch issues
  all steps before the first score, delaying that score as traffic grows.
  The original direct loop remains the reference for more than eight
  columns. Keep K=1 and generic books unchanged.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b 0.76–0.93 for
  K=2..4 with K*B<=8. Same WS53f gates on resident and rotating cases.

### WS53i. Prepare the direct suffix's counter samples alongside its operands

- **Regime and law.** WS53h passed all 576 resident cells and 573 of 576
  rotating cells across nine GPUs. Three rotating K=4 B=2 positive or
  mixed rows on 4060 Ti were 1.048–1.049x. Let the first K lanes of one
  warp prepare the draws with the operand loads. Use the same key and
  exact cumulative walk at the owning step.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b 0.72–0.91 on
  sampled calls, 0.80–0.93 greedy within the WS53h gate. Retain the
  original displacement test and all controls.

### WS53j. Separate independent direct draws from latency-sensitive steps

- **Regime and law.** Eager draws shrank local cold K=2 margins to
  1.0502x but increased K=4 to 1.098x or better. The four-step case can
  amortize the counter setup. Issue it only for the full four-step direct
  suffix, after loading its operands. Leave the existing shorter draw
  order alone. All choices remain independent of model and GPU names.
- **Prediction (frozen 2026-12-28).** Against be4cf0f8b 0.76–0.92
  for both input distributions, with the original WS53h gates.

### WS53k. Reduce a prepared draw within the candidate half-warp

- **Regime and law.** WS53j removed only one of the three misses on
  4060 Ti, with two sampled K=4 B=2 cold cases at 1.046–1.049x.
  Only sixteen candidate lanes have nonempty weights. Eliminate the
  all-zero first butterfly from both maximum and sum on prepared draws.
  Keep all 32 lanes participating and mask probability writes.
- **Prediction (frozen 2026-12-28).** Against WS57's original direct
  implementation 0.73–0.91 with all WS53h gates and byte checks.

- **GPU A/B.** Against 72411303f, retaining WS57 and WS58 as the latest
  reference. Two CUDA graph ABBA passes per board plus two additional
  5070 Ti passes. Median of eleven event samples after warm-up. Divide
  mean A by mean B per cell. Report minimum, median and maximum ratios
  and median times in us. Controls are separate.
- **Method.** In one graph the 32 calls use the same BF16 codebook IDs.
  In the rotating graph all 32 use fresh candidate and anchor IDs, with a
  128 MiB cache displacement before each timed interval. Check every
  rotated call against the reference, with FP64 checks on the first.
  Full-size synthetic tables cover both registered vocabularies and the
  Qwen producer's live ID range. Include greedy, sampled, mixed and tie
  rows, wide calls, K=1, Q4_0 and unchanged lattice controls. Lattice
  graphs have eight calls. Timings cover just this Op.
- **Observed.** 1152/1152 target cells reached 1.05x.
  K=2..4, K*B<=8. Across all nine GPUs, 576 reused cells ran
  1.063–1.280x and 576 rotating cells 1.051–1.299x. Some timings fell
  below the forecast. One 5070 Ti sampled K=3 B=2 rotating cell averaged
  1.04934x in the initial pair (1.05263x, 1.04605x). Two further full
  passes each gave 1.05263x, or 1.05099x over all four. Keep all four
  passes for every 5070 Ti cell, including controls. This cell lies at
  the timing resolution boundary. The 3600 controls exceeded 0.984x.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 128 | 6.55 | 5.63 | 1.132 | 1.212 | 1.299 | 0.991 |
| 2080 Ti | 128 | 5.51 | 4.56 | 1.123 | 1.215 | 1.296 | 0.993 |
| 3090 | 128 | 4.66 | 4.08 | 1.099 | 1.155 | 1.208 | 0.996 |
| 4060 Ti | 128 | 3.68 | 3.38 | 1.061 | 1.137 | 1.217 | 0.988 |
| 4070 Ti | 128 | 3.65 | 3.28 | 1.085 | 1.136 | 1.210 | 0.988 |
| 4070 Ti Super | 128 | 3.63 | 3.22 | 1.103 | 1.147 | 1.209 | 0.988 |
| 4090 | 128 | 3.67 | 3.27 | 1.091 | 1.146 | 1.210 | 0.993 |
| 5070 Ti | 128 | 3.78 | 3.52 | 1.051 | 1.108 | 1.166 | 0.994 |
| 5090 | 128 | 3.86 | 3.52 | 1.052 | 1.116 | 1.182 | 0.985 |

### WS59. Share each decoded successor across neighboring transitions

- **Regime and law.** WS54 originally measured the serial walk. With the
  optimized WS57 transitions and WS58 codebooks, the parallel score
  producer is now a larger fraction of runtime. Score two or four
  predecessors for a candidate warp with one decoded successor vector,
  then give a warp to each resulting distribution. Preserve every dot
  product's lane order, counter key and packed workspace indexing.
- **Prediction (frozen 2026-12-28).** Against 72411303f 0.60–0.90
  for B>=4, 0.75–1.08 for smaller batches. Check BF16, Q4_0 and Q8,
  mixed-codec controls and all K=5..15 B=1..8 states. Require exact FP32
  probabilities, draft decisions, >=1.05x per target and no repeated
  >2% outside loss. Count any accepted cohort as a single optimization.

### WS59a. Require enough pair tiles to cover the score grid

- **Regime and law.** Pairing scored one-row K=5 BF16 as low as 0.919x,
  and 0.984x on Q4_0. Four predecessors per warp fell to 0.844x on the
  4070 Ti. Use pairs and count the independent predecessor tiles after
  grouping. Compressed books save 4096 element decodes per tile and can
  benefit with less parallelism. Require 128 independent pair tiles for
  them. BF16 eliminates loads alone and missed the gate up to 292 CTAs.
  Require 384 independent pair tiles there. Count only non-anchor tiles.
- **Prediction (frozen 2026-12-28).** Against d939f52fa (the same
  WS57/WS58 lattice), 0.57–0.85 compressed and 0.73–0.92 BF16.
  Recheck every reachable K and B and both codebooks at the gates.

### WS59b. Preserve the existing single-state score producer

- **Regime and law.** WS59a reached 1.099–2.157x in all 12528 changed
  calls, but four out of 7344 controls were below 0.98x in both passes.
  Sharing the store helper across both producers changed code generation
  for the old kernels. Keep the existing lane and column expressions,
  retaining the original single-state implementation if necessary.
- **Prediction (frozen 2026-12-28).** Against d939f52fa 0.55–0.91 on
  targets, with byte-identical single-state code and no control loss.

- **GPU A/B.** Against d939f52fa. Two CUDA graph ABBA passes per board
  and two more each on 4090 and 5090 to investigate control variance.
  Each graph has 32 direct calls or eight complete lattice and walk calls,
  using the median of eleven event samples after warm-up. Divide mean A
  by mean B per cell. Report minimum, median and maximum ratios and the
  median times in us. Controls are separate. Synthetic full-size codebooks
  with independently represented weight values. Check FP64 probabilities,
  CPU greedy decisions, exact draft and q bytes and workspace guards
  after replay. Timings cover just this Op.
- **Observed.** 12528/12528 target cells reached 1.05x.
  For each GPU, every K=5..15 and B=1..8 at V=202048 and 248320
  with greedy, sampled, mixed and tied rows. The Qwen live range ends
  at 248077 exclusive. Across the nine GPUs, 2304 BF16 calls reached
  1.097–1.548x, 5112 Q4_0 calls 1.130–1.982x and 5112 Q8 calls
  1.105–2.149x. The strongest compressed and BF16 cases beat the
  forecast. Direct, short-grid and mixed-codec controls total 7344.
  One control on 5090 (Q8, K=5 B=1, V=248320, sampled) averaged
  0.977x after four passes, range 0.973–0.985x. Three of four
  passes missed the 0.98x control gate. All twelve prior kernel text
  sections were byte-identical in the production translation unit on
  sm75, sm86, sm89 and sm120a. Keep the paired producer.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 1392 | 17.15 | 12.29 | 1.097 | 1.471 | 1.783 | 0.989 |
| 2080 Ti | 1392 | 19.17 | 12.23 | 1.271 | 1.575 | 1.786 | 0.984 |
| 3090 | 1392 | 14.26 | 9.81 | 1.194 | 1.492 | 1.783 | 0.981 |
| 4060 Ti | 1392 | 19.37 | 11.90 | 1.325 | 1.710 | 1.982 | 0.984 |
| 4070 Ti | 1392 | 12.81 | 8.57 | 1.247 | 1.571 | 1.867 | 0.984 |
| 4070 Ti Super | 1392 | 12.39 | 8.32 | 1.236 | 1.537 | 1.847 | 0.982 |
| 4090 | 1392 | 8.47 | 6.40 | 1.105 | 1.370 | 1.643 | 0.988 |
| 5070 Ti | 1392 | 12.50 | 7.89 | 1.278 | 1.660 | 2.149 | 0.983 |
| 5090 | 1392 | 8.18 | 5.70 | 1.130 | 1.438 | 1.846 | 0.977 |

### WS61. Read a pitched proposal tail in the RMSNorm grid

- **Regime and law.** A Dense DFlash or DFlash2 block has an anchor,
  K proposed rows, and possibly unused trailing rows. The final norm
  needs only the K proposals. Read the selected columns directly with
  a batch stride and keep output packed. Remove the intermediate BF16
  allocation, one grid launch and 4 * hidden * K * batch bytes. With a
  single sequence the source slice is already contiguous.
- **Prediction (frozen 2026-12-28).** Relative time 0.44–0.80 against
  copy_bf16_rows then optimized plain RMSNorm. Require bitwise output
  agreement, guard checks and >=1.05x in each targeted wide-row case.
  Include partial and full blocks, K=1..15, one to eight sequences,
  ragged width 6656, and the 2048 and 5120 specializations. Ordinary
  contiguous calls are controls with no repeated regression over 2%.

### WS61a. Check the same pitched input in ordinary Qwen DFlash

- **Regime and law.** Qwen's ordinary DFlash inserts a device-to-device
  2D copy before plain RMSNorm. Its working set and saved bytes match
  WS61. Qwen DFlash2 already has a specialized packed tail for two
  widths, full windows and fixed epsilon. Leave that route alone.
- **Prediction (frozen 2026-12-28).** Relative time 0.35–0.80 against
  the existing 2D copy and norm. Expect little win against the existing
  specialized packer where its narrower contract happens to apply.
  Require the exact output bytes of the ordinary route and >=1.05x per
  target. Measure the specialized kernel separately, checking if it
  preserves the same bits.

- **GPU A/B.** Compare against cc4403641 for plain RMSNorm and the
  prior copy for each caller. Two graph ABBA passes per board and
  two extra on 2080 Ti for Dense and controls. Median of nine event
  samples after warm-up, 12 calls from 64 columns, 24 otherwise,
  96 on controls. Divide mean A by mean B per cell. Report minimum,
  median and maximum ratios and median times in us. Synthetic data,
  FP64 oracle, exact BF16 baseline, input and guard checks on replay.
- **Observed.** 12348/12348 target cells reached 1.05x.
  Against copy_bf16_rows then RMSNorm (6948 cells), 1.388–3.707x.
  Widths 512, 1536, 2048, 2560, 2688, 2816, 2880, 3072, 4096,
  5120, 5376, 6656 and 8192. K=1,3,7,15 and B=1,2,5,8, plus
  every K=1..15 and B=1..8 at 2048 and 6656. Both K+1 and full
  16-column source blocks. Against the 2D copy then RMSNorm
  (5400 cells), 1.355–2.368x for every K=1..15 and B=1..8 over
  2048, 2560, 4096, 5120 and 6656. Several large blocks beat
  the forecast. These sweeps include compatible extra geometries.
- **Controls.** 936 contiguous calls. On 2080 Ti two D=2048 cases
  missed 0.98x in both initial passes. At K=3 B=8 the four-pass
  ratio was 0.979x. Reversing the order on this case also gave
  0.979x for the outer over inner arms. Timing A against itself
  gave 0.980x and B against itself 0.982x. All 28 original CTA
  and D2048 kernel text sections match byte for byte on sm75,
  sm89 and sm120a, both before and after integrating cc4403641.
- **Alternate contract.** Qwen DFlash2 already uses a fixed-epsilon
  full-block kernel for two widths. Pitched RMSNorm measured
  0.854–1.255x against it across 2160 calls. It is not a drop-in
  replacement for ordinary RMSNorm. On the local 4070 Ti the fixed
  packer differs from the ordinary result in at least one BF16 value
  in 1/120 cases at 2048 and 33/120 at 5120. Keep Qwen DFlash2 unchanged.
- **Harness.** An early local run read the baseline buffer before its
  host initialization had completed. Synchronize before both captures
  and check the packed input explicitly. Only these runs are included.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 1372 | 5.46 | 2.94 | 1.355 | 1.828 | 2.568 | 0.995 |
| 2080 Ti | 1372 | 4.18 | 2.22 | 1.388 | 1.838 | 2.732 | 0.979 |
| 3090 | 1372 | 3.84 | 1.92 | 1.448 | 1.824 | 2.647 | 0.997 |
| 4060 Ti | 1372 | 2.95 | 1.43 | 1.511 | 1.890 | 2.653 | 0.997 |
| 4070 Ti | 1372 | 2.86 | 1.37 | 1.539 | 1.869 | 2.724 | 0.997 |
| 4070 Ti Super | 1372 | 2.98 | 1.44 | 1.530 | 1.865 | 2.687 | 0.995 |
| 4090 | 1372 | 3.07 | 1.46 | 1.599 | 1.958 | 2.636 | 0.995 |
| 5070 Ti | 1372 | 3.05 | 1.35 | 1.530 | 1.942 | 3.707 | 0.985 |
| 5090 | 1372 | 2.99 | 1.40 | 1.522 | 2.011 | 3.525 | 0.990 |

### WS65. Read several feature-row packets before writing a pitched destination

- **Regime and law.** Dense and Gemma 4 DFlash taps, and preparation
  of the feature projection's input. One CTA currently owns up to 1024
  uint4 positions, iterating eight times at a single load/store in
  flight per lane. Give a CTA 64 or 128 lanes and 1, 2 or 4 packets
  per lane. Hoist independent reads before the writes. Compare against
  master and the analogous 128-lane immediate-copy layout from
  68d44842a (which changes scatter only). Check both pitch directions.
- **Prediction (frozen 2026-12-28).** Against current copy, 0.55–0.88x
  elapsed on rows at least 2048 BF16 wide in calls of 1..16 columns.
  Prefetching 2 packets per lane should reach 0.84–0.95x against a
  direct tiled copy when there are at least 32 full tiles. Require
  exact bytes including gaps and guards, >=1.05x in the target regime
  and no systematic regression in controls. Check warm and displaced
  input sets and long rows as controls.
- **Exploration.** The 4070 Ti six-variant screen favored a single
  packet per lane over 2 or 4: 1.063–2.200x, versus minima of
  0.980 and 0.859x respectively with 128 threads. Keep 128 lanes
  with no overlap between CTAs. A wider nine-board sweep exposed
  occupancy loss above 32 columns and bandwidth saturation beyond
  1 MiB. The weakest full sweep cell was 0.927x on GV100 for
  [1536,512]. At 1024 BF16 each lane already issues just one
  packet. Leave that size and smaller with the original kernel.
- **WS65b prediction (frozen 2026-12-28).** One packet per thread,
  only when at least two tiles are required per column, <=32
  columns and <=1 MiB total payload. Expect 0.40–0.91x elapsed
  for verification, 0.98–1.02x elsewhere. Rerun with new widths,
  whole and partial last tiles, short and wide windows and both
  pitch directions before promoting this route.
- **Observed.** Splitting one extra packet into its own CTA was too
  little work. All seven misses were 1032 BF16. Four reused calls
  on 5090 reached 1.013–1.042x, two displaced calls on GV100 and
  one on 4060 Ti reached 1.037–1.040x. Unchanged control cells
  showed up to 7.3% timing noise at the shortest sample length.
- **WS65c prediction (frozen 2026-12-28).** Require at least one full
  warp of work beyond the first tile (160 vectors). Expect all
  affected cases to reach 1.05x in both regimes. Increase median
  sample count and repeated launches for reused buffers. Verify
  the original binary of the unchanged controls separately.

- **GPU A/B.** Against be4cf0f8b and the unchanged copy in
  68d44842a. CUDA graph ABBA, median of thirteen event samples
  after warm-up. Two runs per board.
  Divide mean A by mean B per cell. Report minimum, median, maximum
  ratios and median times in us for reused rows, 48 copies through
  64 columns, 24 above. Full-byte checks against CPU copies,
  including gaps and guards, with pitches on source or destination.
  The shape sweep uses 26 widths from 768 to 46592 BF16 and
  23 column counts from 1 to 128.
- **Observed.** 7650/7650 target cells reached 1.05x.
  Reused rows, 7650 targets at 1.132–2.569x. Displace 128 MiB
  before each graph and rotate through up to 32 distinct source and
  output sets. This yielded 1026 targets at 1.055–3.444x. All
  rotated bytes were also checked. The four-packet attempt lost
  occupancy on long rows. One packet per lane removes the dependent
  trips through memory with no second live packet.
- **Controls.** Reused, 2/3114 controls below 0.98x (minimum 0.972x).
  Displaced, 1/486 controls below 0.98x (minimum 0.977x). One early
  5070 Ti [2816,128] pair was 0.966/0.978x. Both arms launch the same
  kernel for controls. Verified identical copy_bf16_rows_kernel device
  text before and after the patch on sm75/86/89/120a, both on master
  and with 68d44842a applied.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 850 | 2.36 | 1.39 | 1.165 | 1.588 | 2.206 | 0.990 |
| 2080 Ti | 850 | 1.78 | 1.02 | 1.182 | 1.629 | 2.238 | 0.988 |
| 3090 | 850 | 1.83 | 1.05 | 1.195 | 1.693 | 2.288 | 0.992 |
| 4060 Ti | 850 | 1.39 | 0.83 | 1.132 | 1.526 | 2.230 | 0.977 |
| 4070 Ti | 850 | 1.38 | 0.81 | 1.191 | 1.667 | 2.278 | 0.987 |
| 4070 Ti Super | 850 | 1.45 | 0.85 | 1.196 | 1.652 | 2.243 | 0.981 |
| 4090 | 850 | 1.49 | 0.90 | 1.169 | 1.582 | 2.177 | 0.983 |
| 5070 Ti | 850 | 1.49 | 0.76 | 1.213 | 1.845 | 2.569 | 0.972 |
| 5090 | 850 | 1.58 | 0.82 | 1.203 | 1.924 | 2.541 | 0.986 |

### WS69. Gather DFlash context prefixes in contiguous projection planes

- **Regime and law.** The Dense loader tries splitting the drafter's
  feature projection into one matrix per tapped layer. Its next
  round gathers ragged prefixes, then copies each tap out of that
  compact tensor into the same contiguous projection scratch.
  Gather each plane directly in the order the individual matrix
  expects. Each CTA writes only its own packet. This removes L
  launches and 4 * H * W * B * L bytes of transfers for L taps.
  Count and position metadata remain shared between all planes.
- **Prediction (frozen 2026-12-28).** Against the existing gather
  plus WS65c pitched copies, expect 0.18–0.48x elapsed for 3..8
  taps at short widths, 0.38–0.72x on taller batches. Include
  2-tap cases, aligned and gapped lane pitches, all-zero, full and
  partial counts, widths 2..16 and 1..8 requests. Use the same
  reusable row scratch in the timed reference and materialize
  every plane separately for the exact byte check. Require 1.05x
  per target and identical metadata, BF16 words and guards after
  capture and replay. Check displaced inputs separately.
- **Observed.** First candidate reached 1.613–9.003x for 6804/6804
  reused cells. At 5070 Ti W=2 B=1 L=2 three single-call cold
  comparisons measured 4.096 vs 4.096 us. Several plain-layout
  controls also read below 0.98x with identical old device code.
- **WS69b prediction (frozen 2026-12-28).** Keep the original
  plain-layout signature and move the shared implementation into
  an inline helper. Only the planar entry needs the new tile
  argument. Expect unchanged planar speed, with fewer control
  excursions if the new launch argument explains them. Include
  an identical-kernel control and rotate independent input and
  output buffers after 128 MiB displacement to resolve single-call
  ties. Expect 0.33–0.80x elapsed for the rotated comparison.
- **Observed.** WS69b reached 1.608–8.981x reused and 1.104–8.689x
  rotating. One 5090 single cold call tied. Plain controls still
  reached 0.932x, the identical-kernel comparison 0.880x. Restoring
  the ABI alone did not remove the excursions. The shared helper
  changed the plain kernel's instructions on sm120a.
- **WS69c prediction (frozen 2026-12-28).** Keep the original
  plain entry and body unchanged. Specialize the planar kernel
  separately and retain its indexing. Expect identical plain
  kernel instructions, the same 1.1x or better on rotating
  planes and a few possible ties for very short cold calls.

- **GPU A/B.** Against be4cf0f8b plus WS65c copies. CPU oracle
  for every plane and metadata word, eager reference and graph
  replay, with guard checks. Two CUDA graph ABBA passes per board,
  nine event samples per arm after warm-up, median per arm. Reuse
  eight calls per graph through 16 columns and four beyond, then
  independently rotate 4..16 buffer sets after displacing 128 MiB.
  Also compare one call after displacement. H=1152..8192, L=2/3/5/8,
  W=2/8/16, B=1/4/8 with seeded synthetic BF16 patterns. Divide
  mean A by mean B per cell. Ratios and median times below cover
  reuse and rotation. Times are in us. Public tests also change
  both the inputs and lane map on replay.
- **Observed.** 9072/9072 target cells reached 1.05x.
  Reused inputs reached 6804/6804 1.612–8.710x, rotated inputs
  2268/2268 1.102–8.445x. Small cases exceeded the
  forecast because each avoided copy also removed a launch.
  The extra single-call cold test reached
  2266/2268 1.000–4.333x. All misses tied at 4.096 us.
  Plain-layout controls have 64/567 below 0.98x (min 0.906x).
  A separate comparison calling the same reference on both arms
  has 42/567 below 0.98x (min 0.869x). Both medians are
  1.000x. Original plain signature, body and compiled text on
  sm75/86/89/120a are unchanged.

| GPU | Cells | A us | B us | Min | Median | Max | Min control |
|---|---:|---:|---:|---:|---:|---:|---:|
| GV100 | 1008 | 9.22 | 2.69 | 1.559 | 2.918 | 8.385 | 0.953 |
| 2080 Ti | 1008 | 7.20 | 2.02 | 1.467 | 2.901 | 8.710 | 0.953 |
| 3090 | 1008 | 6.90 | 2.03 | 1.575 | 2.858 | 7.934 | 0.960 |
| 4060 Ti | 1008 | 6.64 | 2.17 | 1.102 | 2.561 | 8.000 | 0.963 |
| 4070 Ti | 1008 | 5.76 | 1.79 | 1.147 | 2.696 | 8.000 | 0.973 |
| 4070 Ti Super | 1008 | 5.89 | 1.86 | 1.199 | 2.704 | 7.367 | 0.954 |
| 4090 | 1008 | 5.83 | 1.75 | 1.281 | 2.900 | 7.832 | 0.942 |
| 5070 Ti | 1008 | 5.52 | 1.79 | 1.192 | 2.673 | 7.957 | 0.906 |
| 5090 | 1008 | 5.36 | 1.60 | 1.583 | 3.000 | 8.060 | 0.926 |
| GPU | D2048 T1 (μs) | A/B | D5120 T16 (μs) | A/B | Mean | Min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quadro GV100 | 6.040 → 2.268 | 2.663× | 7.764 → 3.352 | 2.316× | 2.378× | 1.833× |
| RTX 2080 Ti | 4.612 → 1.704 | 2.707× | 6.420 → 2.689 | 2.387× | 2.442× | 1.874× |
| RTX 3090 | 4.048 → 1.504 | 2.691× | 4.781 → 2.118 | 2.257× | 2.427× | 1.965× |
| RTX 4060 Ti | 3.002 → 1.112 | 2.700× | 4.019 → 1.696 | 2.370× | 2.514× | 1.795× |
| RTX 4070 Ti | 3.000 → 1.118 | 2.683× | 3.616 → 1.525 | 2.371× | 2.465× | 1.811× |
| RTX 4070 Ti SUPER | 3.011 → 1.120 | 2.689× | 3.807 → 1.568 | 2.428× | 2.495× | 1.892× |
| RTX 4090 | 3.456 → 1.264 | 2.734× | 3.999 → 1.597 | 2.504× | 2.540× | 1.870× |
| RTX 5070 Ti | 2.463 → 1.081 | 2.278× | 3.199 → 1.560 | 2.051× | 2.492× | 1.995× |
| RTX 5090 | 2.517 → 1.090 | 2.309× | 3.268 → 1.541 | 2.121× | 2.454× | 1.996× |

- **Decision.** Enable on pair-aligned contiguous BF16 inputs of even width 1024–8192 and T=1–1024 with fresh packed output. Other layouts keep both normalizations and the original pack. The scratch traffic disappears on hits. The workspace plan stays conservative for fallback and the measurements exclude any allocator change.

### W3S01 (2026-12-28) — single-sequence speculative acceptance

- **Regime.** Decoder round tail, one sequence, depths 1–64, with and without hidden carry.
- **Counted law.** On a matching prefix of length P, one thread currently serializes P+1
  dependent comparisons and P+1 token stores, then the CTA copies H scalar BF16 values.
  A warp can compare up to 32 pairs and emit the target prefix together. A 16-byte aligned
  carry moves eight values per lane. Neither operation changes the selected column.
- **Frozen gate.** Against be4cf0f8b expect at least 1.10x median at depths 4 and up with
  partial/full acceptance. Keep above 1.05x there across GPU families, with no repeatable
  >2% slowdown on short, mismatch-first or odd-width controls. Require exact oracle tokens,
  canaries, next position, carried bits and cumulative counts.
- **Measured.** CUDA graph ABBA, two repetitions, nine GPUs from GV100 through RTX 5090,
  width 0/2816/4096/5376/8191/8192, depths 1–65. Matching and half-matching prefixes at
  depth >=4 gave 2.827x median (1.019–5.022x, 1077/1080 at >=1.05x). All 1890 cells gave
  2.281x median, 1766 at >=1.05x. Two controls below parity, worst 0.978x for immediate
  rejection without carry at depth 4 on RTX 5070 Ti (0.955x and 1.002x). None repeatedly
  below 0.98x. Exact host comparison passed, including every rejection point across warp
  boundaries, repeated replay and misaligned carry. Isolated kernel times only.
- **Second freeze.** Compare against an independently developed one-warp-per-output-slice
  implementation (W3F07) which avoids the shared prefix by repeating the ballot in each
  warp. For <=32 drafts and aligned vectors predict a further 1.10x from removing the
  block barrier. Require exact oracle state and no repeated >2% losses against the
  initial version before replacing any regime. Count both experiments as one operation.
- **Third freeze.** The 128-thread replicated ballot gained 1.088x at width 2816, but
  5376/8192 medians fell to 0.920/0.871x against the first proposal. Keep a 256-thread
  copy CTA for aligned and scalar carries and replicate the prefix test in each warp.
  Use only one warp without carry. Expect a further 1.05x at nonzero width and depth
  <=32. Preserve the earlier controls and avoid duplicating long prefix walks.
- **Final measurement.** The 256-thread replicated ballot and one-warp no-carry launch
  added 1.095x median over the initial version with carry at depths <=32. One no-carry
  control at depth 64 on RTX 5070 Ti initially lost 3.0% against that version. Two more
  ABBA passes reduced the four-pass loss to 1.4%. Against be4cf0f8b, 1080/1080 target
  cells now reached >=1.05x, median 3.083x. All 1890 cells were faster (1.009–5.454x,
  median 2.513x, 1884 at >=1.05x). The same exact oracle passed throughout.

### W3S07 (2026-12-28) — MoE staging compact prefix

- **Regime.** Offloaded MoE, per-layer staging and background prestaging. Up to 1024
  experts, one 256-thread CTA for each plan.
- **Counted law.** Both plans compact by ID with eight shared-memory scan levels and
  17 CTA barriers. Each thread covers at most four experts. A warp scan followed by
  one shared exchange of the eight totals removes 16 barriers and preserves stable order.
- **Frozen gate.** Expect 1.20x for prestaging and held-cache calls, require >=1.05x
  group median there and no repeated >2% control losses on partial and empty cache.
  Check exact copy lists, slot map, output tables and counters against a serial host plan.
- **Measured.** Two CUDA graph ABBA passes on GV100, 2080 Ti, 3090, four Ada and two
  Blackwell cards. Prestaging or fully held plans gave 1.089x median (1203/1575 at
  >=1.05x), below the 1.20x prediction. Prestaging alone gave 1.138x. RTX 5070 Ti
  was only 1.036x on the combined target. Across all 4455 cells median was 1.041x
  (0.991–1.267x, 17 below parity, none repeatedly below 0.98x). Host plan checks
  passed. The protected scope is the plan kernel alone, without the following weight copy.

### W3S08 (2026-12-28) — MoE parallel staging priority

- **Regime.** Offloaded MoE, many distinct routed misses. Selection order determines
  which experts enter scarce staging slots and how the CPU share divides.
- **Counted law.** A single thread insertion-sorts all M misses, up to M(M-1)/2 ordered
  comparisons and shifts. Evaluate the stable priority rank per distinct expert in
  parallel, preserving descending assignment count then increasing ID and ignoring hits.
- **Frozen gate.** Expect >2x at 32+ misses. Require >=1.05x group median there, no
  repeated >2% control losses below threshold, exact staging destinations and weights
  against a serial plan. Compare after compact prefix.
- **Second freeze.** Parallel ranking followed by serial placement lost as much as 29%
  with evenly routed 1024 experts. Remove that second walk where every miss can be
  assigned independently (no CPU diversion or CLOCK admission). Each winning thread
  publishes its own rank as the staging destination. Preserve the existing serial
  algorithm elsewhere. Predict >=2x at 32+ independent misses with the same gates.
- **Measured.** Four CUDA graph ABBA passes against W3S07 on nine GPUs. At 32+ independent
  misses, all 765 cells exceeded 1.05x, median 4.394x. All 2484 independent plans reached
  1.061–94.189x (median 1.724x). The outlier was 582.37 to 6.18 us on RTX 5090 when
  serial insertion sorted 254 uneven misses. Even frequencies at 32+ misses gave 4.116x
  median. Unchanged CPU and prestage controls measured 0.973–1.029x. Seven controls lost
  >2% twice, none across all four passes. The host plan, counters, ordered slots and
  output pointers matched exactly. No weight transfer or end-to-end speedup implied.

### W3S09 (2026-12-28) — CPU expert mailbox compaction

- **Regime.** Offloaded MoE CPU pool, 1–16 tokens, at most 64 CPU assignments, mapped
  pinned mailbox. Preserve the existing queue boundary and inter-device fences.
- **Counted law.** Lane zero walks every assignment and emits three mapped stores per
  CPU entry. One warp can ballot each 32-assignment chunk, use population counts to keep
  assignment order, and coalesce the expert, token and weight writes.
- **Frozen gate.** Expect >1.25x with 32+ assignments and at least one CPU expert.
  Require group median >=1.05x there, no repeated >2% controls, and byte-exact mapped
  contents, pending sequence and output tables. Compare after staging priority.
- **Second freeze.** Reuse the CPU entry count from expert assignment and overlap mailbox
  field publication in the first warp with the other warps' activation copies. This removes
  a CTA barrier and the repeated sum of CPU assignments. Preserve the fence before
  notification. Expect >=1.25x with the same gate, including idle pool controls.
- **Third freeze.** In the combined dispatch an independent plan can never be sent to a
  CPU mailbox. Compile the mailbox tail out for that specialization. The first combined
  build left a 2.8% control loss at four held tokens on RTX 4090 across four runs.
  Expect a neutral or positive result on that specialization with unchanged CPU gains.
- **Measured.** Four CUDA graph ABBA passes against W3S08 on nine GPUs. All 918 cells
  with 32+ assignments and active CPU entries reached >=1.05x (1.134–1.645x, median
  1.307x). All 1836 CPU-configured cases including no work gave 1.136x median and
  0.993x minimum. With non-CPU and prestage controls the median was 1.023x, worst
  0.966x on unchanged RTX 4090 prestaging. No repeated loss over 2% across four
  passes. Exact CPU fields, sequence, raw activation and table checks passed. The host
  mailbox was mapped. No CPU worker or weight copy was timed.

### W3F06. Read staged prompt lookup drafts while opening the verification grid
- **Regime and cost law.** Standalone N-gram speculation. Read the existing mapped pinned draft span in the same warp that writes verification coordinates and the anchor. Avoid a separate host transfer node.
- **Frozen prediction.** 1.15–2.2× at K=1–32 with coalesced host reads. Compare to pinned cudaMemcpyAsync and validate replays after changing host IDs.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 1.739× geometric mean over 49 GPU and shape pairs. Minimum 1.598×. The baseline launches the coordinate and anchor kernel and submits a pinned H2D transfer as a second graph node. Stage contents are fixed for timings. A separate public test changes IDs between launches of one graph.
- **Method.** Captured graph replays. Use 64 repetitions below 64 columns, 20 below 256 and 8 otherwise. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | K1 in μs | K32 in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| RTX 3090 | 2.980 → 1.731 | 2.984 → 1.715 | 1.731× | 1.722× |
| RTX 4060 Ti | 2.491 → 1.375 | 2.539 → 1.411 | 1.808× | 1.794× |
| RTX 4070 Ti | 2.414 → 1.416 | 2.480 → 1.440 | 1.715× | 1.705× |
| RTX 4070 Ti SUPER | 2.683 → 1.515 | 2.864 → 1.616 | 1.817× | 1.771× |
| RTX 4090 | 2.632 → 1.502 | 2.706 → 1.529 | 1.762× | 1.751× |
| RTX 5070 Ti | 2.438 → 1.465 | 2.753 → 1.498 | 1.706× | 1.664× |
| RTX 5090 | 2.358 → 1.476 | 2.618 → 1.508 | 1.643× | 1.598× |

- **Decision.** Use the mapped reader through depth 32. Keep explicit transfer for larger requests or unavailable host mapping.
### W3S12 (2026-12-28) — CLOCK expert admission

- **Regime.** Offloaded MoE with a device expert cache, admitting calls up to 256
  assignments. Repeated graph replay rotates eight request lists or repeats held IDs.
- **Counted law.** Every miss reloads and writes the CLOCK hand, then walks as many as
  2S+1 global reference bytes for S slots. Stage reference bytes in shared memory and
  write back together. If a walk found every slot routed, the remaining failed walks
  advance the hand once modulo S each. Preserve exact second chances and eviction order.
- **Frozen gate.** Against W3S09 predict >=1.5x for rotating calls with sustained misses.
  Require group median >=1.05x there, exact cache mappings, hand, refs and copy lists after
  successive launches. No repeated >2% slowdown on steady hits or non-admitting controls.
- **Second freeze.** Shared metadata alone lost up to 15% on hits and helped mainly
  when a call exhausted every slot. Slot victims are unique within a call. Keep the
  ordered CLOCK walk, defer each victim's six table replacements and two slot mappings
  to parallel threads, and skip the serial missed-list walk when there are no misses.
  Expect >=1.5x with sustained misses under the same correctness and control gates.
- **Third freeze.** Deferred publication worked on cache calls, but the first version's
  extra victim bookkeeping slowed CPU-only controls by up to 7.4%. Compile it out for
  non-admitting mailbox calls. Keep >=1.05x on the primary route, requiring no repeated
  >2% loss on the unchanged independent and CPU controls as well.
- **Measured.** Two ABBA passes on nine GPUs from GV100 through RTX 5090. Keeping the
  reference bits in place and deferring only writes gave 2.084x median (1.127–15.403x)
  on 297 rotating working sets larger than the cache. With admission, 1727/1728 cells
  reached >=1.05x, median 1.424x, including 1.298x on steady hits. Non-admitting controls
  gave 0.986–1.008x. An earlier cleanup lost up to 3.8% there, removed by keeping the
  original reference restoration. Separately, four-pass mailbox controls gave 1.033x
  median, unrelated staging 1.000x. Eleven of those controls initially lost >2% twice,
  none across all four passes. All maps, slot references, table entries, copy lists and
  hand positions matched the host CLOCK simulation after each of eight successive calls.

### W3S13 (2026-12-28) — consume a prestaged expert bank in place

- **Regime.** Wide prefill after the previous layer has populated this layer's staging
  area. At least eight assignments per expert normally enter this route. No CPU work,
  file fetch, ordinary staging slot or cache admission.
- **Counted law.** Every miss already has its final address, either in the prestaged
  area or at its source. The full planner still computes stable slots and launches a
  grid with zero copies. Mark live experts once, publish final table entries directly,
  and skip the empty launch. Keep the existing stream dependency and counters.
- **Frozen gate.** Against W3S09 expect >=1.4x on the launch pair, require >=1.05x
  median in eager use with no repeated >2% losses in replay. Check routed pointers,
  missing planes, cache references, count and counters against a serial host map.
- **Measured.** Two ABBA passes on GV100, 2080 Ti, 3090, four Ada and two Blackwell cards.
  Eager calls at 64–1024 experts, 8/16/32 assignments per expert and zero/half/full bank
  coverage gave 2.235x median (1.188–9.214x). Even full coverage gave 1.888x median.
  Removing a redundant barrier between a thread's own lookup and publication improved
  the first version's eager median of 2.136x. Graph replay gave 2.255x median. All
  2376 cells reached >=1.05x, including PDL on Blackwell. Exact host map, untouched
  entries, reference flags and counters passed.

### W3F13. Prepare a Nemotron MTP output head with no synthetic bias
- **Regime and cost law.** The draft head zeroes and reloads one BF16 shift vector on every call. Use a bias-free LayerNorm with a fixed equal-work reduction topology preserving the previous per-lane Welford order, or forward already-normalized shortcut activations directly. No temporary bias, zero fill, or identity copy. Compare with the faster published LayerNorm path.
- **Frozen prediction.** 1.15–1.6× for non-shortcut projection preparation at widths that divide into 256 lanes and small decode batches. Keep other widths on the existing path. Verify byte parity, signed zeros and ragged columns. Exclude the shortcut's copy elimination from the measured gain.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Follow-up prediction.** The 2688-wide Nemotron 30B-A3B shape has one extra sample in the first half of each block. Evaluate one unequal-count merge and keep the remaining seven equal-count joins for all 128-aligned widths. Expect at least 1.10× including the 2688 and 4608 production widths.
- **Observed.** 1.189× geometric mean over 1611 GPU and shape pairs. Minimum 1.084×. Before is the stream's zero fill followed by the faster published LayerNorm (cc4403641). After is one shift-free normalization. Projection, argmax and the shortcut are excluded.
- **Method.** CUDA Graph replays with 64 sequences per event. Full width sweep in steps of 128, batches 1, 8 and 16, plus 3 on the main and unequal-count sweeps. The 4608 overlap uses the mean paired times of the two sweeps. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | H2688 B1 in μs | H4608 B8 in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 8.672 → 6.884 | 11.392 → 9.216 | 1.211× | 1.125× |
| RTX 2080 Ti | 6.432 → 5.014 | 8.719 → 7.152 | 1.214× | 1.130× |
| RTX 3090 | 6.207 → 4.968 | 8.332 → 6.904 | 1.199× | 1.127× |
| RTX 4060 Ti | 4.660 → 3.704 | 6.256 → 5.200 | 1.198× | 1.124× |
| RTX 4070 Ti | 4.714 → 3.819 | 6.405 → 5.353 | 1.189× | 1.121× |
| RTX 4070 Ti SUPER | 4.631 → 3.712 | 6.720 → 5.676 | 1.184× | 1.112× |
| RTX 4090 | 5.027 → 4.032 | 6.719 → 5.566 | 1.196× | 1.121× |
| RTX 5070 Ti | 5.123 → 4.332 | 7.298 → 6.271 | 1.155× | 1.084× |
| RTX 5090 | 5.087 → 4.225 | 7.650 → 6.595 | 1.154× | 1.086× |

- **Decision.** Apply for 1–16 rows and all tested 128-aligned widths. Uniform-count rows averaged 1.207× and rows with one unequal merge averaged 1.173×. The follow-up sweep extends the original 256-aligned idea to include the 2688-wide production head.

### W3S14 (2026-12-28) — wide expert selection by rank trees

- **Regime.** Generic router selection, 257–1024 experts. Both separate prefill and
  short fused selection+plan routes use this lane routine.
- **Counted law.** Every pick currently walks 32 entries in order, carrying a best value
  and index through each candidate and testing a taken mask. A max tree can reduce live
  keys in five levels. Remove the selected key and resolve equal maxima by the lowest ID.
  Keep all score operations and the ordered selected sum unchanged.
- **Frozen gate.** Expect >=1.5x for eight experts selected from 384 or more. Require a
  median >=1.05x in separate and fused kernels without repeatable >2% losses in smaller
  controls. Exact IDs, weights and stable slot/job maps against reference. Compare finite
  scores with a host oracle, and include tied, biased, scaled and sigmoid routes.

- **Follow-up before retest.** The wide change retained the old narrow source yet a
  handful of control timings regressed by >2% twice (including a separate narrow
  kernel). Test a shared max tree or a fixed compare/exchange network for four and
  eight rank slots. A 4-way network takes five comparisons, an 8-way one 19 vs 28.
  Keep the original thresholds and tie rules, require parity on narrow controls.
- Also size a 2-way head for <=64 experts to avoid two empty sorting positions.
- Remaining control loss on GV100 was concentrated in unbiased softmax with top-2.
  Before retesting, shorten the local maximum dependency chain and avoid shuffling
  missing scales. Keep softmax and ordered sums bit-identical, including masked lanes.
- A two-pick reduction needs just the two leading candidates per lane. Test two
  explicit packed warp maxima for top-2, skipping a full sort for this case. Retain
  the sort for larger K and the wide tree. Require the same control and correctness gate.
- With the two-pick path one top-16 Turing control remained 2.9% slower. Test
  batching the sorted-head loop by two or four to reduce back-edge overhead.
- Unrolling increased losses. Try host dispatch of the standalone select by the
  storage bound it actually needs to isolate register allocation and branch cost.
- Standalone sizing cleared its controls. In fused selection the <=256 expert top-2
  route always uses the short kernel. Remove its unreachable pair branch and retest.
- **Measured.** Four ABBA runs on nine GPUs from GV100 through Blackwell. With over
  256 experts, 1687/1728 reached 1.05x, median 1.512x (0.989–2.627x). Standalone
  selection gave 1.564x, fused selection and plan 1.485x. The narrower top-8 target
  at 384+ experts gave 1.308x, below the 1.5x estimate, with 394/396 at 1.05x.
  Small controls gave 1.060x median, 0.981x minimum. No repeatable >2% loss.
  The first tree alone had a roughly 1.09x median on the two screening GPUs.
  A tree at every width fell to 0.71x on narrow controls. Deferred score gathering
  hurt top-2 beyond 512 experts, so only 16 or fewer slots defer it. All finite,
  tied, non-finite, bias, scale, job, ticket and stable-order checks passed.

### W3S16 (2026-12-28) — distributed generic MoE job planning

- **Regime.** Generic MoE plan with large expert domains. Preserve full 32-bit job
  and assignment offsets independently for long prefill calls.
- **Counted law.** Warp 0 reads each per-expert count twice for its two scans. Spread
  the contiguous expert intervals over the whole CTA, keep counts in registers and
  publish each expert's jobs alongside its exclusive offsets.
- **Frozen gate.** Expect 1.3x for 256+ experts, >=1.05x group median there and no
  repeated >2% control loss at smaller expert counts. Require exact ordered job and
  assignment tables including tail widths and partially filled jobs.
- **Follow-up before retest.** Full warp reductions were slower on small domains
  in control runs. Try direct exclusive accumulation across at most four active
  warps, retaining the distributed scan on larger domains. Keep full-width sums.
- Four-warp accumulation retained small-domain losses. Keep the existing plan for
  up to four experts per lane in warp zero, distributed prefixes beyond that.
- A device branch around the old scan changes its generated instructions. Keep
  the current plan in a separate specialization for small and fused controls.
- Selection of the distributed plan at five to seven active warps gave five
  repeatable losses at 192 experts on Turing. Narrow dispatch to the original
  >=256 expert target, eight full warps, and recheck adjacent controls.
- **Measured.** Four ABBA runs on nine GPUs from GV100 through Blackwell. For standalone
  plans with 256+ experts, 2164/2440 cells reached 1.05x, median 1.122x (1.004–2.538x),
  short of the 1.3x estimate. All 2304 small or fused controls had a 1.000x median
  (range 0.965–1.037x), with no >2% loss sustained across four runs. On host, verified
  every inverse slot, token, job, ticket and tail in assignment order, including over
  65,535 assignments. Publishing the jobs before the shared-memory barrier serialized
  long, skewed runs and fell to 0.83x. Keeping the separate job loop solved that issue.

### W3S17 (2026-12-28) — short-call assignment grouping

- **Regime.** Short route on up to 256 experts, 16 tokens, top-8. The standalone
  selection+plan kernel allocates four planning warps even for a single live warp.
- **Counted law.** Routing words fit one warp at <=32 assignments. A direct warp-local
  plan can skip cross-warp staging, while larger routes need only eight expert bits
  instead of ten. Keep the existing one-warp SIMT router behavior.
- **Frozen gate.** Expect 1.1x median on <=32 assignments. Require >=1.05x median there,
  no repeatable >2% loss on wider calls, and exact expert, score, assignment and job arrays.

- **Follow-up before retest.** A device branch among one, two or four planning warps
  improved small calls but had seven repeated losses on long GV100 controls. Put the
  dispatch at launch, retaining the ten-bit default for the separate SIMT caller. Test
  the two- and four-warp boundaries and the largest short cases for the same gate.
- **One-job variant.** When every token fits in one job, each expert contributes at
  most one job because each token selects an expert at most once. Test a dedicated
  one-warp publication with one ballot for starts and no job loop. Dispatch only
  within 32 assignments and width >= tokens. Leave longer calls unchanged.
- **Measured.** Four ABBA runs on nine GPUs from GV100 through Blackwell. Among the
  1440 changed cells, 1383 reached 1.05x and the median was 1.123x (1.000–1.350x).
  For five or more tokens, 597/630 reached 1.05x, median 1.117x. All <=32-assignment
  cells including narrow jobs had a 1.117x median. The 990 unchanged controls gave
  1.000x (0.976–1.053x), no repeated >2% loss. A separate two-warp planner caused
  repeatable losses on biased calls and was dropped. Exact IDs, weights, ordered
  slot and job maps, ticket clearing and sentinels passed.

- **After #1759.** Keep the SIMT wait separate from the standalone one-job plan.
  Against 1f9723472, 2724/2790 changed cases reached 1.05x in four runs on nine GPUs
  (median 1.114x). At 9–16 tokens, outside the SIMT path, 1400/1440 reached 1.05x
  (median 1.106x) for top-1 or top-2 and widths 16–64. The 990 unchanged controls
  had a 1.000x median and no repeated loss above 2%. No speedup is claimed inside SIMT.

### W3S18 (2026-12-28) — exact sparse router merge keys

- **Regime.** Qwen sparse MoE fixed 256-to-8 selection across decode, small-T and
  prefill. Keep the Gemma 4 merge and projection kernels untouched.
- **Counted law.** Every token sorts eight candidates per lane, then merges five
  bitonic runs. The current network reclassifies NaNs on every comparison. Canonical
  64-bit score/ID keys need only eight classifications per lane. Recover the exact
  original logit via its winning ID, including signed zeros and NaN payloads.
- **Frozen gate.** Expect 1.4x on the prefill count kernel and >=1.05x on the
  fixed selector in isolation. Require exact original IDs, logits, shared gate
  and selected weights, host order and valid tile-local ranks. Include ties, NaN,
  signed zero and infinities. Check short and ragged tails separately.
- **Measured.** Two ABBA passes on nine GPUs from GV100 through Blackwell. Select/count
  reached 1.05x in 540/540 cells, median 1.194x (1.108–1.355x), below the 1.4x estimate.
  The isolated device selector gave 1.150x, 540/540 at 1.05x. The single-tile route
  gave 1.107x, 169/180 at 1.05x, minimum 1.028x. Directly reloading selected logits
  and gathering them from live lanes were close on the two screening GPUs. The latter
  keeps the original bits without a second trip to the input. Exact scores, order,
  weights, shared gate, local rank coverage and single-tile plans passed.

### W3S19 (2026-12-28) — prefill histogram from live sparse picks

- **Regime.** Qwen sparse MoE select/count and the single-tile route.
- **Counted law.** The warp publishes eight IDs, synchronizes, then lane zero reads
  back all eight IDs from global memory and increments the shared histogram serially.
  Keep the live pick per lane through the histogram and publish all ranks directly.
- **Frozen gate.** Expect 1.15x on select/count after the key change. Require >=1.05x
  group median and no repeated control loss on the full single-tile route. The rank
  order among concurrent warps is unspecified. Check that the local ranks form an
  exact bijection per expert and tile, and that logits, IDs and gates match.
- **Measured.** Six ABBA passes on nine GPUs from GV100 through Blackwell. Select/count
  gave 1.081x (0.999–1.155x), 463/540 at 1.05x, below the 1.15x estimate. The small
  fused route gave 1.077x, 167/180 at 1.05x. The unchanged standalone warp control
  gave 1.000x. Its worst cell on one Ada board was 0.969x, below 0.98x on four
  initial passes but above that threshold on repeat. No altered cell lost over 2%.
  Exact IDs, weights and shared gate, histogram counts, rank bijections and single-tile
  work lists and inverse maps passed.

### W3S20 (2026-12-28) — sparse route tile segmentation

- **Regime.** Qwen sparse prefill job planning, one to 512 tiles of eight tokens.
- **Counted law.** A single thread scans each expert's entire tile history twice and
  waits at more than 30 barriers between walks. Partition the tile axis into independent
  segments and carry counts across segments. Keep the adaptive sign and touched-expert
  count and both ordered job arrays.
- **Frozen gate.** Expect 2x at 128+ tiles. Require a group median >=1.05x, no repeated
  >2% loss at small tile counts, exact bases, offsets and work lists, adaptive boundary
  tests and controls with empty experts and one repeated expert set.
- **Follow-up before retest.** The segmented prototype gave 1.28x overall but 1.09x
  at 4096 tokens. Test storing each count as a nibble in registers, avoiding a second
  global walk. A tile has eight tokens and picks distinct experts, so 0..8 is exact.
  Compare to unrolled independent reads and include all tail tiles.
- **Measured.** Two ABBA runs on nine GPUs from GV100 through Blackwell. At 128+
  tiles 535/540 cells reached 1.05x, median 1.117x (1.047–1.280x), below the 2x
  estimate. Shorter calls gave 1.349x, all 1944 at 1.05x. Overall 2479/2484 reached
  1.05x, median 1.304x. Nibble packing exhausted launch resources in the largest
  CTA and fell as low as 0.14x with a register cap on the screening boards.
  Unrolling the tile loops failed to improve the median. Exact tile/offset tables,
  jobs, adaptive sign and touched-expert count all passed.

### W3S21 (2026-12-28) — fold short indexed map into sparse scan

- **Regime.** Non-adaptive indexed sparse prefill, short and ragged calls.
- **Counted law.** After a one-CTA scan, an additional launch reloads the just-published
  tile bases to inverse-map every token. Hold the bases locally and hand the map off
  inside the CTA while the index fits a CTA-scale work set.
- **Frozen gate.** Expect 1.2x on scan + index for at most 32 tokens after W3S20.
  Require >=1.05x group median and exact work and inverse token maps. Preserve adaptive
  dispatch and dense gathering, compare against the improved standalone scan.
- **Broadening before measurement.** The workspace aliases both maps with the
  prefix of tile_counts. Add a CTA barrier after the last read and test real alias
  layouts, including a workspace larger than the live slice. Extend through the
  one-segment dispatch at 16 tiles if the original gates hold.
- Directly passing both mutable map pointers to every launcher perturbed long
  fallback timings. Restore the original restricted scan signature for wider
  cases. Limit the fused planner to one assignment per lane and test two as
  a broader alternative, with explicit barrier and independent alias validation.
- The shared scan body still changed the generated one-segment code for long
  controls. Keep the wide scanner untouched. Test a dedicated two-wave kernel,
  loading at most eight tile rows once, with the existing short-route block scan.
- The dedicated two-wave kernel was faster through 64 tokens on all screening
  boards. Try four assignment waves with 16 shared tile rows to cover 128 tokens.
  Keep every non-adaptive caller that remains faster than the separate scan.
- **Measured.** Two ABBA passes on nine GPUs. Through 32 tokens all 540 cells
  reached 1.05x, median 1.583x. Through 64 all 810 reached 1.05x, median
  1.544x (1.275–1.809x). All maps, job tables, counts and offsets matched.
  Unchanged larger controls had a 1.000x median, minimum 0.967x. One 0.967x
  control on 4070 Ti SUPER triggered two extra passes there. No control stayed
  below 0.98x on every pass. Four waves lost at 128 tokens in screening (0.958x)
  and slowed smaller sizes. Kept two waves and the untouched long scanner.

### W3S27 (2026-12-28) — interleave sparse SIMT router tokens

- **Regime.** The short NVFP4 prefill SIMT router and its fused input quantizer.
- **Counted law.** Each token currently pays two CTA barriers and a serial reduction
  in thread zero. Stage warp partials for every token, retaining the per-thread weight
  vector, then have one lane per token perform the final ordered sum after one barrier.
- **Frozen gate.** Expect 1.5x for the 13–16 token production range and >=1.05x in
  that group on Blackwell. Require exact scores, activation codes and scales, and no
  repeated >2% loss on short ragged calls. Verify arithmetic on older builds as controls.
- Two and four unrolled tokens outperform a serial pass on the screen. Check
  a bounded unrolled loop and test one pair per iteration as a portable option
  for ragged columns. Keep one path if possible.
- **Measured.** Two ABBA passes per device with reused and rotating buffers.
  Native 13–16 tokens measured 1.228x (1.190–1.301x), 16/16 above 1.05x,
  below the 1.5x prediction. Native 1–12 tokens reached 1.100x (40/48), minimum
  0.997x. Four-token unrolling regressed at two tokens, so keep two. Exact
  scores including padding, codes and scales on all nine devices. The seven
  older arithmetic-only controls showed 14 repeated losses at one or two tokens,
  worst 0.794x. These builds cannot dispatch NVFP4 expert weights.

### W3S28 (2026-12-28) — distribute the sparse input codec alongside the SIMT router

- **Regime.** The same short SIMT router, measured incrementally after W3S27.
- **Counted law.** Between one and eight CTA tails encode the whole plane after
  the final row sum. Assign one warp per output slice across the grid, or mask
  one row owner per token and quantize while activation cache lines are live.
- **Frozen gate.** Expect 1.10x for 13–16 tokens after W3S27. Require >=1.05x
  and exact scores, codes and scales with no repeated short-tail loss above 2%.
- **Rejected.** On the two Blackwell cards one to seven encoding warps per CTA
  measured about 1.00x. Moving the quantizer into the dot-product loop measured
  0.85–0.86x at 13–16 tokens. Moving it before the dot loop hurt that group too.

### W3S29 (2026-12-28) — shorten the sparse MMA router pipeline

- **Regime.** Qwen sparse prefill, including the invariant router used for exact
  activations, 257 by 2048 projection, short and wide token counts.
- **Counted law.** Every 64 hidden lanes the CTA pays two pipeline barriers and
  stages activation tiles in shared memory. Reduce barrier frequency by growing
  the K stage and distributing fewer N columns across more independent CTAs.
  Also test one-warp direct register fragments for short sequences.
- **Frozen gate.** Expect 1.3x at 17–64 tokens. Require median >=1.05x with
  bit-identical scores, unchanged tails and no repeated control loss above 2%
  after broadening. Preserve BF16 MMA order and fallback arithmetic.
- Screening favored K256×16-token CTAs up to the point where they spill into
  multiple waves. Also test a K128×32 variant and K128×64 controls. Fit short
  dispatch to a wave of router blocks per SM, retain wide dispatch beyond.
- K256×16 reached 2x on one native board but missed the short-tail guard on
  Turing. A K128×32 path covers the full range of builds. Use a single-CTA-per-SM
  bound on the narrow grid from the cached multiprocessor count. Beyond this,
  or without the count, keep the 64-column router. Sweep both sides and workspace
  reuse with the final templated kernel.
- In four ABBA repeats the very first 4097-token arm on 2080 Ti was always
  faster. The two last arms agreed and the two wide sm75 kernels had identical
  SASS locally. Recheck all boards with ABBA then BAAB, alternating which
  implementation runs first. Report the first sweep alongside this control.
- **Measured.** On nine GPUs the balanced ABBA/BAAB run measured 1.661x on
  17–64 tokens (198/198 at 1.05x), 1.635x across all 330 narrow cells
  (1.169–1.700x). Exact scores and padding, also on the fallback arithmetic.
  Wide controls had median 1.000x, minimum 0.966x, no repeated loss below
  0.98x. Six passes on 2080 Ti and two elsewhere. The original ABBA sweep
  measured 1.633x on changed cells and 0.974x in the 4097-token control.
  Both wide variants produced identical sm75 SASS on CUDA 13.2. Direct
  register fragments slowed long calls to 0.34x on the initial screen.

### W3F28. Map segmented GDN gates to explicit head and token axes
- **Regime and cost law.** Composed segmented GDN projections produce interleaved BF16 a/b rows. The runtime gate uses a variable 64-bit divide to reconstruct a row and head per output. Launch a two-dimensional block whose own x-axis addresses a head, reusing the head weights across its token group.
- **Frozen prediction.** 1.20× on wide composed GDN controls for 16–48 heads. Verify non-power-of-two and odd head counts with independent a/b planes and nonzero biases.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 1.093× geometric mean over 576 GPU and shape pairs. Minimum 0.996×. Before is gdn_gating_runtime_kernel, after is the interleaved two-dimensional launch. Both time the complete pair of output planes, excluding projection.
- **Method.** CUDA Graph replays with 64 calls per sample. The H40 and H56 extension uses the exact same candidate as the initial H8–64 sweep. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | H32 T1024 in μs | H48 T33 in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 2.464 → 2.264 | 1.704 → 1.552 | 1.092× | 1.006× |
| RTX 2080 Ti | 1.779 → 1.646 | 1.431 → 1.304 | 1.085× | 0.996× |
| RTX 3090 | 1.643 → 1.510 | 1.275 → 1.170 | 1.088× | 1.001× |
| RTX 4060 Ti | 1.286 → 1.164 | 0.972 → 0.894 | 1.108× | 1.063× |
| RTX 4070 Ti | 1.141 → 1.049 | 0.951 → 0.872 | 1.102× | 1.053× |
| RTX 4070 Ti SUPER | 1.220 → 1.120 | 1.011 → 0.943 | 1.090× | 1.044× |
| RTX 4090 | 1.343 → 1.261 | 1.080 → 1.003 | 1.070× | 1.032× |
| RTX 5070 Ti | 1.080 → 0.956 | 0.922 → 0.857 | 1.116× | 1.039× |
| RTX 5090 | 1.125 → 1.029 | 0.955 → 0.890 | 1.086× | 1.040× |

- **Decision.** Apply to whole groups of eight heads up to 64, keeping at least four tokens per full CTA. The launch bounds the last token explicitly. Do not select for H33, 96 or 128. Their controls averaged 1.082× with a minimum of 0.890×, including the heavy misalignment at 33 heads.

### W3F29. Stage act-order K permutations per token
- **Regime and cost law.** A random GPTQ activation-order permutation makes each warp touch many sectors and uses each source only once. Stage one or more complete source rows in shared memory and permute there, using coalesced global loads and stores. Preserve arbitrary ldx, duplicates and output order.
- **Frozen prediction.** 1.25× for random permutations at K=2048–8192 with several full CTA waves. Check identity and partially ordered controls before admission.
- **Acceptance.** Exact outputs against independent references. Require ≥1.05× geometric mean on a GPU group in the target regime and report all measured controls. Retain the established route for any unsupported inputs or reproducible regression above 3%.
- **Observed.** 1.971× geometric mean over 1074 GPU and shape pairs. Minimum 1.001×. Before is launch_gather_k. After is the row-staging kernel over the identical K permutation. Geometric speedups by map are 2.879× for random, 1.624× for shuffles within 128 columns and 1.637× for identity.
- **Method.** CUDA Graph replays with six calls below T1024, three calls at T1024 and T2048 and one call at T4096. Only the gather is timed. Entries marked fallback use the original path and are excluded from the count. Two ABBA sweeps per cell. Each leg is the median of nine CUDA-event samples. The table shows median leg-pair means across sweeps in microseconds per sequence.

| GPU | K1024 T1024 random in μs | K1152 T1024 local in μs | Mean speedup | Minimum |
| --- | ---: | ---: | ---: | ---: |
| Quadro GV100 | 8.533 → 6.243 | 9.899 → 6.144 | 1.630× | 1.208× |
| RTX 2080 Ti | 10.573 → 9.315 | 10.381 → 8.837 | 1.329× | 1.019× |
| RTX 3090 | 5.973 → 5.571 | 6.309 → 5.507 | 1.356× | 1.001× |
| RTX 4060 Ti | 8.504 → 7.472 | 8.872 → 7.253 | 1.980× | 1.030× |
| RTX 4070 Ti | 5.779 → 5.067 | 5.909 → 4.840 | 1.982× | 1.059× |
| RTX 4070 Ti SUPER | 5.461 → 4.779 | 5.803 → 4.749 | 2.055× | 1.078× |
| RTX 4090 | 4.277 → 3.413 | 4.437 → 3.413 | 1.907× | 1.125× |
| RTX 5070 Ti | 5.349 → 3.987 | 6.016 → 3.971 | 2.157× | 1.136× |
| RTX 5090 | 3.517 → 2.856 | 3.640 → 2.944 | 2.193× | 1.200× |

- **Decision.** Stage aligned complete packets of four columns at K1024 through K8192, with at least four tokens per SM and input plus output fitting in L2. Other shapes and unaligned buffers take the existing gather. Out-of-policy controls averaged 1.447× with a 0.805× minimum. Ordered or local maps on oversized matrices can be faster on the scalar path.

### W3S41 (2026-12-28) — resolve projected shortlist IDs at the merge root

- **Regime.** DFlash2 indexed proposal heads using the generic projected
  top-16 route. Preserve the specialized Q4 head, whose ties use vocabulary
  IDs rather than local rows. Compare the group-shortlist merge plus its
  one remap per call, including calls spanning multiple chunks.
- **Counted law.** Every root merge writes sixteen local rows that the
  remap rereads and overwrites. Defer the map lookup until the final key
  is known and write global IDs once, eliminating a graph node and 128
  bytes per column. A per-chunk lookup still needs to win on wide calls.
- **Frozen gate.** Expect 1.25x on the merge and remap at 1–128 columns,
  require >=1.05x median on multiple boards with bitwise identical IDs and
  scores including tied and nonfinite logits and no repeated control loss
  beyond 2%. Check multiple map permutations and crossing the 128-column
  chunk. Projection and producer time are outside this timing.
- **Measured.** Nine boards, 1399/1440 mapped cells at >=1.05x,
  median 1.285x, range 1.007–1.803x. Single chunks reached 1.301x
  (1080/1080 at >=1.05x). The 129- and 257-column calls reached
  1.109x, with 41 misses. At 131072 projected rows median 1.242x.
  Unmapped controls were 0.982–1.020x, median 1.000x. All ID, score,
  replay and map checks passed. This measures the merge and ID conversion
  only and does not include matrix multiplication or the producer.
### W3S42 (2026-12-28) — resolve draft rows while forming verify columns

- **Regime.** Qwen DFlash (single-choice, indexed head) between argmax
  and target verification. Compare proposal remapping plus the strongest
  short verify kernel (b4cafe5d1), and the original long-column route.
  DFlash2, full or unindexed heads and host copies already own global IDs.
- **Counted law.** Every local token currently runs through a remap node
  before the next kernel reads that same result. Have one lane publish
  the mapped draft in place and the corresponding verify column together,
  including remaps beyond each request's active extent for host readback.
  The first lane also writes the anchor.
- **Frozen gate.** Expect 1.5x for the two operations at K=1–31. Require
  >=1.05x median across several GPUs, no repeated >2% control loss and
  identical drafts, IDs and positions, even at empty extents, padded tails,
  shorter head prefixes and invalid draft IDs.
- **Measured.** Nine GPUs, 1944/1944 short calls above 1.05x,
  median 1.865x and range 1.663–2.125x. K through 15 also reached 1.865x.
  Larger controls reached 1.941x (1134/1134). The entire sweep ranged
  from 1.653x to 2.230x. All IDs, draft tails, positions and map checks
  matched on repeated graph calls. These figures exclude argmax and
  target verification itself.
### W3S43 (2026-12-28) — overlap the GPU offload merge with PCIe reads

- **Regime.** The CUDA kernel adding routed CPU expert results from a
  mapped pinned FP32 mailbox into BF16 output. Test a completed response,
  a no-work notification and a delayed response at short decode widths.
- **Counted law.** Every CTA polls the same host completion word. A capped
  grid then revisits the host plane in a serial loop. Test a vector read
  per lane, fewer polling groups, and an independent prefetch of the GPU
  result without touching the host data before its system fence.
- **Frozen gate.** Expect 1.15x at a ready notification. Require >=1.05x
  median across several GPUs in the target range, exact BF16 sums, timeout
  and fence semantics preserved and no repeated control loss beyond 2%.
- Larger CTAs and vector reads scaled alike at equal CTA counts. Expanding
  the grid to prefetch the GPU vector lost up to 85%. Check whether simply
  capping the number of independent PCIe pollers achieves the gain. Compare
  2, 4 and 8 polling CTAs using the original 256 threads and read loop.
- Two and four polling CTAs serialized the reads at larger counts. Keep
  the original cap of 8192 active lanes, concentrating them into groups
  of 1024 so one PCIe notification and one system fence serve four times
  as many adds. Check ceil-divided and unaligned tails, no-work and
  delayed cases on all boards. Preserve the kernel body and arithmetic.
- Ready calls improved on Volta and Blackwell, but the no-work control
  lost 2–4% on Blackwell when 1024 threads read the sequence number.
  Leave the 256-thread launch intact. Share each poll across four values
  per lane by loading four independent 256-value stripes in one iteration,
  keeping the same control and active polling CTA cap.
- Four aligned volatile FP32 reads in one vector beat four scalar stripes
  and gave a flat idle control on the failed screen. Check the exact kernel
  on all nine devices, preserving a scalar path for partial groups and
  unaligned mailbox views. Compare the same 32 versus 8 poller groups
  with the original 256 threads.
- **Measured.** The GPU merge on nine boards with a ready pinned response
  reached 2.054x (1.218–2.713x), 495/495 above 1.05x. One token reached
  1.967x and sixteen tokens 1.672x. Idle controls reached 1.025x (0.994–
  1.073x), fourteen below parity. Every BF16 value and guard matched.
  A two-block cap alone dropped to 0.257x and a 1024-thread CTA hit the
  idle regression gate. Four scalar stripes reached 1.819–1.838x on the
  final screen against 1.966–2.155x for packet loads. No CPU work timed.
