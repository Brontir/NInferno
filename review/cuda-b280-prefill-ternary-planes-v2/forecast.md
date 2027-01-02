### Gather ternary embeddings with plane-specific coverage limits

- **Regime.** Generic TQ1_0 and TQ2_0 plane-major embedding rows in long prompts with
  wide-aligned output and complete 256-value blocks. Require at least 512 full 1024-value tiles
  for TQ1 and 2048 for TQ2. Count only complete tiles per token.
- **Counted law.** TQ1 currently computes a full 64-bit index division and selects a plane
  separately for each digit. TQ2 already uses a packed quartet. A warp per block removes
  redundant address and scale calculations, but halves the TQ2 grid. A first experiment at 512
  full tiles showed TQ2 losses just above this boundary. Retain the incumbent quartet below the
  larger coverage limit already used in the other eight-value proposals.
- **Prediction.** Expect more than double for TQ1 and more than five percent for TQ2 with
  neutral controls.
- **Check.** Exercise both sides of both coverage limits, random and repeated ids, arbitrary
  trits, signed scales, unaligned output and neighboring grids with an independent CPU decoder.
  Keep the removed region visible separately. Require exact results and a conservative gain of
  5% across the primary grid on at least two GPUs. Reject repeatable control regressions above
  2% in the aggregate. Report slower cells and controls separately.
