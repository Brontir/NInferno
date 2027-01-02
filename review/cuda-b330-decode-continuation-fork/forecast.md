### Fork the ordinary decode hidden to frame and continuation in one tiled copy

- **Regime.** Shared ordinary decode with contiguous BF16 normed states, 16-byte alignment,
  widths divisible by eight and short decode batches. Check incomplete packets and offset views
  as controls.
- **Counted law.** The Program copies hidden for the head and later reads those bytes again to
  save each row in the continuation bank. Read each 16-byte packet once and store both the frame
  and the corresponding bank packet on one stream before the head. No scratch, permutations, or
  reduction.
- **Prediction.** Expect more than fifty percent from eliminating a copy node and an extra
  source read. The candidate must beat the D2D graph node plus the incumbent scatter, including
  small rows.
- **Check.** Bitwise host verification of both outputs, untouched destinations and sentinels.
  Check indexed permutations, disjoint rows, BF16 payloads and activation boundaries. The cost
  of the head is excluded from both arms. Require exact results and a conservative gain of 5%
  across the primary grid on at least two GPUs. Reject repeatable control regressions above 2%
  in the aggregate. Report slower cells and controls separately.
