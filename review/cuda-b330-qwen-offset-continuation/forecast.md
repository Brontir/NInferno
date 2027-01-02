### Save Qwen ordinary continuations in the terminal offset RMS kernel

- **Regime.** Qwen3.5-family ordinary decode, excluding Qwen4 carried states. Pair-aligned
  contiguous BF16 rows of even width 512 through 8192, batches 1 through 8 with indexed
  continuation slots.
- **Counted law.** The terminal offset RMS writes a frame and a later scatter re-reads those
  bytes after head projection. Use the existing pair kernel with another output type so a
  rounded pair reaches both the frame and the continuation store directly. Preserve the active
  reduction tree and one indexed row per request. No extra block and no workspace.
- **Prediction.** Expect more than thirty percent from removing the scatter node. Compare to the
  real offset RMS dispatcher including the short 5120 route and the strongest scatter. Keep
  unaligned and odd width controls.
- **Check.** Compare all result bits and all unselected slots against the two production
  launches, check host RMS and indexed destinations plus canaries. Vary epsilon, row alignment,
  widths and order. Require exact results and a conservative gain of 5% across the primary grid
  on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate. Report
  slower cells and controls separately.
