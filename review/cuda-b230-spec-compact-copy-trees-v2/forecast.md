### Build unbranched speculative prefixes in parallel for matching copies

- **Regime.** A speculative copy that agrees with all common drafts. Include two, four, eight,
  twelve, sixteen, twenty-four and thirty-two columns on one to fifteen drafts. Keep all
  divergent, no-copy and clipping controls.
- **Counted law.** A matching copy has no fork slot. Its transition factor at place i depends
  only on the local draft share and the local miss. Generalize the existing no-copy
  warp-per-place prefix path to use that factor, preserving the left-to-right FP32 products.
  Retain one scalar per overhanging copy position. Stage transition factors during
  normalization.
- **Prediction.** Expect lower matched-copy latency without a width cutoff and without giving up
  the competing-tree speedup. Evaluate four and eight columns separately against both the
  original and the first compact implementation.
- **Check.** Compare every row to the original and to the first proposal. Verify unambiguous
  rows with the independent FP64 test oracle. Include bounded and empty extents, exact ties and
  whole-chain bypass. Require exact results and a conservative gain of 5% across the primary
  grid on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate.
  Report slower cells and controls separately.
