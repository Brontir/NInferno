### Specialize short MTP input rows inside one device wave mtpower

- **Regime.** BF16 embedding and hidden RMS pair for MTP decode, power-of-two widths with at
  most one CTA per SM. Longer calls, tails and unselected widths retain their existing code.
- **Counted law.** Data over all token counts showed that redundant warp reduction saves latency
  on one wave but can lose throughput on multi-wave calls. Share first-stage sums directly,
  specialize exact pass counts and keep the original reduction order. Power-of-two widths turn
  division into exact binary scaling.
- **Prediction.** Expect 6 to 13 percent lower dispatch time for short rows and no repeatable
  change on the original longer path.
- **Check.** Test 17 widths with multiple input and gain scales. Sweep the single-wave boundary
  in addition to powers of two. Require BF16 word equality with the current packed path and a
  CPU double reference within final rounding. Require exact results and a conservative gain of
  5% across the primary grid on at least two GPUs. Reject repeatable control regressions above
  2% in the aggregate. Report slower cells and controls separately.
