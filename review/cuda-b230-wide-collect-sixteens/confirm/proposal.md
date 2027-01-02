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
