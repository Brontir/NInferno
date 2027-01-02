### Read head bias four aligned entries at a time (vector)

- **Regime.** Pruned BF16 head_bar_kernel with positive bias in every request and 196608..262144
  rows. Include negative-only, absent, offset and mixed bias inputs, all rank and geometry
  controls from the first bias trial.
- **Counted law.** The first bias trial reduced time by over 3x, but had a small regression on
  some devices with no bias. Read eight separated vectors at a time and preserve scalar prefix
  and tail access. Keep the existing selection sequence to reduce register and control-flow
  impact on unbiased requests.
- **Prediction.** Target 3x for positive bias with no material impact on unbiased requests.
- **Check.** Check published norms, bars and state against the incumbent. Detect positive
  outputs by independent host scan, compare the full bias table and force unaligned tails, NaN
  and mixed requests. Require exact results and a conservative gain of 5% across the primary
  grid on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate.
  Report slower cells and controls separately.
