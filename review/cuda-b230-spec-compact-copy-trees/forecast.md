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
