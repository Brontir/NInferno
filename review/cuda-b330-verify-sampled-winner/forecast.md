### Use two complete issue groups per gated verifier CTA vlimit

- **Regime.** Positive-temperature verification with at least 256 complete 4096-token CTAs,
  under the same eight-aligned physical stride as the generic coarse winner. Include mixed
  requests, adjusted and raw greedy, offset columns and smaller grids as controls.
- **Counted law.** Retain the temperature gate. A 4096-token CTA cuts winner updates in half,
  but a short final wave hurt the earlier greedy path. Require 256 full CTAs before selecting
  it. Read one pair of packets at a time from the same lane.
- **Prediction.** Expect more than thirty percent for positive temperature. Require greedy and
  mixed batches to avoid a material loss. Keep the existing winner on insufficient parallel
  work.
- **Check.** Verify sampled scratch is preserved everywhere the guard applies. Retain the
  independent host winner scan, stale and correct ids, padded tails, graph replay with changing
  configs and nonfinite scores. Check greedy, mixed and sampled cases. Understand the crossover
  near the grid threshold. Require exact results and a conservative gain of 5% across the
  primary grid on at least two GPUs. Reject repeatable control regressions above 2% in the
  aggregate. Report slower cells and controls separately.
