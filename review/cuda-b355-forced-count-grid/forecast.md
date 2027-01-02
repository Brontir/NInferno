### Submit forced-token count updates in one grid for active lanes

- **Regime.** Thinking-control append in EngineCore and ProgramImpl with four to eight counted
  slots, one to 64 forced ids per row and penalties active. Report one to three lanes and longer
  spans separately.
- **Counted law.** The host already uploaded row-major forced ids and validated unique request
  membership. Issuing the same tiny scatter once per active member serializes its launch
  latency. Pass the compact list of row and committed-lane pairs by value. Assign one warp per
  short row and use an ordinary grid for extended spans. Keep the existing scalar launch when
  just one member wants token counts.
- **Prediction.** Aim for at least 3x on multi-lane thinking-control update kernels. This
  affects the count step only. A single active lane should see no change.
- **Check.** Check all counters against an independent CPU histogram including duplicates,
  padded sentinels, suppressed requests, arbitrary lane order, long spans and count replay.
  Verify one-lane equivalence and zero-active handling. Require exact results and a conservative
  gain of 5% across the primary grid on at least two GPUs. Reject repeatable control regressions
  above 2% in the aggregate. Report slower cells and controls separately.
