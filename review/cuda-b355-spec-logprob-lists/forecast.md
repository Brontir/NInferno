### Merge bounded per-group alternatives for a narrow speculative readback

- **Regime.** Explicitly requested 2 to 5 alternative raw logprobs on 1 to 16 speculative
  columns and finite BF16 vocabularies at 131072 through 262144. Include larger grids, larger
  ranks, short vocabularies, ties, NaN and infinity controls.
- **Counted law.** The present top-three-per-stripe approach has a certified fast path and
  sometimes falls back to multiple 1024-thread passes. For K of 2..5 partition the warp tree
  into 8 or 4 exact subtrees, each returning K ranked ids and two FP32 accumulators. The request
  output can store those ids directly. A last warp merges the lists by id and score while
  completing the original normalizer tree. Keep the prior zero and singleton routes.
- **Prediction.** Aim at 3x for small alternate counts through more independent CTAs, especially
  in difficult rank layouts. The second launch may offset this gain.
- **Check.** Check every used id, value and sampled probability exactly across both routes.
  Confirm all against an independent CPU FP64 oracle, test extreme and repeated scores,
  clustered winners and dirty guards. Require exact results and a conservative gain of 5% across
  the primary grid on at least two GPUs. Reject repeatable control regressions above 2% in the
  aggregate. Report slower cells and controls separately.
