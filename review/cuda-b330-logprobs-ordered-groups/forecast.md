### Parallelize narrow raw log probability records by original warp

- **Regime.** MTP and DFlash static raw logprob requests of zero or one alternative, 65536 or
  more tokens and up to 16 drawn columns. Leave device configurations, higher alternative
  counts, smaller domains and wide groups on their current path.
- **Counted law.** Split each 1024-thread online log-sum-exp into eight 128-thread blocks
  preserving logical lane ids, accumulation and merge order. The first two cross-warp offsets
  form disjoint clusters. Keep their results in otherwise unused record slots, then finalize
  them with one warp in a second launch. No global allocator and no additional arena
  reservation.
- **Prediction.** Expect more than 25 percent on wide heads with a few columns. Verify cost of
  the second launch at 16 columns. Check the unchanged multi-alternative path including the
  pending lane ranking work.
- **Check.** Compare sampled and requested values, ids and counts bit-for-bit against the
  original. Check guard records, signed zeros, non-finite rows and ties against an independent
  host ranking and FP64 log-sum-exp. Scrub used scratch slots before publishing. Require exact
  results and a conservative gain of 5% across the primary grid on at least two GPUs. Reject
  repeatable control regressions above 2% in the aggregate. Report slower cells and controls
  separately.
