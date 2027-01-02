### Bound DFlash2 ranking scratch by 64 partial lists

- **Regime.** Dense draft columns with at least 65536 valid tokens and no more than 32 columns.
  Small heads, larger batches and arena shortages retain direct selection.
- **Counted law.** The first wide-range trial cut draft ranking cost but lost at 64 columns on
  smaller domains. Cap active list storage at 8192 bytes. Halve the parallel range count as the
  independent columns double. Use one extra kernel and no allocator call outside the existing
  arena. Each discarded row has at least sixteen winners ahead of it within its own range.
- **Prediction.** Expect more than twice the speed on large domains in small batches. Keep the
  aggregate exact across displaced and odd-stride views.
- **Check.** Verify host top sixteen, cutoff ties, NaN and signed zero payloads, all maxima in
  one range, padded and displaced views and unchanged score storage. Exercise smaller domains,
  the active list budget and the arena fallback. Require exact results and a conservative gain
  of 5% across the primary grid on at least two GPUs. Reject repeatable control regressions
  above 2% in the aggregate. Report slower cells and controls separately.
