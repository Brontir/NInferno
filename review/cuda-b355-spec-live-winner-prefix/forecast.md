### Supply the live raw-winner prefix alongside speculative ingress

- **Regime.** Adjusted greedy verification with 256 complete 4096-row CTAs on the deployed
  speculative winner path. Include positive temperatures, full neutral columns, mixed batches,
  live prefixes of 1, 2 and half the window, replay and geometry fallbacks.
- **Counted law.** An adjusted request needs zero raw ids. An unadjusted request needs at most
  the verified chain and its side columns. The host already prepares its actual config and its
  upper bound on this prefix for each ingress. Feed this one I32 predicate instead of extra
  dependent config loads per CTA. Keep the existing temperature-only guard when no prefix vector
  is available.
- **Prediction.** Aim for 3x on entirely adjusted verification, without material regression in
  sampled or neutral controls. Measure exactly the verifier operation, excluding the extra host
  I32 per row of ingress.
- **Check.** Check every active id by independent CPU maximum, sentinels in skipped slots, and
  transitions from live to dead and back across one graph. Include inactive pointers, all
  adjustment types, negative zero, dirty targets, score ties and the unaligned fallback. Require
  exact results and a conservative gain of 5% across the primary grid on at least two GPUs.
  Reject repeatable control regressions above 2% in the aggregate. Report slower cells and
  controls separately.
