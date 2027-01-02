### Store a masked tile using BF16 order through the final vote

- **Regime.** Partial sampling for ordinary decode and speculative verification, mask-only
  columns with half the bits set or a full mask. Support 5 through 64 and 131072 through 262144
  logits.
- **Counted law.** A pure mask cannot change any score except to minus infinity. Keep the
  existing compact BF16 order at all support sizes. An earlier multi-rank-only variant slowed
  the singleton control by 5% on one GPU. For a singleton use a 32-bit block vote on the same
  pair of keys as the unmasked ordinary sampler instead of widening to FP32 keys.
- **Prediction.** Expect 15 to 35% lower time on dense masks. Independently test singletons,
  sparse masks, bias and no mask. The empty-tile path is independent of this change.
- **Check.** Check every active key against the original and a host partial sort, including both
  NaN signs, signed zero, incomplete tiles and padding bits, counters and workspace boundaries.
  Test both samplers separately and with the preceding empty-tile patch. Require exact results
  and a conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
