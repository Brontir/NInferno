### Read packed BF16 pairs in the top-16 stripe search

- **Regime.** DFlash2 proposal logits, at most 32 columns and a vocabulary of 131072 to 262144.
- **Counted law.** A stripe on each lane advances by 512 words. Group two adjacent rows into one
  word and keep the two highest scores with the row within the stripe. The second-best
  certificate still detects every stripe needing a rescan. Halve load and loop instructions.
- **Prediction.** Expect 8 to 25% below the current top-16 kernel for aligned columns. The
  rescan cost can dominate colliding maxima.
- **Check.** Compare ids and original BF16 values with a full host order including NaN, signed
  zero, repeated scores, strided collisions and odd tails. Benchmark natural and colliding
  stripes separately. Require exact results and at least 5% paired speedup on multiple GPUs in
  the stated regime. Report slower cells and controls separately.
