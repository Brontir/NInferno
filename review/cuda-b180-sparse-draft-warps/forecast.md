### Check each sparse draft with a dedicated warp

- **Regime.** Sparse DFlash2 acceptance at 5 through 15 draft steps, target support through 32
  and 16 proposal ids.
- **Counted law.** One lane per step currently serializes up to 32 target reads and 16 proposal
  reads from different columns. The finishing CTA contains at least 16 warps. One warp per step
  can look up both probabilities in parallel. The earliest failed acceptance still determines
  the first rejected position and the final warp keeps its existing correction calculation.
- **Prediction.** Expect 10 to 30% off the grouping and acceptance kernel for sparse
  verification with target support 20 or 32. Report shorter supports and extents separately.
- **Check.** Compare all distribution and token bits, states and counters. Check the accepted
  prefix and terminal membership independently, poison unused columns and check deterministic
  rejection cases. Require exact results and at least 5% paired speedup on multiple GPUs in the
  stated regime. Report slower cells and controls separately.
