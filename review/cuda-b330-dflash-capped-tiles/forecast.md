### Fuse soft-capping into the complete multi-wave DFlash ranking grid

- **Regime.** Dense DFlash draft blocks with at least 512 full 4096-token tiles across all
  columns. Include uncapped and smaller launches as controls.
- **Counted law.** The first screen found a crossover at small grids, and register pressure on
  ordinary uncapped heads. Specialize the tile transformation at compile time. Require enough
  independent tiles to amortize the extra FP32 work. Keep smaller or uncapped launches on the
  prior kernel. Cap and BF16-round before any comparison or exponential.
- **Prediction.** Expect more than twenty percent on large draft slabs by avoiding an extra read
  and write of all logits. Check both cap and scale combinations for all architectures.
- **Check.** Check every weighted candidate and probability bit and independently sort
  transformed BF16 scores on CPU. Exercise remapping, NaN, negative infinity, odd lengths,
  guards and counters. Check small and uncapped controls separately. Require exact results and a
  conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
