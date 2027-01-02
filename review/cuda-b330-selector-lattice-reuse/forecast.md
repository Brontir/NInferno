### Reuse quantized lattice successors immediately and native ones from 128 pairs

- **Regime.** DFlash2 lattices with matched Q8 or GGML Q4_0 codebooks under 128 predecessor
  pairs, and with BF16 books between 128 and 383 pairs. Other sizes are controls.
- **Counted law.** With tiny BF16 grids the extra occupancy of staging outweighed reuse. Keep
  this route below the existing quantized boundary of 128 pairs. For statically quantized books
  eliminate the repeated decode even on small grids. Keep dynamic readers and the existing
  paired reader elsewhere.
- **Prediction.** Expect more than fifteen percent for both active codec categories. Require
  control neutrality across both the small BF16 route and larger paired grids.
- **Check.** Check every probability and id bit against the stock dispatcher including its
  original pair cutoff. Check double precision host dequantization, candidate sets, guards and
  total probability. Include dependent, capped and noised draws. Require exact results and a
  conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
