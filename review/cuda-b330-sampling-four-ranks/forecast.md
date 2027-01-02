### Reduce short sampling tiles to 4 survivors per warp squad

- **Regime.** Ordinary and speculative partial ranking. Both compact BF16 and adjusted FP32
  keys. Covers full rows with support two to 4. Mostly empty masks, singleton, larger widths,
  and the existing short adjusted speculative branch are controls.
- **Counted law.** The same sixteen-key network sorts excess ranks and joins all eight warps
  three times. Narrow the retained runs before the first merge. Four-key runs then fit into one
  warp and eight-key runs fit a single pair per lane. Finish with one CTA join. Keep the
  existing adjusted speculation helper as an independent control.
- **Prediction.** Expect more than fifteen percent for the targeted fixed support. Verify with
  all other caps still in the same production entry points.
- **Check.** Check every active key and untouched workspace slot against CPU ordering and the
  incumbent. Include both routes and tails, ties, NaNs, signed zeros, sparse and random masks,
  bias and prefix counts. Require exact results and a conservative gain of 5% across the primary
  grid on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate.
  Report slower cells and controls separately.
