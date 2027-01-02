### Prune sampler runs at the first adequate width

- **Regime.** Partial sampling kernel over BF16 row tiles, requested top-k from 2 through 16.
- **Counted law.** For two oppositely sorted lists of length 16, each lost comparison already
  has sixteen keys ahead of it. Discard these early, reduce the half-warp survivors into sixteen
  warp winners and continue with the usual merge tree. This saves five compare-exchange layers
  per input and shrinks intermediate lists.
- **Prediction.** Expect 8 to 20% off the complete partial kernel for small supports, including
  adjusted rows. Measure the effect on larger supports too.
- **Check.** Check every retained key and final token, compare tile leaders to a host ordering,
  and include tied scores, bias, tails and controls at 1, 20, 32, 33 and 64. Require exact
  results and at least 5% paired speedup on multiple GPUs in the stated regime. Report slower
  cells and controls separately.
