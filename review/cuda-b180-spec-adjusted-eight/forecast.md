### Prune adjusted speculative tiles to eight keys inside each warp

- **Regime.** Adjusted speculative partial lists of 2 through 8 entries. The standalone one-warp
  merge left the complete CUB sort as the critical path.
- **Counted law.** A warp starts with two keys per lane, 64 keys altogether, of which 56 can be
  discarded. Sort two oppositely directed runs of eight per subwarp, prune each bitonic run in
  half, exchange the top eight across the warp and store only eight entries. The same truncated
  merge finishes the eight warp outputs in one warp. This avoids the full warp sort and the
  serial rank election together.
- **Prediction.** Expect 12 to 30% on full adjusted speculative partial calls at cap two, five
  and eight. Measure singleton and wider paths separately. Use the same groups for count
  penalties and bias.
- **Check.** Check exact partial keys including poison, ties and tail padding, host rankings and
  verifier states on distinct and repeated prefixes. Reproduce independently of the ordinary
  sample tile change. Require exact results and at least 5% paired speedup on multiple GPUs in
  the stated regime. Report slower cells and controls separately.
