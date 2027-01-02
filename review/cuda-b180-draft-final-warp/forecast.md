### Gather the winning draft rows in one warp

- **Regime.** DFlash, Gemma and MTP draft top eight. The final block holds up to 256 lists of
  eight, one list per thread.
- **Counted law.** The block currently lets each thread scan eight winners and uses a variable
  rank to index its own list. Gather the eight original row slots in the final warp instead.
  Drop that per-thread dynamic index and the last cross-warp handoff. Preserve the existing sum,
  noise and adjustment order.
- **Prediction.** Expect 5 to 15% off the full draft kernel including the last CTA on sampled
  columns, with id lookup costing extra where present.
- **Check.** Audit token ids with a host top-eight oracle, compare all three outputs bytewise
  with the current kernel, preserve arrivals, and include greedy and noise plus bias cases.
  Require exact results and at least 5% paired speedup on multiple GPUs in the stated regime.
  Report slower cells and controls separately.
