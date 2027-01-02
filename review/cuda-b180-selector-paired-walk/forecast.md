### Walk two transition columns per warp instruction

- **Regime.** Selector lattice path reconstruction at five to fifteen steps, up to eight
  independent sequences.
- **Counted law.** A transition table row holds sixteen ranks. One warp can fetch adjacent rows,
  write both probability vectors together and assign one lane per final draft id. This removes a
  dependent id shuffle per step and replaces sixteen scalar stores with one coalesced store.
- **Prediction.** Expect 15 to 30% off the existing path kernel on the routed suffix. Compare a
  staged and a streamed version to guard against longer register lifetimes.
- **Check.** Time only the final path stage. Test the serial path and the exact selected
  transition probabilities for all lengths 1 to 15. Use poisoned unused ranks and keep short
  controls separate. Reject the staged version if the streamed one wins. Require exact results
  and at least 5% paired speedup on multiple GPUs in the stated regime. Report slower cells and
  controls separately.
