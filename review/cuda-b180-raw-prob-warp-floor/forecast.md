### Bound the candidate count with the weakest qualifying warp champion

- **Regime.** Two to twenty raw log probabilities over 131072 to 262144 BF16 values.
- **Counted law.** Each of 32 warps exports an exact best key. The requested rank among these is
  a lower bound for that rank in the block. The strongest third key in any thread bounds every
  missing key from above. Rank just the two leading entries of each thread above both cuts once
  coverage is proven.
- **Prediction.** Expect 10 to 25% off the full kernel at five and twenty alternatives. Ties and
  a single dominant stripe may fall back to a full radix scan.
- **Check.** Check exact ids, values and sampled probability bits, with a CPU FP64 oracle.
  Include forced fallback, tails, all equal logits and non-finite controls. Compare to the
  unbounded two-leader list. Require exact results and at least 5% paired speedup on multiple
  GPUs in the stated regime. Report slower cells and controls separately.
