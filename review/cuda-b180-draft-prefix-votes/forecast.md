### Elect only draft ids that can affect the two token stripes of a warp

- **Regime.** Speculative partial sampling with count-based penalties at K=7 through 15, with
  two resident tokens per lane and positive temperature.
- **Counted law.** In a vocabulary of 131072 through 262144 tokens a warp sees only 64 ids. For
  a uniform 15-step history, fewer than one warp in a hundred needs to adjust either count. Read
  one prefix id in each of the first K lanes and ballot matches in the two stripes. Visit the
  set bits, preserving duplicates and adding any own side token as before.
- **Prediction.** Expect 8 to 20% off the full partial kernel when presence or frequency
  penalties are active. Report shorter lists, repeated-id collisions, bias-only and raw controls
  separately.
- **Check.** Check exact partial keys, including rankings of tied and repeated tokens and
  inactive columns, a host reference for count scores, and the complete verifier state. Require
  exact results and at least 5% paired speedup on multiple GPUs in the stated regime. Report
  slower cells and controls separately.
