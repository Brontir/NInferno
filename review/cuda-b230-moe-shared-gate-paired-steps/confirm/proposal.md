### Transpose an eight-token BF16 shared gate to hold two K splits in one MMA

- **Regime.** A generic one-row shared gate at 5–32 tokens still maps
  the weight to the 16-row side of an MMA. Only one row of the fragment
  contributes. Eight or fewer tokens fit in half of that operand.
- **Prediction.** Put the activations into two eight-row groups for
  adjacent K splits and their weights into the first two columns. This
  halves MMA and warp count for a slice, while keeping the two original
  ordered reductions. Eight ranks of eight splits fit one CTA instead of
  a cluster. Expect 10–20% on CTA schedules and 25–45% on clusters.
- **Acceptance.** Compare like for like on each schedule. Require 5%
  or better on multiple GPUs with independent confirmation. Verify
  nonfinite inputs, incomplete turns, dyadic FP64 dots and every width
  from five to 32. Preserve PDL and the earlier short-call paths.
- **Revision.** In the screen, moving the wide DSM schedule into one
  CTA lost on some widths. Leave that schedule entirely alone. For
  the one-CTA schedule, target complete split pairs. Pack the two
  warp results as float2 and omit the partial-pair checks. Compare
  an unrolled loop, complete-round specialization, and a dynamic
  early stop. Require an improvement in the one-CTA regime and
  preserve all odd-split widths.
- **Confirmation.** On native BF16, choose the complete-round
  specialization where it applies, otherwise the dynamic loop for
  even split counts. Check all tokens from 5 to 32 at every K step
  for correctness, including the stock fallback for an odd split
  count. Use a new seed, keep the 5% threshold.
