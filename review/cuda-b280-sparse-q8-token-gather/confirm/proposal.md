### Fan out an activation row once for several Q8 expert assignments

- **Regime.** The Q8/Q8 prompt route still materializes its BF16
  gather between the index calculation and gate/up. It rereads
  each token eight times, once per assignment. Every CTA publishes
  just one inverse index and waits for a dependent metadata load.
- **Prediction.** Share a 16-byte source packet across two, four
  or eight ranks and publish their output slots together. Vary the
  number of warps that cover a source row to avoid starving a short
  prompt. Expect 10–30% shorter gather on partial and full batches.
  Preserve the inverse map and every activation bit.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** Four ranks over 64 threads won when the existing
  gather was busy and the materialized rows fit in L2. Beyond L2 the
  store traffic dominates. Test narrower and wider CTA configurations
  and read the aligned rank metadata as packets of four integers.
  Keep a 64-thread scalar version in the same comparison.
- **Confirmation.** One warp per 256-feature strip gave the
  best sustained results when processing all eight ranks together.
  Freeze this strategy only for a grid with at least two tokens
  per SM and input plus packed output consuming at most half L2.
  Use the original gather for the remaining regimes. Probe both
  sides of these limits and a varied set of routing patterns.
- **Bound revision.** The cold-destination check lost repeatably
  near half L2 on one Ada board. Halve the upper bound. Recheck
  rotating both arrays and the destination separately across the
  interval from 2 SM-count tokens to one quarter L2. Retain the
  half-cache and beyond-cache rows as controls.
