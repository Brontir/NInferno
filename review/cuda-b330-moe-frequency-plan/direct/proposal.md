### Replace quadratic miss ranking with a frequency prefix

- **Regime.** Independent staging without a fetch or carried slots.
  With hundreds of active experts each miss compares its count with
  every expert. The current fast path only changes the tie predicate
  for whole tiles, leaving the full quadratic comparison matrix.
- **Prediction.** Reuse the dead expert counts as 128 score bins by
  32 warp positions. Each byte holds at most 32 votes. Collapse
  four bytes per integer dot and prefix the score bins once.
  A warp vote restores stable order within each warp. Preserve full
  comparisons for saturated bins. Expect at least 30% savings over
  512 active experts. Screen smaller and very concentrated calls.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Confirmation.** Beyond 127 assignments per expert the saturated
  scores often need the full comparison anyway. Use the histogram
  when the compact list spans a second CTA-sized group of experts,
  with at least one warp of misses and at most half the score range
  on average. Recheck skew, saturation and nearly full caches. Include
  the unchanged alternatives in the reported controls.
- **Revision.** Extra code inside the existing kernel cost about
  two percent even when the histogram was disabled. Use a separate
  kernel for prompts above 256 experts with at least one assignment
  and at most 64 per expert on average. Remove compaction and give
  each expert its own thread. Probe concentrated and held inputs
  and both edges of the dispatch. The original implementation
  serves all other calls.
