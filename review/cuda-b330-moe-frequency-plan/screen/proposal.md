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
