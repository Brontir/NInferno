### Turn one-block prompt assignment plans into stable warp histograms

- **Regime.** Standalone plans between a short fused call and the
  long window algorithm count assignments in atomics, revisit each
  id, then advance per-warp offsets as they publish slots. The wide
  counter scan needs another prefix for job offsets.
- **Prediction.** Give a lane exactly one assignment. Vote once for
  each distinct id within its warp, retain the rank in a register and
  publish each warp's count from its leader. Scan the counts into
  non-overlapping 16-bit slot and job fields. Compare publishing jobs
  from their first assignments with a per-expert loop. Expect 15–40%
  faster standalone plans across 128–512 experts and 136–1024 assignments.
  Include exact ties, skew, partial tiles and ticket clearing.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** Avoid a 1024-thread launch after losses at 513–
  1024 assignments. Publish jobs directly from the assignments that
  own their first slots for grids up to 512 experts and 512 assignments.
  Check the 128/256/512 boundaries, new fan-ins and fallback controls.
