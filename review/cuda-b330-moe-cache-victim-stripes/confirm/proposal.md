### Merge bounded victim lists for short cache misses

- **Regime.** Cache admission in offloaded decoding and prefetch.
  The planner compares each unprotected slot against every slot
  even for one cold expert. The full rank costs quadratic work
  in cache size even after the existing tiled tie optimization.
- **Prediction.** For up to 16 misses, keep at most that many
  candidates from each 64-slot stripe, then rank at most 256 of
  them. Expect at least 30% savings above 384 cache slots for
  one to eight misses. Check concentrated ties, empty slots, hits
  and a fully resident control. Restore mutable cache state
  before every graph so all eight calls actually replace victims.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Confirmation.** At exactly one CTA of slots, a full
  sixteen-way merge could be slower. Use stripes only above
  the CTA size. Include the first value over that boundary,
  coprime widths, held slots across the entire cache and ties.
  Preserve the old ranking above sixteen misses.
