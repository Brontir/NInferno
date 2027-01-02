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
- **Concentrated controls.** Eight hot experts at short lengths can
  regress even with a large expert bank. Use a single warp of live
  IDs for very concentrated calls and spread their output planes
  across the block. The ordinary histogram remains available for
  distributed loads. Probe one, eight, 16, 32, 33 and 64 active IDs
  in addition to random and repeated traffic.
- **Saturation and spread.** When only 33 routes touch the bank,
  the histogram crossover is still too early. Stay on a compact
  list below half the original planning CTA, the same crossover
  stock uses for plane-parallel publication. Compact by warp and
  use four lanes per rank. Confirm with distinct top picks within
  each token, concentrated, balanced and skewed. Include 127 and
  128, null planes, the old controls and held slots.
- **Dispatch boundary.** Near a single assignment per expert
  and a very small live set, the larger CTA can lose to stock.
  Give it at least four assignments per expert on average. Test
  both edges, including the first covered count, with fresh picks.
- **Resident case.** A nearly full short list with all experts
  resident lost 7.6% on one Ampere and 5.6% on another at the
  lower boundary. When every request hits, skip all compact rank
  work and both scratch barriers. Recheck the same boundary.
