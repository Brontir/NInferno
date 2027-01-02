### Admit CPU mailbox runs in priority order by parallel prefixes

- **Regime.** The current CPU mailbox path ranks expert misses in
  parallel, then one thread walks all misses to fit the 64-entry
  mailbox and walks them again to assign copies. Neither walk
  currently uses the parallel rank order for placement.
- **Prediction.** One warp can consume a whole batch of entries up
  to a failed reservation. Resume immediately after the failure,
  allowing later smaller runs to fit the remaining space. Compact
  all non-CPU misses together using a CTA scan and place them in
  cache and staging in parallel. Expect 30% savings when at least
  32 misses remain. Include mapped host activation traffic.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Confirmation.** Give the mailbox its own planner instantiations
  to avoid changing other callers. Apply the prefix only after the
  parallel sort at 16–256 misses. Revisit with new IDs, six and
  nine planes, different activation footprints, shares from zero to
  the full bus, control counts, and correctness cases with free
  cache slots. Preserve both the CPU sequence and admission order.
- **One-warp threshold.** The short sorted case at 16 misses
  occasionally lost to serial placement with large transfers on
  a 5080. Keep parallel placement for at least one full warp
  (32 through 256 misses) and retest that boundary independently.
