### Plan independent expert copies directly in expert order

- **Regime.** Offloaded MoE when cache admission and CPU splitting are
  inactive, without file fetches or carried prestage slots. The general
  one-CTA planner builds and scans a compact list, ranks each active
  miss by its assignment count and expert ID, then flattens the planes.
- **Prediction.** Give each expert a key of its count and inverse ID.
  This removes list compaction, tie branches, a second lookup of the
  expert and the flattened plane division. For up to 32 assignments also
  compare grouping IDs with MATCH and ranking the warp's leaders. Expect
  25–50% less time per plan on dense calls, 10–30% on small batches.
- **Acceptance.** At least 5% faster across two GPU families and a
  separate seed. Verify the whole writable plan, tables and counters
  against an independent CPU priority sort, including short capacity,
  ties, repeats and empty caches. Include losses and unsupported cases.
- **Follow-up.** A full expert-space rank walk regressed badly on sparse
  requests. Compact active expert keys by warp before ranking, with one
  atomic range reservation per warp. Expect work proportional to active
  experts even on skewed prompts. Time hot subsets, many repeated IDs,
  held-only and mixed cache states including narrowly underfilled CTAs.
- **Second follow-up.** The compact-key trial improved dense work yet could
  still regress with very few distinct experts. Keep the existing prefix
  scan to measure the true number of active experts on device, and enable
  direct publication only from 64 active experts. Screen the rank independently.
  The rank keeps the original unbounded integer counts. Each 16-expert
  tile fully before a tie uses >=, each later tile uses >. Only the tile
  containing the expert needs the tie comparator. Expect 10–20% gains
  from each stage separately on dense data and 25–45% combined.
- **Final fusion.** The two components separately regressed at 64 active
  experts. Reuse the stock prefix scan, then rank and publish a complete
  expert immediately in the same lane when at least half the CTA is
  active. Compare against the original planner on both sides of 128
  distinct experts and heavily skewed calls. Keep the existing consumer.
- **Confirmation.** Change the expert sets, vary slot counts and seed,
  compare complete and sparse planes, include 127, 128 and 129 distinct
  experts and calls with a single miss window. Check large and small
  active sets with stats on and off.
