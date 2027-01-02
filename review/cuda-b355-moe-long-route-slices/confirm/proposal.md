### Form long prompt slot maps with register-resident CTA offsets

- **Regime.** Long MoE prompts with 32K–64K assignments.
  The windowed plan rereads all IDs in each of 32 CTAs. A prior
  segmented experiment serialized global scratch updates and
  lost. A separate proposal votes on up to 32768 assignments.
- **Prediction.** Retain 64 local prefixes per expert in registers,
  write each tile base once, and let the last CTA absorb a tail.
  Hold all local assignments, warp ranks and expert ids across
  the prefix barrier. Reuse disjoint slot_of segments. Compare
  1024 and 2048 assignments per CTA and include the vote variant
  as a baseline for its own widths. Target 3x above 48K with
  broad fan-in and a full expert pool.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.

- **Revision.** Avoid a serial per-expert job loop under
  concentration. Publish a job from its own first assignment
  and store expert metadata in the rest of the tile's slot map
  until scatter. Use double tiles beyond 65K assignments.
  Include held-out prompt windows to 131072 assignments.

- **Long resident prompts.** Compare an even split over up
  to 64 CTAs with the previous tail-absorbing scheme. At
  16384–32768 resident tokens a regular job loop would
  serialize many tiles belonging to a single busy expert.
  Target 3× at these lengths with eight or sixteen picks,
  retaining full count and index widths for every job.

- **Confirmation.** Keep tail absorption with 4096 or 8192
  rows per block over 131072 through 524288 assignments. Sweep
  all 8, 16, 32 and 64 job widths at every distribution, with
  8, 12 and 16 distinct picks and tripwire tail shapes. Confirm
  on unseen routes and real assignment counts. Compare both
  route maps, all job metadata, guards and ticket reset.

- **Register pressure.** The 8192-wide tail CTA spilled on
  Ampere. Divide the prompt into exactly 64 segments with at
  most one extra assignment in any segment. This reserves four
  words per expert at the 131072-assignment floor and leaves at
  most 16 ranks per thread at the ceiling. Test a packed local
  ID and rank as well as separate registers. Retain the same
  width and distribution matrix. Target 3× on the full matrix.

- **Final rule.** No compelling benefit from packing two
  registers into one after balancing. Keep the simpler
  separate registers. Recheck all lengths and widths plus
  non-power-of-two experts, unseen random data, additional
  uneven segment boundaries and the largest real 32K prompt.
  Target 3× at T=32768, include 16384 rows as well.
