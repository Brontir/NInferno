### Replace repeated full-ID scans by a balanced window prefix for long MoE plans

- **Regime.** The window planner rereads all assignment IDs in
  every CTA. Long prompts reach 32 replicated scans. Only the
  prefix at the start of each tile must cross tile boundaries.
- **Prediction.** Split 8K–64K assignments into balanced ranges.
  Count one range per CTA, scan experts over ranges, then scatter
  in stable order. Store each range summary in the range's unused
  inverse-map space, reusing it for output after the final barrier.
  This adds two launches but makes the scans local. Compare 256
  and 512 lanes against the actual window dispatcher, including
  smaller prompts as negative controls. Expect over 20% at 32K.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** Extra launches and the serial prefix over ranges
  lost to the existing windows. Keep one launch and the side count
  scans. Pack the total and the prefix of external sources in one
  counter. Assign the local window once, let each lane retain its
  same-warp rank, and publish jobs from their owners. Compare 512
  and 1024 assignment tiles. Probe up to 32768 assignments.
- **Confirmation.** Give each 512-thread CTA one contiguous
  assignment tile. Avoid the startup penalty under sixteen CTAs
  and keep external scans capped at 64 tiles. Check both ends of
  8192–32768 assignments, skew, sparse tail warps, fan-ins from
  one to 32 and expert counts crossing 128 and 256.
- **Production widths.** Revisit the same code at 16, 32, 64
  and 128 jobs columns including the wide W4A8 and A4x2 launches.
  Include independent IDs at a new seed, exact 256-by-8 and
  512-by-10 routing shapes, and both sides of the range.
