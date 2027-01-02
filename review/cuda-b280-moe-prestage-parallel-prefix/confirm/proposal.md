### Build a prestage map using a warp scan across expert pages

- **Regime.** Above 256 experts the current planner uses a contiguous
  subrange per thread. It reads each residency flag twice and serializes
  slot table stores. The short planner only covers eight warps of experts.
- **Prediction.** Give one contiguous warp to each group of 32 IDs. Use
  a single parallel scan of warp totals across up to 1024 IDs and retain
  the resident mask until publication. Expect 10% or better on larger
  maps, in both full and partial staging banks.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** Use the parallel sum of preceding warp totals only
  in banks with 257–1024 experts. Keep a single owner of each expert
  and remove the serial expert loop. Select 512 or 1024 threads. Check
  new partial warps, held ratios, optional planes and boundary sizes.

### Transpose assignment flags for publishing larger prestaged banks

- **Regime.** The wide call reads the previous prestage map and publishes
  the active subset of its six or nine planes. Above 256 experts each
  thread serializes up to four experts and loops over their planes.
- **Prediction.** Represent activity in 32 striped words and distribute
  plane work across the full set of experts. Compare against keeping one
  word per expert and giving different IDs to every thread in a larger
  block. Expect over 10% less time at 512 experts even with counters.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** The striped atomic array did not beat the expanded
  word array. Reuse the direct publication body with one word and
  one thread per expert for 257–1024 experts. Check repetition,
  capacity, absent planes and the small-bank controls.
