### Share an activation block across four lanes on short W4A8 prefill grids

- **Regime.** The generic W4A8 and prepacked R8 producer keeps 32 FP32
  values per lane across a 32-deep floating maximum and another 32 adds
  for the integer sum. One lane produces 32 code bytes, scale and sum.
- **Prediction.** Accumulate four independent peaks or one pair of BF16
  peaks, reduce packed signed bytes by DP4A and derive the contiguous
  row offset directly. Keep the 256-thread grid and padding behavior
  unchanged. Expect 8–20% lower cost at short and medium prompt widths.
  Compare independently to a split-lane producer under similar work.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** Local peak reordering did not reliably recover enough
  time. The split-lane producer was faster until its larger grid filled
  the SMs. Compare two short-grid implementations that quantize groups
  using four lanes. Keep the one-lane producer when it fits in a CTA
  and beyond a single CTA per SM of the four-lane version. Validate
  both the unchanged grid and the alternate counted launch.
- **Confirmation.** The 1024-thread arm lost. Freeze the 256-thread
  version with one G32 group per four lanes, active only under the
  prefill profile. Check different pitches, token counts, padding,
  group-major permutations and the disabled prefill control.
