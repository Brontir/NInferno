### Fold sparse routed reduction into the shared Q8 projection

- **Regime.** The Q4 and Q8 sparse prefill routes compute a
  weighted sum over all eight expert outputs in FP32, round-trip
  the full tensor, then perform a shared 512-wide down projection
  with its residual epilogue. Small slices also have few down CTAs.
- **Prediction.** Give a warp 32 output features for eight tokens.
  Decode the shared weights into MMA registers. Transpose the
  accumulator locally so that each thread can reduce the eight
  prior BF16 routes over one contiguous packet and immediately
  apply the residual. Expect 30% savings in shared down plus
  reduction below 128 tokens. Check larger saturated grids.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** The warp projection won on the first token
  groups but each scale was still fetched four times. Give a
  lane eight consecutive scales from one row and exchange them
  within each quartet of neighboring lanes. Compare two stage
  counts and one or two warps per block.
