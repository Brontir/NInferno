### Stage scores only once for standalone prompt selection

- **Regime.** The standalone prompt selector currently gathers each
  picked score and scale from all of a lane's candidates by shuffle.
  With 257–512 experts this is 32 warp shuffles after the tournament.
  The general case also tests expert bounds and may spill live scales.
- **Prediction.** Stage scores once per warp before rank selection,
  read the winners by ID and load only their scales. Compare against
  a direct tournament and the existing short-plan rank helpers on
  wider rows. Expect 10–30% on full-width rows with bias and scales
  and allow no change of a rank, tie, sum or weight bit.
- **Acceptance.** Compare against today's actual standalone dispatcher.
  Require a 5% improvement on multiple GPU families with a separate
  seed. Verify equal ranks, near-ties, extreme or invalid logits,
  optional bias/scales and independent host winners. Include small
  prompt tails and report any unfavorable regimes.
