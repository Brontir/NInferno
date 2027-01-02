### Keep medium-sized MoE expert output gathers contiguous by token

- **Regime.** Past the 96-CTA short-combine boundary, an eight-rank
  call uses a runtime inner bound and sends the same feature runs of
  many shuffled experts to consecutive blocks. The wider int4 data
  transfers are already present but adjacent strips are scheduled far
  apart. Larger rank counts also pay an extra tail of the rank loop.
- **Prediction.** Exchange the block dimensions of the wide kernel and
  resolve the rank count once. Preserve all eight BF16 loads per packet,
  the rank order, optional gated expert and residual. Compare the
  fixed-bound stock layout, contiguous layout and four-feature window
  as separate alternatives. Expect 10–20% shorter at medium grids and
  little gain after the expert outputs leave the cache.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
