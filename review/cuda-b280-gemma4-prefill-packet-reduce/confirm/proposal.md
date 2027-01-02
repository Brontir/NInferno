### Feed Gemma 4 prefill output rows from paired metadata packets

- **Regime.** The BF16 result of each packed expert is read through
  an index permutation. Every warp in a 352-thread CTA issues the same
  eight independent index and weight requests. A partial slice can
  occupy only a handful of SMs before these dependent loads.
- **Prediction.** Read the aligned rank metadata as two packets of
  four records and assign whole warp spans of channels to blocks.
  Compare several widths against the existing single-token CTA. Expect
  10–30% shorter reductions on partial slices at 17–128 tokens.
  Keep all eight FP32 FMAs per channel in rank order.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** Four outputs per lane avoid repeated dependent
  loads in a long chain. A single token CTA with grouped metadata
  alone generally lost. The split hurts at high occupancy. Use it
  only where a CTA per token occupies at most half the SMs. Test
  around this limit with a fresh seed and also rotate the BF16
  banks over 128 MiB to expose any DRAM regression.
