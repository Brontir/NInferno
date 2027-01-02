### Fan out an activation row once for several Q8 expert assignments

- **Regime.** The Q8/Q8 prompt route still materializes its BF16
  gather between the index calculation and gate/up. It rereads
  each token eight times, once per assignment. Every CTA publishes
  just one inverse index and waits for a dependent metadata load.
- **Prediction.** Share a 16-byte source packet across two, four
  or eight ranks and publish their output slots together. Vary the
  number of warps that cover a source row to avoid starving a short
  prompt. Expect 10–30% shorter gather on partial and full batches.
  Preserve the inverse map and every activation bit.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
