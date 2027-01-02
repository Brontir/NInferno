### Rebuild host expert rows from constant plane widths

- **Regime.** CPU offload reconstructs the original GGML
  blocks for each gate/up and down row. GgmlPlanes has two
  or three planes. A tiny runtime-length copy per field per
  block is expensive, especially on 32-value formats.
- **Prediction.** Specialize only the plane reconstruction
  loop with the existing central format descriptors. Target
  3× shorter row materialization on split-plane rows with
  32 values per block. Check modern K-quant and IQ rows,
  misaligned storage and streaming input. Host measurements
  only. No claim about CPU dot products or GPU arithmetic.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Confirmation.** Reassemble rows from the configured CPU
  expert formats. Verify each result against both the host
  bytes and the real AVX2 GGML dot on the original rows.
  Measure through one dot per row as an additional control.
