### Flatten contiguous NVFP4 group addressing ahead of the A4 projection

- **Regime.** The shared A4 quantizer feeds NVFP4 prefill in linear,
  attention, shared-gate, GDN and sparse-expert projections. In
  row-major layout with matching strides both inputs and outputs
  are flat, but every task pays a runtime division. Tiled scales
  require coordinate reconstruction and defensive padding.
- **Prediction.** Specialize contiguous streams, expose smaller CTAs,
  and compare packed BF16 group peaks against the serial FP32 max.
  Test a compensated reciprocal as a separate arm to distinguish the
  effect of the address generation from the rounding algorithm.
  Expect 10% or better for short contiguous activations. Confirm with
  strided rows and tiled layouts as controls, including padding.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple Blackwell GPUs and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** Use 128 threads and the original pack_a4_group
  byte for byte. Preserve its normalization and leave the arithmetic
  variants as independent experiments. Confirm random contiguous
  and pitched rows, the TMA scale layouts, partial tiles and signed
  midpoint neighborhoods, plus a rotating-buffer run.
