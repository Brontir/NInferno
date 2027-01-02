### Reset the sliding drafter's occupied slot across every layer

- **Regime.** Qwen StateStore reserve_reset and reset of a DFlash
  state image zero a K and V slot per layer, including all cached
  padding. The planner interleaves planes of a fixed layer size.
- **Prediction.** Verify the device-only planes are regular, then
  issue one pitched fill. Include one-slot contiguous and multiple
  slots with untouched data. Target 3× on the smaller two-head
  image, expect less on DFlash2 eight-head planes. Measure full
  request to completion, including validation, using eager submits.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.

- **Confirmation.** Recheck both small and large D128 planes
  with Tensor-level slicing and neighboring slots. Use odd
  lane counts and a displaced first layer. Keep a generic
  fallback for nonuniform layer strides and oversized pitches.
