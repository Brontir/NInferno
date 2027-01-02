### Widen a padded expert input with a single cooperative copy

- **Regime.** Nemotron-H IQ3_XXS can have a 2688-value BF16 input and a gate/up
  bank of width 2816. Register-MMA experts currently copy the live rectangle,
  then clear the separate tail rectangle. This is a fixed cost even for T=1.
  W4A8, Volta HMMA and R8 paths have their own input preparation.
- **Prediction.** One tiled kernel can copy eight values per lane or write the
  padding at the same time. Avoid the second launch and the small strided
  D2D copies. Compare 128 and 256 threads per CTA. Expect at least 1.2x on
  short calls and better use of bandwidth in long runs.
- **Acceptance.** Compare against the original two CUDA operations and a repeat
  at 2688+128 and other widths and pad sizes. Require 1.05x geomean or more
  on two GPU families and no repeatable losses over 5%. Compare every byte
  to both stock and host, check guard regions, misalignment and more rows
  than the grid height limit. Hold out a seed and widths. No throughput claim.

- **Confirmation plan.** 128 threads was the stronger choice in initial runs.
  Recheck with extra widths, a fresh seed and a different set of boards.
  Include misaligned addresses in the timing sweep as unchanged controls.
- **Streaming cutoff.** A 34 MiB source and destination on a 32 MiB L2
  regressed twice (0.917x and 0.946x). Separate D2D copies can use a
  copy engine instead of evicting the two planes from L2. Retain the prior
  path whenever the combined footprint exceeds cache or its size is
  unknown. Repeat all widths and additional large calls on a fresh seed.
