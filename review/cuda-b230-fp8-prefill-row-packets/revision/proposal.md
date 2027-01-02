### Flatten contiguous FP8 block packing and fold positive maxima in hardware

- **Regime.** FP8 B128 prefill with a single G128 activation pack per call.
  One warp consumes precisely 128 values. With a dense source and destination,
  that warp already knows all its addresses. Pitched input keeps row arithmetic.
- **Prediction.** Direct offsets plus a warp magnitude fold should reduce launch
  cost by 15–35% before saturating memory bandwidth. Include pitched rows,
  tails, exceptional inputs and large working sets.
- **Acceptance.** Byte check every code and scale, guards, zeros and nonfinite
  inputs versus stock, plus a CPU oracle on finite data. Require a 5%
  win on two devices, with a second seed and a stock self-race. Include
  weak cells and avoid changing dispatch on a repeatable regression.

### Stage generic FP8 row packets once across the scale barrier

- **Regime.** Generic FP8 row-scaled prefill, a CTA per activation row, on
  Blackwell. The peak and codes currently read the same row in two loops.
- **Prediction.** Retain 64-bit packets in registers at bounded depths.
  Hardware magnitude folds shorten both reductions. Expect 20–50% smaller
  pack times on rows up to 16 Ki values. A fold-only control separates
  peak reduction savings from source traffic.
- **Acceptance.** Byte check every code and scale, guards, zeros and nonfinite
  inputs versus stock, plus a CPU oracle on finite data. Require a 5%
  win on two devices, with a second seed and a stock self-race. Include
  weak cells and avoid changing dispatch on a repeatable regression.

### Stripe one G64 I8 pack over eight lanes

- **Regime.** For generic G64 I8 prefill, every source thread reads 128
  bytes at token-strided addresses and materializes 64 conversions. A lane
  can produce two words of the K permutation from one contiguous packet.
- **Prediction.** Eight lanes per group plus a DP4A sum should cut pack
  cost by 25–55%. Try the existing CTA grid and a larger one for latency.
  Keep padded token groups, ordered scales and all signed sums exact.
- **Acceptance.** Byte check every code and scale, guards, zeros and nonfinite
  inputs versus stock, plus a CPU oracle on finite data. Require a 5%
  win on two devices, with a second seed and a stock self-race. Include
  weak cells and avoid changing dispatch on a repeatable regression.
- **Follow-up.** Confirm FP8 B128 and the larger I8 grid on unseen shapes
  and a fresh seed. FP8 row packets showed losses with early loop exits
  at large K. Compare predicated loads and stores, including 512-thread
  rows where a CTA needs more than four packets per lane.
