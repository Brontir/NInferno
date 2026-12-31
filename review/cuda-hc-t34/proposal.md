### Distribute a Q8 Up reducer over fewer lanes

- **Regime.** 048759623, AP rank 256, 2048 hidden channels,
  Q8 Down and Up, Combine, four slices per stream, T3–4.
  Only the non-early path currently folds the reduction in Up.
- **Counted law.** Every live column consumes 128 threads running
  two independent FP32 rows each. Four columns need sixteen warps,
  allowing only 32 CTAs. Four rows per thread need eight warps,
  leaving 64 CTAs. Float4 loads collect all four rows with the same
  issue count at the cost of more registers. Every scale still
  reduces a full group of 32 by its unsigned maximum. The values
  are unchanged. Compare against pairs walking the column twice,
  and smaller tiles walking four rows per thread twice. Doubling
  active CTAs also doubles redundant Down traffic and can be costly.
- **Prediction before timing.** Expect 1.06–1.28× over the published
  T3–4 route in isolation if the shorter CTA hides the reduce
  and Up latency, 1.01–1.12× in an 83-layer graph. Expect the
  four-warp tile to lose where occupancy already covers the device.
- **Acceptance.** Keep Q8 data, IMMA and floating-point order
  identical. Require byte comparisons of all outputs, independent
  scalar checks, and ≥1.05× isolated improvements against the fastest
  of the current route, preceding stock and separate reduction at
  both T3 and T4 on at least two GPUs. Require a positive chain
  result and repeat on a new seed before proposing any change.
  T1 and T2 are stress controls. Exclude early-launch builds.
