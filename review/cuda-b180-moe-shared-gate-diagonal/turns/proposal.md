### Keep the shared gate's split-K order while reducing the number of CTAs

- **Regime.** The one-row BF16 projection of a shared expert retains the selected register-MMA
  split order. The 8 by 8 schedule uses a cluster, although the eight partial rows total 256 bytes.
  Its two cluster barriers and remote reads can dominate one to four tiles of eight outputs.
  The plain 16-warp schedule computes every token tile in full, even with one to four tokens.
- **Prediction.** Simulate the 64 logical warps of a cluster with 8, 16 or 32 physical warps
  in one CTA. Keep each rank's eight-warp fold and then add ranks in order. Expect 20% lower
  latency on the cluster schedule. For the plain schedule partition the MMA columns among
  the logical warps of a narrow call, retaining just its diagonal blocks. Expect 10% at one
  and two tokens.
- **Acceptance.** Compare against the current specialized single-row kernels for the same
  schedule and a repeat, with a geomean margin of 1.05x on two or more boards. Require all
  live bytes to agree on variable strides, row offsets and odd turns. Check exact dyadic
  inputs against a separate FP64 host dot and preserve guards. Recheck a fresh seed and
  report each loss. No claims about selecting the schedule or model throughput.

- **Confirmation.** Emulating the cluster on one CTA lost to DSM, which stays unchanged.
  The diagonal scheme won with all three plain-schedule means. Check the production branch
  with native BF16 MMA, including additional partial turns, exact dyadic strides, output
  guards, random finite inputs and the fallback at five through 32 tokens. Use a fresh
  seed. Preserve the same launch dependencies.

- **SM75 follow-up.** The plain diagonal at 1,024 values incurred six unnecessary turns,
  and Turing's FP16 conversion exposed their cost on the four-token shape (0.697x).
  Exit on a warp-uniform test before a wholly empty turn. Compare with keeping the
  body in a short loop. Keep the existing ordered sum and use the same release criteria.
