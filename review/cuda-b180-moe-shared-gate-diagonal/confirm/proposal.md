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

- **Revised DSM approach.** A serial loop over whole virtual ranks reached only 0.92x even
  with 32 warps. The 16-way split did benefit from diagonal blocks. Use these blocks to
  fit the full eight ranks into a CTA for up to four tokens, without a loop over ranks.
  Require a 5% margin on at least two SM120a boards. Preserve exactly the two ordered sums.
  Compare a fixed two-turn loop to its one-turn specialization. Keep all losses.

- **Final two-schedule confirmation.** Use the same diagonal mapping for a single rank of
  sixteen splits and eight ranks of eight. Turing's two FP16 instructions per BF16 MMA
  make extra empty turns expensive at shorter K, so exit them uniformly. Retain the
  original single-row and cluster launches above four tokens. Include those fallbacks,
  PDL correctness on supporting hardware, dyadic FP64 checks, nonfinite cases and two
  schedule-specific comparisons. Require each selected schedule to clear the original bar.
