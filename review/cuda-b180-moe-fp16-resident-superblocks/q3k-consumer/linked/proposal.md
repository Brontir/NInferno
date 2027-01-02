### Verify the grouped FP16 copy with a consuming Q3_K gate and test a register epilogue

- **Regime.** The short-job wide FP16 gate/up of a Q3_K bank at K=2,048 and 256 experts,
  top eight, 512 channels, consumes one activation copy per token. This checks how a resident
  superblock copy interacts with the unchanged matrix stage on the 3060 cache boundary and
  other devices. Every eight or sixteen token job also spills its final registers to shared
  memory to keep the large 64-slot epilogue small, then reads them straight back.
- **Prediction.** A shorter copy is only a small fraction of the combined launch. Expect
  neutral combined results with no repeated regression over 5%. Separately compare writing
  the two or four pairs straight from registers with the prior copy in both arms. Expect
  5% or more at fewer than 16 assignments per expert.
- **Acceptance.** Compare A and R production and repeat, D the dispatched preparation plus
  the unchanged consumer, V only a short-job store change. Report all paired measurements.
  No claim of model throughput. Require all scales, packed activations, guards and the
  actual BF16 GateUp output to agree. Check every nonempty expert job, uniform and skewed
  assignments, plus scalar finite FP16 preparation and a dyadic matrix case on CPU. Only
  consider V for release on a separate seed if two GPUs improve by 5% against both controls.
