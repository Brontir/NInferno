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
- **Follow-up.** Replace divergent exits with zero-filled packets and
  predicate each store. Double the CTA width for rows over 4096 values
  so each thread retains at most eight packets. Leave rows over 16384
  values on the original code. Predict lower critical-path latency on
  long rows. Challenge the width transitions on independent batches.
