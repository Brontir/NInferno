### Reduce the cost of checking adjusted key precision prooflate

- **Regime.** Positive-temperature sampling and speculation with a non-null bias or count
  penalties. Support 2 through 64, at most 64 scattered adjusted tokens per column. Include two
  independent dense controls, one quantized and one arbitrary.
- **Counted law.** The original nine-bit proof saved time for sparse adjustment and quantized
  dense biases. On arbitrary dense FP32 scores it cost 2 to 4% in a rejected vote. A negative
  ordered score complements its low bits. Use a single OR of both transformed residuals, defer
  forming the packed id until the vote passes, or check residuals before score ordering. Let
  incomplete tiles take the full route if necessary.
- **Prediction.** Expect 8 to 30% less time per full partial kernel for sparse adjustments on
  ordinary and speculative rows. Check both dense controls individually against the 2% paired
  overhead limit.
- **Check.** Compare all published keys against the current kernel and a separate CPU sort.
  Exercise NaN masking, signed zero, non-power-of-two tails, count histories, one irregular
  bias, empty masks and singletons. Require exact results and a conservative gain of 5% across
  the primary grid on at least two GPUs. Reject repeatable control regressions above 2% in the
  aggregate. Report slower cells and controls separately.
