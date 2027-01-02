### Issue independent BF16 ranks with a warp-local 31-bit key u12

- **Regime.** Raw token log probabilities on contiguous BF16 decode logits, 131072 through
  262144 tokens and 2 through 20 requested alternatives.
- **Counted law.** Ordered maxima alone did not pass on Ampere. Eliminate redundant ordering
  conversions and check longer independent load groups. Each 32-lane warp shares five bits of
  the full 36-bit ranking key, so its first comparison pass can use a 31-bit projection.
  Preserve the full key across warps and keep the exact summation order.
- **Prediction.** Expect 8 to 20% lower elapsed time for complete top-alternative output. Keep
  all distributions in the primary grid.
- **Check.** Compare shorter and longer strips, packed local comparisons, and altered
  conversions. Check ids against a CPU top list, probabilities against an FP64 host log-softmax
  and complete output bytes against stock. Include sampled-only, one alternative, ties, NaN,
  infinity, collisions and tails. Require exact results and a conservative gain of 5% across the
  primary grid on at least two GPUs. Reject repeatable control regressions above 2% in the
  aggregate. Report slower cells and controls separately.
