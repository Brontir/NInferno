### Share the exponential in each target log-probability update

- **Regime.** BF16 known targets in prefill or scoring over 131072 to 262144 finite logits.
- **Counted law.** On a rising maximum the local update evaluates exp(old - x), followed by an
  exp(0) contribution. Other lanes use exp(x - old) only. Form one exponential of the smaller
  minus the larger, apply the old scaling or the old contribution, and keep the original
  sequence of rounded products and sums.
- **Prediction.** Expect 8 to 20% less time for whole target log-probability kernels with random
  finite logits. Little benefit for a column of ties.
- **Check.** Require identical output bits and FP64 log-softmax agreement on finite rows,
  including long rises, narrow distributions and partial tiles. Require exact results and at
  least 5% paired speedup on multiple GPUs in the stated regime. Report slower cells and
  controls separately.
