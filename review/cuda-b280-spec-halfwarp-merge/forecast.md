### Reduce speculative mid-sized lists with two uniform joins fold16

- **Regime.** Positive-temperature speculative group finalization, support 9 through 16 both raw
  and adjusted. Include raw FP32 bias and repeated values.
- **Counted law.** Each 32-way merge currently expands 16 live ranks to 32 or 64 slots. A
  16-lane bitonic merge against a reversed sorted list keeps the better half exactly. Four lists
  become one per warp. Eight warps feed two, then one, using two CTA barriers per level. Compare
  full precision and BF16 packed reductions, and an extension of the existing eight-lane fold.
- **Prediction.** Expect 8 to 18% less complete finalizer time. Verify neighbouring supports
  eight and seventeen.
- **Check.** Independently rank all groups on CPU, including ties above 65536, and compare all
  stored ranks, counter resets and emitted state against the shipping binary. Check the
  singleton, adjusted, narrow and wide controls. Require exact results and a conservative gain
  of 5% across the primary grid on at least two GPUs. Reject repeatable control regressions
  above 2% in the aggregate. Report slower cells and controls separately.
