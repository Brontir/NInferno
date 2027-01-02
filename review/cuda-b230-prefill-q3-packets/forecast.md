### Decode signed three-bit embeddings in whole 24-bit packets

- **Regime.** Generic prefill embeddings, 2048 through 6144 features and at least 262144
  outputs. Signed Q3 G64 and G128 groups.
- **Counted law.** Reading four three-bit codes at a time leaves every other lane at a half-byte
  boundary and computes separate byte shifts. Read a full 24-bit packet aligned on eight codes.
  All shifts become fixed constants and the group scale is shared by eight conversions. Compare
  a 64-thread layout and two parallel 128-bit stores.
- **Prediction.** Expect 15 to 45% lower time across both signed three-bit codecs on the primary
  prefill grid.
- **Check.** Exercise the original packed dispatcher. Compare all BF16 outputs against a scalar
  unpack of the packed byte planes and the production baseline. Check alignments, guards and
  short controls. Preserve the final FP32 product. Require exact results and a conservative gain
  of 5% across the primary grid on at least two GPUs. Reject repeatable control regressions
  above 2% in the aggregate. Report slower cells and controls separately.
