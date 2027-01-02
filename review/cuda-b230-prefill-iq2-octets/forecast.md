### Fold IQ2 sign selection into paired BF16 embedding writes

- **Regime.** Bulk GGML IQ2_XXS, IQ2_XS and IQ2_S embedding, 262144 or more outputs, D 2048
  through 6144. Compare both repeated and scattered ids.
- **Counted law.** One 8-value codebook lookup shares its index, scale and signs. Read a full
  grid entry, sign the exact integer values in their packed byte lanes and use the exact half
  spacing at 1024 for conversion. Perform the existing final product in FP32. An earlier
  eight-wide scalar decode slowed wide GPUs, so also try 64-thread CTAs.
- **Prediction.** Expect 8 to 25% less time per full gather. Compare aggregate gains on all
  three codecs without GPU-name dispatch.
- **Check.** Use an independently parsed host table, including sign parity, the explicit IQ2_S
  sign plane and scale order. Verify every output and extent. Include offset and short controls.
  Require exact results and a conservative gain of 5% across the primary grid on at least two
  GPUs. Reject repeatable control regressions above 2% in the aggregate. Report slower cells and
  controls separately.
