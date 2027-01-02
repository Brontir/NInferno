### Normalize the first DFlash layer directly from a decoded mask row

- **Regime.** Qwen DFlash and shared block draft, 2048 to 8192 hidden features divisible by 128
  when dense, or up to 4096 for Q6/Q8. Widths 2 through 16 with full and clipped positions. The
  graph must have no intervening normalization. Use the existing two launches for FP8 and wide
  quantized rows.
- **Counted law.** The first screen found large conversion pressure for FP8 and for long
  quantized rows with more than four quartet decode passes. Keep a single CTA per column with
  shared redistribution to the exact plain RMS lanes. Retain the rounded residual as a separate
  output. Avoid the second launch and global read without depending on the GPU name.
- **Prediction.** Expect more than twenty percent in aggregate. The two-launch controls should
  remain neutral.
- **Check.** Bitwise residual, normalized state, ids, positions and valid lengths against
  current launches. CPU checks of table decoding, RMS and signed BF16 references. Include wide
  quantized and FP8 controls and both clipped and full positions. Require exact results and a
  conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
