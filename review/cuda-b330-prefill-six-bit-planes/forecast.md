### Prefill Q6_K from four bit planes with 8 values per lane

- **Regime.** Generic aligned GGML Q6_K embedding gather at least 1024 complete tiles of 1024
  outputs.
- **Counted law.** Each code byte contains two low nibbles, and a high byte serves four values.
  Expand all four outputs before discarding the high bits. A group of sixteen values uses a
  single signed scale. Use 8 outputs per lane, with one complete 1024-value tile per CTA.
  Preserve FP32 arithmetic and contiguous stores within each plane.
- **Prediction.** Expect more than 10 percent on long prompts with full coverage, as the header
  and code work per output falls. Retain the current launches on smaller grids.
- **Check.** Check every active BF16 output bit against independent host decoding. Include
  signed scales, ids at both ends, sparse random and repeated references, neighboring thresholds
  and misaligned output. Require exact results and a conservative gain of 5% across the primary
  grid on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate.
  Report slower cells and controls separately.
