### Share GGML affine and symmetric metadata across both nibble planes

- **Regime.** Generic prefill embeddings on 2048 through 6144 features, 262144 or more outputs
  and an aligned destination. GGML Q4_0, Q4_1, Q5_0 and Q5_1.
- **Counted law.** In GGML 32-value blocks, two groups of four consecutive values sixteen
  positions apart share one low word and the same FP16 metadata. A Q5 high word contributes two
  four-bit slices. Load both halves once. Preserve the explicitly rounded multiplication and
  addition for affine formats.
- **Prediction.** Expect 6 to 22% less time per gather on long prompts with full blocks. Compare
  64 and 128 thread schedules and report all four formats.
- **Check.** Exercise the original packed dispatcher and compare every BF16 output to an
  independent scalar host unpack. Use the canonical lookup tables, independently parse each sign
  bit and group scale and check id and guard integrity. Include random, repeated, short and
  offset controls. Require exact results and a conservative gain of 5% across the primary grid
  on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate. Report
  slower cells and controls separately.
