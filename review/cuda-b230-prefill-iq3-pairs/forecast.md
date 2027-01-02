### Decode paired IQ3 codebook entries under one sign byte

- **Regime.** Generic prefill embeddings on 2048 through 6144 features, 262144 or more outputs
  and an aligned destination. GGML IQ3_XXS and IQ3_S.
- **Counted law.** The scalar projection decoder expands one 4-value index per lane. Two
  adjacent indices share one 8-bit sign word and a subscale. Compute sign parity once for
  IQ3_XXS, unpack both ninth bits together on IQ3_S and apply signs through exact signed integer
  conversion. Keep both scale operations in FP32.
- **Prediction.** Expect 8 to 22% less time per full gather on the two IQ3 formats. Compare 64
  and 128 thread schedules across scattered and repeated id runs.
- **Check.** Exercise the original packed dispatcher and compare every BF16 output to an
  independent scalar host unpack. Use the canonical lookup tables, independently parse each sign
  bit and group scale and check id and guard integrity. Include random, repeated, short and
  offset controls. Require exact results and a conservative gain of 5% across the primary grid
  on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate. Report
  slower cells and controls separately.
