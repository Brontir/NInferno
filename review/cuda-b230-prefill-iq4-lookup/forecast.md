### Reuse the nonlinear IQ4 register lookup in embedding gathers

- **Regime.** Generic prefill embeddings on 2048 through 6144 features, 262144 or more outputs
  and an aligned destination. GGML IQ4_NL and IQ4_XS.
- **Counted law.** Each codebook lookup currently performs one data-dependent load per output.
  Apply the projection kernel’s register lookup to four packed codes in a single word, repeat on
  the high nibbles and preserve the original FP32 scaling. The same packed code word supplies
  eight outputs separated into two groups sixteen features apart.
- **Prediction.** Expect 10 to 30% less time per full gather for nonlinear IQ4 codebooks.
  Compare 64 and 128 thread schedules and inspect each format separately.
- **Check.** Exercise the original packed dispatcher and compare every BF16 output to an
  independent scalar host unpack. Use the canonical lookup tables, independently parse each sign
  bit and group scale and check id and guard integrity. Include random, repeated, short and
  offset controls. Require exact results and a conservative gain of 5% across the primary grid
  on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate. Report
  slower cells and controls separately.
