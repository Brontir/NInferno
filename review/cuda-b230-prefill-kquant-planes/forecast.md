### Read each two-bit K-quant embedding plane once across four stripes

- **Regime.** Q2_K and Q3_K prefill with at least 1048576 outputs, 2048 to 6144 features.
  Measure short and misaligned controls separately.
- **Counted law.** Both codecs place two-bit fields from four length-32 stripes in each byte.
  Decode an aligned 32-bit word per lane as four 8-byte writes. Q3_K adds one word of sign bits.
  Use compile-time stripe ids instead of per-element dynamic shifts and extract each scale only
  once per quartet. Retain at least 1024 64-thread CTAs or 2048 32-thread CTAs.
- **Prediction.** Expect 15 to 45% less full gather time on both formats. Compare 32- and
  64-thread schedules and choose before confirmation.
- **Check.** Exercise the packed launcher and independently reconstructed host codes and signs.
  Check all BF16 outputs against the original and the CPU. Include repeated ids, offset outputs
  and short prompts. Require exact results and a conservative gain of 5% across the primary grid
  on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate. Report
  slower cells and controls separately.
