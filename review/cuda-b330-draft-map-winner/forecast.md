### Map the winning ranked-head row in one vector pass

- **Regime.** Qwen and Gemma proposal heads with an explicit row-to-id map. One CTA reads at
  most 8192 aligned logits, with complete eight-element packets. Count longer heads and
  misaligned views, including the rejected 8193 to 32768 region, as controls.
- **Counted law.** The first mapped-head trial passed at short widths but lost on longer rows
  requiring repeated CTA passes. Restrict the fused route to one aligned packet per thread. Keep
  row indices until a single winning lane owns the final vocabulary lookup. Select a smaller CTA
  for a subkilopacket column.
- **Prediction.** Expect more than 25 percent on the one-pass region. Outside it retain the
  atomic winner and separate mapping launch.
- **Check.** Check every id against host tie resolution before applying the nonmonotone map,
  preserve logits and ids, mix stale and winning output cells, signed zeros and arbitrary BF16
  payloads. Include both map boundaries and displaced views. Require exact results and a
  conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
