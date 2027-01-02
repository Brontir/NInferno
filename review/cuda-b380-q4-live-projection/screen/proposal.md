### Project only the live QSA queries of mostly dense BF16 prompt chunks

- **Regime.** Qwen4 single or joint prefill with a 512 × 2,048 BF16
  indexer on SM120. Test a chunk of 1,024–4,096 tokens with one to
  eight sparse tails, 1–64 live query columns total. No gap row.
- **Law.** A dense terminal region can discard an entire query
  projection column before the dot product. Carry up to eight spans in
  the launch. A warp gathers eight live inputs and projects 16 output
  rows in the normal staged BF16 order. Other blocks write zero to
  inactive raw inputs for the original preparation consumer. Do not
  skip keys or any live index-query normalization. Reject routes with
  another summation order. This targets projection, independently of
  the preparation consumer's suffix handling.
- **Prediction.** 1.5–6× versus the fastest measured full prefill
  schedule that preserves the staged accumulation order. Uncertain for
  very narrow live tails due to latency of one MMA chain.
- **Acceptance.** Use real BF16 indexer weights, compare live BF16
  outputs to all admitted staged schedules and same-order register
  schedules. Confirm the inactive zero fill and canaries. Pick the
  fastest stock comparator with a separate micro-run. Require ≥1.05×
  paired geometric mean and inspect every regression.
