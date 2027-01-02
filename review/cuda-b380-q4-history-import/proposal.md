### Copy disjoint Qwen4 histories and load their state rows together

- **Regime.** Joint Qwen4 prompt on RTX 5090 with independent continued sequences that
  change destination slots. No gap-map cell. The loop in qwen4_prefill_rows does one
  device copy per changed slot before loading the saved auxiliary rows.
- **Law.** Each slot is ten FP32 rows of 8192 values. The last row contains the tokens
  and indexer tails. On disjoint moves read this row from the original slot, scatter the
  session into its home, and stripe all full-plane copies beside the load, avoiding a
  stream dependency between the copied auxiliary row and its subsequent read.
- **Prediction.** 1.4x or more across two to eight moved slots on RTX 5090 with disjoint
  sources. Require exact full slots, tokens and ten live tails and aggregate >=1.05x.
  Reject dependencies, wrong geometry and repeated targets. Report the single move separately.
