### Run short sparse Qwen4 prompt continuations as one INT8 batch

- **Regime.** Four to eight concurrent text continuations of equal width
  (one to four tokens each), starting after the dense cut, through 16,383
  visible keys. The gap map has no row for this six-launch sequence.
- **Law.** The joint prompt has already packed contiguous row IDs, positions,
  projections and gates. A loop serializes one prepare, score, select, KV
  append, ordered INT8 row attention and merge per sequence. Use their
  existing batch axes instead. Every attended row follows its own mask and
  INT8 reduction. Skip unequal lengths, dense or crossing segments, calls
  with unsupported metadata or insufficient plan capacity, and BF16/FP8 KV.
- **Prediction.** 2–6× over the serialized six-launch chain on RTX 5090,
  bounded by aggregate cache bandwidth. No credit for the unchanged dense
  layers, indexer projection, state commit or output projection.
- **Acceptance.** Compare all new pools, queries, key/value bytes, scales,
  selected rows and projected attention outputs to the independent calls
  byte for byte. Check full masks against host partial sorting with causal
  tails. Measure ABBA/BAAB eager and graph pairs, padded table rows and
  mixed starting lengths. Require ≥1.05× paired geometric mean and inspect
  every slower cell. Report two and three clients as controls.
