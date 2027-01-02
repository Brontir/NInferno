### Normalize the target and supplied score rows with one pass

- **Regime.** Quantization scoring with ScoreDetailRequest::given_k, including the default K=32,
  at modern finite BF16 vocabularies from 131072 through 262144. Time both current launches
  together against the fused launch. Primary tiles span 128 through 1024 columns, controls
  include single columns, short tiles and small domains.
- **Counted law.** ProgramImpl scores every target and separately asks the model for given ids
  at the same positions. Target and gather use the same lane recurrence and maximum but combine
  warp sums in different orders and place their subtractions differently. Keep both final
  reductions exactly. Derive the target by the current tree, then read the warp sums in gather
  order and emit each supplied id, including missing sentinels. Reuse the current staging
  buffers and upload order for the ids.
- **Prediction.** Expect at least 3x against the complete pair on full slabs by eliminating a
  second vocabulary traversal. Keep the existing target-only path and report all shape controls.
- **Check.** Compare both outputs bitwise to their independent kernels and every value against
  CPU FP64 log-softmax. Include odd or padded domains, missing ids, duplicates, ties, signed
  zeros, small deltas, rising and peaky logits. Preserve input and output guards. Require exact
  results and a conservative gain of 5% across the primary grid on at least two GPUs. Reject
  repeatable control regressions above 2% in the aggregate. Report slower cells and controls
  separately.
