### Batch sample and record for contiguous joint prefill lanes

- **Regime.** Multi-request Qwen, Gemma, dense and Nemotron joint prompt completion with
  contiguous physical sampling slots. Target four to eight prompt endings in the same joint call
  at modern vocabulary sizes. Report fewer rows, fragmented slots and tight arena runs
  separately.
- **Counted law.** Each row currently repeats two sample launches and one raw token log
  probability launch after a shared head. Adjacent lanes already have the exact contiguous
  config layout accepted by both operators. Partition the ordered output into maximal contiguous
  runs that fit the caller arena. A run uses three launches independent of row count. The
  per-row random key only depends on the token, position, seed and purpose, and no counts are
  shared. Do not copy, reorder or read back configs.
- **Prediction.** Target 3x on batches of four to eight. Expect lower gains for wide support and
  busy rank grids where launches account for less time.
- **Check.** Compare whole draw and logprob records and count side effects with per-row calls.
  Include masks, counts, mixed temperatures, stochastic ranks 1 to 64, skipped records, ties,
  padding, lane gaps, row reordering and low scratch ceilings. Verify draws against CPU ranks
  and the per-token noise law, and logprobs against FP64 log-softmax. Require exact results and
  a conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
