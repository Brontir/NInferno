### Read the token embedding in the MTP input RMS block

- **Regime.** Qwen-family text MTP stem with up to 16 columns of BF16, Q6 or Q8 token
  embeddings, 1024 through 8192 features with complete 128-feature scale tiles. Longer calls use
  the two original launches.
- **Counted law.** Embedding and packed offset RMS are separate launches. The latter already
  assigns one block to each half of a row. Gather the embedding in the first half, preserve BF16
  at the decoder boundary and the original pair partition and scale order. Reuse the direct-gain
  concatenation kernel with an offset specialization. Eliminate an entire global intermediate
  write and read and one launch.
- **Prediction.** Expect more than thirty percent on small MTP batches, where one fewer launch
  offsets sharing the decoded quartets within a block. Wider and larger requests are more
  sensitive to instruction count.
- **Check.** Compare every BF16 output bit against embedding followed by the strongest packed
  input kernel. Check host unpack and FP64 offset RMS, sentinels, gains, repeated and mixed ids
  and the longest supported width. Require exact results and a conservative gain of 5% across
  the primary grid on at least two GPUs. Reject repeatable control regressions above 2% in the
  aggregate. Report slower cells and controls separately.
