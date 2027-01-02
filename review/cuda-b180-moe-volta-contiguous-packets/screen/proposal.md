### Remove per-quartet 64-bit division from the Volta MoE activation pack

- **Regime.** A Volta tensor-core expert prompt takes BF16 token rows and prepares its
  permuted FP16 planes once. The existing per-quartet conversion computes two 64-bit row
  coordinates, even when every input and output row has the same width.
- **Prediction.** Process a contiguous plane as a 1D grid. For padded and strided rows,
  launch along the row dimension and test only the live column. Compare four- and
  eight-value packet loads. Force the four-value path on misaligned pointers. Expect
  10–30% shorter times, especially for activations that fit in cache, given scalar
  conversion cost. Preserve the existing conversion exactly, including overflow.
- **Acceptance.** Compare against the current kernel and its repeat. Verify all 65,536
  BF16 encodings by byte against stock and with a finite CPU clamp, rounding and
  permutation oracle, strided tails, zero-fill, unaligned packets and guard regions.
  Require a 5% aggregate margin on two GPUs and a direct Volta run for a release claim.
  Distinguish portability runs from the live route. No matrix throughput claim.
