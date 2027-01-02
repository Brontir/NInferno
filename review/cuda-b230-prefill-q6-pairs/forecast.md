### Unpack eight Q6 embedding codes with exact half pairs on bulk prefill

- **Regime.** Native Q6 G64 FP16 embeddings in prefill with at least 2 MiB of BF16 writes.
  Widths 2048 to 6144, both scattered and repeated ids. Short gathers and destination offsets
  stay on the original path.
- **Counted law.** Each 128-bit store replaces four smaller outputs. Spread the two upper-bit
  bytes across the four nibbled bytes, toggle sign bit five, then add a half exponent of ten. At
  1024 all six-bit integers are exact. A packed subtraction of 1056 sign-extends each code
  before FP32 scaling. Require 1024 blocks worth of output to amortize conversion. Earlier
  experiments at 256 blocks showed up to 18% losses on repeated ids.
- **Prediction.** Expect 8 to 18% throughput gain in the bulk regime. Include threshold
  neighbors and both independent and repeated rows. Freeze the larger threshold for a new screen
  and confirmation.
- **Check.** Call the production embedding launcher. Verify all BF16 outputs against a scalar
  signed-code unpack with independent scale reconstruction. Check offset fallbacks, boundary
  rows, written extent and stock output. Require exact results and a conservative gain of 5%
  across the primary grid on at least two GPUs. Reject repeatable control regressions above 2%
  in the aggregate. Report slower cells and controls separately.
