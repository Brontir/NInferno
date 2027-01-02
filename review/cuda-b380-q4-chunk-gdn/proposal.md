### Make Qwen4 single-chunk GDN controls and transitions across short prompts

- **Regime.** Qwen4-35B-A3B speed-profile joint prompts on RTX 5090, four to eight
  independent rows up to 16 columns each, BF16 Q/K/V with 16/32 heads. The launch gaps
  are outside the gap map. At aeca5ceaa, each row produces a separate 32-block prepare
  and 128-block recurrence at 170 SMs. Neither operation fills one wave.
- **Law.** A single chunk uses 16 × 8192 + 32 × 2304 bytes of controls per client.
  The preparation solves one triangle per value head with no cross-head dependency.
  Batch these packets in one grid, preserving individual normalization and padding.
  The following grid can consume all the packets at once. Its FP32 state traffic is
  at least 4 MiB per client so the 1792 GB/s data floor will cap the latter gain.
  Consider the existing 32/64-wide private warp forms as controls against the ordinary
  DV32 public form. No new approximation is allowed.
- **Prediction.** 0.13–0.32 of serial preparation time and 0.25–0.65 of total time
  for both passes. Record both. The gain for the first pass cannot be advertised for
  the combined operation. Require bit-for-bit equivalence on packets, BF16 outputs and
  state for FP32, BF16 and FP16 storage. Accept at least 1.05x aggregate combined and
  reject any repeatable regression of more than 5%. Leave exact mode and unsupported
  geometries on their original dispatch.

