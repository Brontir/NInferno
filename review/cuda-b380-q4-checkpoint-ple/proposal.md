### Expose intermediate Qwen4 PLE histories without serial checkpoint copies

- **Regime.** Qwen4-35B-A3B prefill with intra-request checkpoints, hidden 2048 on RTX 5090.
  No gap-map row covers the per-piece execution loop at aeca5ceaa. The packed independent
  prompt path cannot run on pieces whose histories depend on their predecessor.
- **Law.** For P pieces in a chain, P post calls plus P-1 copies of 9 × 8192 FP32 elements.
  A later history equals the preceding nine normalized rows with negative indices in the
  initial state. Publish every checkpoint directly from those immutable values, so the first
  state is read before any write to it. Keep the original accumulation order at each token.
- **Prediction.** 0.10–0.33 of serial post time on 3–8 checkpoint pieces of 1–64 columns.
  Time all gates, convolution, histories and transfers, including a two-piece control and
  lengths above 64. Acceptance requires at least 1.05x aggregate on the tested active route
  and exact output including all history planes. Preserve independent prompts and unsupported
  sizes on their existing route.

