### Carry the Qwen4 final residual without computing an unread head

- **Regime.** Qwen4-35B-A3B fast prompt, FP16 residuals, H=2048, four streams, no tap
  and no completion in this chunk. The head mix has no individual gap-map row. See
  qwen4-model.md and TextContext::prefill_impl and prefill_rows_impl. Both callers only
  project on completion. The MTP and checkpoint consumers read the carried residual instead.
- **Law.** The Q8 head computes 2 x 8192 x 256 multiply-adds per token and writes a mixed
  2048-channel column that the caller discards. What survives is a 4 x 2048-channel FMA
  with the same fast sigmoid, scaling, FP16 rounding and a final conversion to BF16.
  Fuse that carry into one bandwidth pass. Keep the complete mix on any observing path.
- **Prediction.** At least 3x for the complete head mix plus carry on RTX 5090 over
  T=64..4096. Require bitwise carries against the shipping int8 form and a separate
  scalar expression, no slower shape and at least 1.05x paired geometric speedup.
  Confirm on a second physical host. Test the actual Q8 head weights of both published
  quantizations. This does not predict the speedup of an entire layer.
