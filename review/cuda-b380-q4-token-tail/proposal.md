### Publish the two prompt token IDs with the Qwen4 auxiliary row

- **Regime.** Ordinary single-sequence Qwen4 prefill without a cut in the state image.
  No separate gap-map row. The last two token IDs are known on the host. A pageable
  two-word copy immediately precedes the state store.
- **Law.** The token part of the store reads back exactly those two words. Pass both
  values in kernel arguments, update the working history and the persistent row together,
  retaining every QSA layer write. Cut one transfer and the read-after-write dependency.
- **Prediction.** Over 1.5x for the complete host-to-state submission and execution on
  RTX 5090 with one or three axes. Require >=1.05x aggregate with full byte equivalence.
  Include pinned and pageable controls. Split images stay on their existing path.
