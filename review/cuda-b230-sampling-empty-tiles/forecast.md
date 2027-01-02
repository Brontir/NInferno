### Emit empty constrained sampling tiles without a sort

- **Regime.** Constrained BF16 sampling during decode and speculative verification, 131072
  through 262144 logits, 512 candidates per tile, SM75 through SM120. Sparse masks admitting at
  most 64 scattered ids per column or a single contiguous interval of up to 1024 ids.
- **Counted law.** One CTA still reads 1024 bytes of BF16 scores plus any bias or counts on
  every fully banned tile. With 64 scattered ids and 256 or more tiles at least 75% of tiles
  admit nothing. The 16 words are already staged. Vote on the four vectors in the publishing
  barrier and emit the first ids at minus infinity when empty.
- **Prediction.** Expect 15 to 45% off the full partial kernel at support 5 to 64, less on
  singletons. Compare uniform allowed, half-dense and unmasked rows separately.
- **Check.** Compare every stored tile rank with stock and a separate host partial sort. Include
  last tiles with padding, released device-resident masks, bias and no-mask controls. Validate
  counters and support-one storage for both samplers. Require exact results and a conservative
  gain of 5% across the primary grid on at least two GPUs. Reject repeatable control regressions
  above 2% in the aggregate. Report slower cells and controls separately.
