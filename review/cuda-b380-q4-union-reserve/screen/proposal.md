### Publish the QSA union once for narrow same-sequence sparse consumers

- **Regime.** Qwen4-35B-A3B's BF16 and FP8 KV paths, 16 query heads, one
  stream of 1–8 rows on SM120. Compare long contexts 64–256 Ki and
  short controls at 8 and 32 Ki. No gap row captures sparse metadata.
- **Law.** The same union of causal blocks is reconstructed by every KV
  head and split. Each of W rows admits at most 513 pools. With at most
  eight rows a split takes one tile for W ≤ 2 and at least four otherwise.
  Consequently at most 129 splits have work, even with no shared pools.
  Reuse one never-read split in the FP32 partial plane for ordered
  block, page and membership triples. Build it once and issue only CTAs
  that could read it. Preserve all split boundaries, order and arithmetic.
- **Prediction.** 1.25–3× for 64–256 Ki sparse attention and gated merge.
  Narrow contexts and unions with only one active split may lose.
- **Acceptance.** Compare complete gated outputs and union counts against
  the current CUDA path for random independent, overlapping and equal
  selections, shuffled pages, partial tails and inactive rows. Include
  metadata construction on the new side. Inspect 8 and 32 Ki controls.
  Require a paired geometric mean ≥1.05× over the long cases on RTX 5090.
