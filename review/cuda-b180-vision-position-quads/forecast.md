### Share four interpolation controls across vectorized patch features

- **Regime.** Fused Qwen image patch bias and position interpolation. BF16 feature rows
  divisible by eight and aligned to 16 bytes, 256 or more patches.
- **Counted law.** Each pair of features reads four indices and coefficients. One lane can load
  two or four pairs from each corner and the residual in 8 or 16 bytes. This halves or quarters
  address and control work while preserving all four ordered products and the rounded BF16 bias.
  Compare 64 and 128 threads to contain register pressure.
- **Prediction.** Expect 8 to 25% on the fused operation across image widths 1024, 1152, 1280
  and 1536. Select a single packing and CTA width before confirmation and report smaller images
  and controls separately.
- **Check.** Compare every BF16 word to the shipping kernel and a separate host oracle. Check
  interpolation on a two-by-two merged grid and irregular and repeated corners. Include shifted
  input addresses, narrow vectors and tails. Require exact results and at least 5% paired
  speedup on multiple GPUs in the stated regime. Report slower cells and controls separately.
