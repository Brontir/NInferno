### Keep a G32 expert activation in a lane group

- **Regime.** MoE prefill, contiguous W4A8 activation packs beyond the two short
  waves of warp_pack. Current non-short row task gives one thread four 16-byte requests at a
  64-byte stride. Each spans 32 sectors a warp, twice the packed request count. A single thread
  scans 32 magnitudes and sums 32 quantized values before publishing one scale.
- **Prediction.** Split each G32 block over four or eight adjacent lanes. A lane reads one
  aligned packet, two or three exchanges broadcast the peak, and packed signed dot products add
  four codes together. Expect at least 15% for 128 to 1,024 token Qwen/Gemma activations and
  at least 10% at 2,048 and 4,096.
  The production launch is unchanged at short sizes and on padded rows.
- **Acceptance.** Compare against stock, the one-warp pack and the one-thread pack. Require a
  geometric mean speedup of 1.05 or more against the fastest control on at least two GPUs for
  each retained format. Check every code, scale and sum, boundaries and nonfinite inputs,
  plus an independent host reference on finite rows. Report regressions and repeat with a
  separate seed. Timing claims apply to the preparation alone.
