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

- **Revised plan.** The 4- and 8-lane packs failed against the fastest alternative. Separate
  instruction count from memory coalescing. Keep one or two lanes per group and replace four
  scalar shift/add chains with three byte permutations and one signed DP4A. For finite products
  adding 1.5 times 2^23 with an explicit nearest rounding gives the original low bytes. Keep
  exceptional products on the original convert and clamp. Test a direct integer conversion
  and a four-lane version as controls. Expect at least 10% at 2,048 and 2,816 while resident.
  Compare stock, stock repeat, independent warp and independent serial flat pack as above.

- **Regime after screening.** The two-lane direct integer path was the best variant.
  It lost on small packs and tied the baseline once streaming. Keep the current path unless
  a pack has enough work for 2,048 threads per SM and the input, codes, sums and scales fit
  in the L2 size of the device. Retain the original integer conversion on every lane.
  Check the same grid, extra shapes around both boundaries and a fresh seed. Expect 10% or
  more for selected cells. Include the CPU oracle and report all controls.
