## FP8 grid ablation

The first FP8 sweep on 3090 gained 29 percent on 12 short cells with
separate two-warp K and V CTAs. Check how much is due to the grid alone.
Keep the existing load, arithmetic, magnitude reduction, codec and layout,
including valid columns and per-request block tables. Split K and V across
separate CTAs or across warps inside a CTA. Also run a two-warp combined
control and the initial packet split, plus both old kernels wherever
instantiated. Include the current symmetric FP4/K8V4 split boundary,
one CTA per SM warp scheduler, then one token beyond that boundary.

Forecast +10–30 percent on grids within the existing split threshold,
less beyond. Check narrow masks and all cache fields, offset buffers,
validity tails, page boundaries and large calls. Prefer scalar reuse if
within the noise of the best split. Do not extend the split beyond the
tested bound if wide regressions are confirmed.
