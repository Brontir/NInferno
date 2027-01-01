## Share D256 coefficients across normalized Q and K heads

Qwen text_qk_norm_rope at D256 R64, one-dimensional positions, normally
uses one warp per head, 3 heads per CTA through T256 and 3 launches later.
Each CTA recomputes 32 angles per active head. A cooperative CTA of 3-9
heads can issue one set of angles while the other warps normalize and store
the 192 unrotated values. Keep each head's existing reduction and inverse,
its BF16 round before rotation, the original shuffles and sincosf polynomial.
Compare one extra warp with assigning the role to an existing warp and
with the actual single and three-launch baselines, including long positions.

Prediction before timing. A gain of 5-15 percent at T64-256 over the best of
the fused and split calls. At T4096 the opportunity is 20 percent of bytes
and two launches, but cache behavior can hide most traffic in the standalone
rotation. Only alter the width decision after unambiguous wins over split
at T512-4096 and checks on all supported Q/K pairs. Keep MRoPE, YaRN, D128,
standalone normalization and split-launch sites unchanged. If adding a warp
loses latency at T1-16, retain the current short grid. Check full Q, K and
guards bytewise on each shape, including sampled nonconsecutive positions.
