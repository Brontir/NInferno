### Let the CTA supply softmax exponentials without changing the normalization sum

Current Qwen3.8 Flash-Next E512 short routing uses FP32 logits
and softmax. The trace before #2189 had 48 selection-plan calls
per token at T1, on a serialized subset of one warp. The current
wide route already compresses provable rank windows. Its maximum,
16 independent exponentials per lane, and softmax sum are still
work for the selecting warp alone.

Screen distributing the maximum and exponential evaluation
across the CTA. Keep the final score sum, pick order and arithmetic
in the original lane, including normalization and expert scales.
Compare the existing route with just making s.sigmoid=false a
compile-time fact, and two row widths for cooperative staging.
Include F32 score ties, arbitrary F32 bias, NaN and extreme logits.
Require byte identity on all outputs. Target +8 to +25% through
T4, less through T8. Cost is two barriers within current shared
memory. Reject if only micro-noise remains after specialization.
