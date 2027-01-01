### Gather short K9 through K16 rows into shared memory with independent asynchronous copies

At H2560 Qwen3.8 Flash-Next has a shared expert so R8 down
cannot fold combine into its epilogue. Its K10 T2-8 launches
combine_kernel<0> with two serial batches. NemoChonk's H768
K10 uses the same path for a separate, unpacked output.
The T1 gather from #2140 does not apply. Extending an earlier
pair gather alone is not a new improvement.

Investigate independent cp.async copies of a 64-feature strip of
all physical Y rows to shared memory, one output warp per token.
Try both 4- and 16-byte copy instructions. A token at K10 needs
1,280 bytes in shared memory per CTA. Overlap the independent
metadata and optional gate loads. Compare direct fixed-K pair
and early scalar-metadata controls, the latter already the
strongest T2 control in the historical proposal. Include the
same gathered Y layout with synchronous transfers as well.

Predict 25-60 percent over the shipping loop for K10 T2 to T8
and 5-12 percent over a fixed-K control when the extra metadata
round trip matters. Watch for sparse CTAs, short hidden width and
synchronization costs. Reject any result that only wins against
the shipping loop. Require identical FP32 FMA order, residual
rounding, BF16 words and guards in all modes including tails.
