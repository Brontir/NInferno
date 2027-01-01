## Reuse each angle and gain for a pair of heads

Dedicated producers sometimes help T64 on SM86-89 but lose on SM120a,
and do not help long rows. Use a single warp to process two adjacent
heads of one token. All supported Q and K counts are even, so the pair
always shares its gain and coefficients. Keep the two RMS sums independent.
No new scratch or barrier. Compare 1 versus 2 heads per warp and 4 versus
8 warps per CTA, flattening the head grid across tokens to avoid tail warps.
Estimate 4-10 percent against the best equivalent existing call at medium
widths, less at T4096 due to memory traffic. Check both immediate replay and
one call after a 128 MiB cache sweep, full and partial warp groups, all five
geometries, long positions and the current T256 boundary.
