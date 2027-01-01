MoE activation conversion, baseline 9b07340a9, after flat dispatch.
The existing flat and padded W4A8 / MX8 converters have one full 32-value
block per thread. At most four 16-byte input transactions per thread,
two output vectors, float max chain of length 32 and 32 conversions.
A 4-lane block can coalesce the entire load and store, shorten the max
dependency to 8 per lane + 2 exchanges and save registers. W4A8 needs
a second integer reduction (try dp4a of packed bytes). MXFP8 uses a
power-of-two scale instead, test as a second consumer on SM120a only.
Controls 2,4,8 lanes, both CTA widths, real padded tails, medium and
long prompts with integral and partial final CTAs, independent guard
and differential byte checks for codes, sums and all scales, including
signed zero, BF16 subnormals, maximum finite values and non-finites.
Expected 12–40 % for small grids with 2–16 CTAs today, less for wide
saturated memory traffic and single-block rows. Production needs no
per-card controls. Check the packed R8 and dense paths separately.

Redux pilot, following the first trial. The best small shapes favored
groups of eight, but on longer sequences the number of shuffles and
stores became limiting. Try integer warp reductions on packed groups
of eight, sixteen and thirty-two lanes, plus 64-thread controls.
Hypothesis: lower maximum latency wins a further 3 to 10% at low
occupancy. Avoid widening long rows if they get slower.

Confirm the one-warp variant on fresh widths, including narrow SM counts.
Use a limit of two CTAs per SM to preserve the stock kernel above the
low-occupancy regime. Include warm batches of 24, cold single launches
and larger out-of-domain controls. Use the same rule for MX and integer.
