## Share synchronous physical rows across short verify tokens

The simple synchronous stripe remains competitive in the largest
served K10 shape at T2-4. Use one warp per output token, each owning
K entire physical rows, cooperatively publishing a 64-feature strip.
One block barrier exchanges rows between tokens. Test early optional
and metadata loads, reversing physical loads, and narrowing the strip
to one BF16 per lane for small projection widths. Prediction 5-10%
above the fastest fixed gather at T2-4 H2560, worse for H8192.
Limit the shared footprint to 8 KiB and CTA size to 128 threads.
