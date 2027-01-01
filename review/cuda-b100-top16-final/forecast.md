DFlash2 selection, Qwen3.6/Qwen3.8, output of the full / optimized / projected
proposal head. Base 1bf0bcb3b. Full K5120 with 248320 rows produces 1940 sorted
groups at 1-24 columns, or Q8 through 32. Q4 width 17+ produces 2048 groups.
After the first 32-way level the 61 (64) survivors need two more global launches
and a third round of global I/O to finish. A 512-thread 64-way tail merges these
in one launch with no new comparisons. Expect 8–23% off the full merge chain at
8–32 columns, less for wide Q4. Separately test a 64-way front (especially the
3880-group 64-row projection), and replacing the final shared halving / block
barrier by one shfl.xor with 31. Concern: CTA startup, occupancy and spills,
particularly at 128 columns. Compare all stages against the production merge.
Require exact order keys, ties and padding including last partial lists.
