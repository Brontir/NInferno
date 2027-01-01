DFlash2 projected head BF16 selection, downstream of arbitrary Linear.
Source 1bf0bcb3b. Unlike #2540 this stage spans 1024 logits per producer.
The 16-lane bitonic sort is repeated four times per thread (40 exchanges)
before another 12 exchanges of the merges. Replace the first two stages
by a register sorting network. Complete four 16-lists with 12 shuffles,
then transpose the register/lane index with four shuffles to normalize rank.
This saves 24 of 52 exchanges. Expect 5–20% on wide projected vocabularies,
less on very short grids. Balance extra comparisons, selects and registers.
Controls: warp final pair exchange, or reducing a warp before shared.
No changes to ordered scores, tie breaks or downstream output layouts.
Measure emitted keys against independent host partial sort, including ties,
negative infinity, NaNs, signed zeros and incomplete last blocks.
