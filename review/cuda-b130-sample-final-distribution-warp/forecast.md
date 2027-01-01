## Finish the ordinary sample distribution in one warp

One warp already owns the last two sorted half lists. Instead of making
the entire CTA participate in normalization, keep its two logits per lane,
compute ranks 0 through 31 first and start the second half at that same
ordered mass. Count the retained lanes by ballot. Require identical picks
with top-k on both sides of 32, penalties, masks and near ties. Expect
5 to 15% for short supports, without losing the wider ones.
