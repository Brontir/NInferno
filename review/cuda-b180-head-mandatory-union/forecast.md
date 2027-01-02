### Skip the head copy when a reading already needs every logit

- **Regime.** Bounded head in decode or verification. The first request asks for log
  probabilities, has a token mask or may raise a logit, and its visible domain already exceeds
  the full-projection cutoff.
- **Counted law.** One unbounded column contributes the entire visible domain to the union.
  Above the existing full-projection cutoff this determines both the row count and the choice to
  compute the entire head. Skip the copy, bar and marking work and publish the same count. Keep
  the pause and credit update as before.
- **Prediction.** The Q6 copy alone reads about 0.79 bytes per weight beside the 2-byte BF16
  head. Expect 20 to 35% less active-round time when all rows are mandatory. The rest schedule
  still limits how often that round occurs.
- **Check.** Compare all output logits and all persistent state after complete four-kernel
  calls. Include unaffected, resting, mixed and small-domain controls. Require exact results and
  at least 5% paired speedup on multiple GPUs in the stated regime. Report slower cells and
  controls separately.
