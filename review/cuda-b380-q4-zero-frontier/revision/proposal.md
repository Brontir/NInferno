### Select the zero cutoff before issuing QSA histogram votes

- **Regime.** Qwen4 decode, verification and narrow prompt tiles, 513–544
  complete pools. This is the first 32 pools over the causal frontier.
  Use the short register selector on up to 32 rows in total. The gap map has
  no row for this integer step.
- **Law.** In an independent symmetric four-head score a visible pool is
  zero with probability 1/16. One CTA-wide predicate count can settle the
  row whenever 512 or fewer scores are positive. Drop excess zeros from
  high to low pool number, with a ballot per word and one warp reduction.
  Positive-only rows still use the full existing radix path.
- **Prediction.** 1.25–2.5× for the complete selection after the score
  plane on RTX 5090 with four independent rectified heads. Compare against
  the 1,024-thread tie-ballot path. Expect little gain on positive-only
  scores. The decision never depends on measured score probabilities.
- **Acceptance.** Bit-exact mask bytes including every tail and padded
  word against stock and independent partial sorting. Require at least
  1.05× paired geometric mean over target rows in graph and eager A/Bs.
  Report 0, 511, 512, 513 positives and smooth all-positive controls
  separately, including the cost of the unsuccessful shortcut.

#### Reuse the histogram reset barrier

The extra barrier in the first version cost positive-only controls 6–8%.
Use the histogram reset's own barrier to count zero predicates. Only ballot
and write shared totals after a successful count. Predict <3% overhead on a
miss with most of the positive result retained. Use the same entire domain.
