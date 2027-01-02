### Pipeline raw log probabilities up to one alternative

- **Regime.** Per-request raw log probabilities with zero or one alternative, 131072 through
  262144 BF16 entries.
- **Counted law.** The maximum depends on past values only. Staging eight rounds and their
  prefix maxima ahead of the ordered sum permits independent exponentials. A rising and a
  falling lane share exp of the negative absolute difference. The sampled-only case can also
  leave the ranking path.
- **Prediction.** Expect 15 to 30% on Gaussian logits at widths zero and one. Compare with just
  replacing the split exponentials and report higher widths unchanged as controls.
- **Check.** Audit exact output bytes against stock for full, short and masked rows, and ids and
  log probabilities against a serial FP64 reference. Include ties and rising maxima. Require
  exact results and at least 5% paired speedup on multiple GPUs in the stated regime. Report
  slower cells and controls separately.
