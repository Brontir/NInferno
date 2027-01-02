### Collapse multiple speculative log-probability launches

- **Regime.** Qwen3.5-family MTP and DFlash verification with raw token log probabilities
  requested. The primary set covers side columns and mixed alternative counts that otherwise
  need multiple launches. A single uniform launch, both full chains and early stops, is the
  control.
- **Counted law.** A first screen that mapped all requests saved launches on side and mixed
  rounds but regressed the uniform full case. Preserve the existing contiguous kernel whenever a
  single launch suffices. For requests needing multiple launches use one CTA per requested
  output, a by-value table of terminal column indices and a per-request early return for
  rejected columns.
- **Prediction.** Expect at least 30 percent for multiple launches and neutral single-launch
  controls. Reuse the same graph replay shapes and compare to the strengthened pending token
  log-probability kernel.
- **Check.** Check sampled and alternative records consumed by publication at the bit level and
  independently against a host FP64 reference. Keep guard checks for mapped output, disabled
  rows, tails and additional NaN tests. Require exact results and a conservative gain of 5%
  across the primary grid on at least two GPUs. Reject repeatable control regressions above 2%
  in the aggregate. Report slower cells and controls separately.
