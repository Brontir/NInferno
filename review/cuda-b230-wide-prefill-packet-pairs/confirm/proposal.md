### Bound wide FP16 preparation in exponent space and retain product packets

- **Regime.** The wide dense prefill activation CTA owns two token rows
  and emits the corresponding operand packets. Dynamic K currently
  feeds a powers-of-two loop, shared row exchange and unrolled scalar
  peak folds. The entire padded token unit must be written, even when
  one of a CTA's two tokens is absent.
- **Prediction.** Replace repeated exact halvings with a CLZ-derived
  exponent and drop intermediate peak conversions. Independently try
  direct packet gathers in register bands up to 8192 values, reducing
  two magnitudes per warp. Expect 5–12% on direct peak changes and
  10–30% before saturation on full short rows if gathers stay cacheable.
- **Acceptance.** Compare against stock, its repeat and alternate
  controls across all seven orders and column counts. Require 5% or
  better on multiple GPUs in a fresh run. Check actual FP16 bytes,
  scales, guards, flags, padding, exceptional inputs and independent
  CPU layout and conversion. Retain the shared-memory split contract.
- **Revision.** Shortest rows do too little work to pay for two peak
  reductions. With many token waves, traffic dominates the result and
  some shapes regress. Limit the register path to at least one full
  1024-element pass, no more than eight passes and at most two CTA
  waves at one CTA per SM. Check intermediate widths and edge counts
  that were not in the screening sweep. Include the preferred shared
  memory carveout used with programmatic dependents on newer GPUs.
- **Confirmation.** A second wave of eight register passes can
  regress at the upper edge. Keep only the two- and four-pass
  versions through K=4096. Check a fresh width and token sweep,
  time the real Q4_K wide tile after both preparations and check
  full projection output on random blocks and an exact constant
  matrix. The acceptance threshold applies to preparation alone.
