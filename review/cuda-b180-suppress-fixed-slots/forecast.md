### Map suppression controls to fixed groups of lanes

- **Regime.** Checkpoint token suppression on 8 to 128 logits columns in speculative decoding.
  Lists one through sixteen ids long.
- **Counted law.** A single CTA divides each thread index by a runtime packet length and walks
  all columns serially beyond 128 stores. Split the column grid into groups of eight or
  thirty-two. A lane then addresses one fixed id slot. Read the by-value list as grid constant
  to avoid private copies. Preserve packet order and the exact suppressed BF16 bit pattern.
- **Prediction.** Expect 8 to 25% on the suppression kernel. Include short single-token decode
  and longer multi-launch lists separately.
- **Check.** Compare with all CPU edits including guards, first and last ids and repeated ids in
  different packets. Test odd shapes and an empty edit list outside timing. Require exact
  results and at least 5% paired speedup on multiple GPUs in the stated regime. Report slower
  cells and controls separately.
