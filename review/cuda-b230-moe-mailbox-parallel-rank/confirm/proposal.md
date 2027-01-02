### Parallelize priority assignment for the expert CPU mailbox

- **Regime.** A CPU-assisted, mapped-mailbox dispatch sorts misses by
  insertion on lane zero before deciding which assignments stay on
  PCIe and which fit the CPU mailbox. The GPU also emits scalar BF16
  activations to mapped host memory.
- **Prediction.** Compute each miss rank in parallel against the compact
  list, after the victim scratch is dead, and retain the serial capacity
  decisions in exactly the original order. Test paired 16-byte writes
  independently. Expect 10–40% lower planning cost for 32–256 misses,
  5–10% from packet writes on long activation transfers.
- **Acceptance.** Use real host-mapped pinned memory and a stable CPU
  reference for plan, entries, table pointers, assignments, weights,
  activation payload and sequence words. Require at least 5% on two
  GPU families with a separate seed. Count regressions and keep sparse
  and small calls where they perform best.
- **Confirmation.** Change the expert counts, assignment distribution,
  widths and seed. Give rank and transfer a separate baseline comparison
  as well as a joint measurement. Check odd widths, pressure over 64
  assignments, zero and full PCIe shares and admitting calls that claim
  free cache slots. Include empty CPU submissions as controls.
