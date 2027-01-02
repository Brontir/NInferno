### Publish all borrowed expert planes from one owner lookup per cache slot

- **Regime.** A prompt can borrow VRAM cache slots from the offloaded experts.
  The lend and return metadata launches currently divide a flattened index by
  six or nine and read the same slot owner once per plane. A temporarily
  empty slot on return still contributes one copy from bank index zero.
- **Prediction.** Assign a thread to a slot and publish all planes together.
  A constant plane index can address the appropriate table directly. Expect
  10–30% shorter metadata launches in both directions. Compare one CTA of
  256 against a shorter 32-thread loop and the current implementation.
- **Acceptance.** Compare against stock and its own repeat. Require a 5%
  margin on two GPU families and a fresh seed. Verify the complete table,
  staged pointers and payload, untouched words, empty slots, offsets and
  both six- and nine-plane layers against CPU. No claim for PCIe bandwidth.
- **Follow-up.** The shortest spans leave idle lanes in the slot mapping.
  Keep stock below two whole slot warps. Confirm at 63/64/65 slots, with
  more widths, empty owners and both sparse and full plane sets.
