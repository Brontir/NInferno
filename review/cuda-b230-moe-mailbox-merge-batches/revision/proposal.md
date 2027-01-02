### Merge the CPU expert sums into packed BF16 outputs

- **Regime.** The post-combine waits for the mapped CPU mailbox,
  fences and loads four host FP32 sums per lane. It then uses four
  separate BF16 updates to the same aligned packet of the output.
- **Prediction.** Load the resident packet before issuing the volatile
  mapped read. Keep the sequence poll and fence, write one uint2 and
  compare multiple in-flight packets at the same aggregate cap. Expect
  5–15% when output traffic matters, less on PCIe-limited calls.
- **Acceptance.** Use real host-mapped memory and a CPU oracle. Verify
  no-worker calls, guards, misaligned input and output and nonfinite
  data. Require a second run with 5% or better across two families.
- **Confirmation.** One packet changed almost nothing. With four
  packets a smaller grid needs fewer PCIe polls for the same maximum
  8192 values in flight. Use two CTAs when their first packets would
  both be full and more work remains. Keep smaller or unaligned calls
  on stock. Check the original loop at this same grid size too.
