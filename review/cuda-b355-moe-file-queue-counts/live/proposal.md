### Form file-resident expert requests as a set

- **Regime.** File-resident layers reserve at least one staging
  slot per expert. Independent prompt calls transfer every missed
  expert, so no winner is excluded by a capacity decision.
- **Prediction.** Mark active IDs with compact bitmaps, then give
  every miss a bounce slot in ascending ID order. Keep read counts,
  table semantics, held addresses, rollover and the mailbox fence.
  Expect 3× shorter request publication from 65536 assignments
  with 128–512 experts. Compare against the real mapped mailbox.
  Also require measurement through a live file queue and copies.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.

- **Harness correction.** The first progressive control expected
  two parts from a stride smaller than the two-range minimum.
  Use exactly 512 KiB there to exercise that boundary.

- **Confirmation rule.** From 65536 assignments and up to 512
  experts keep 32 blocks and include uneven lengths with low
  and high reuse. Test a new held-mask seed and saturation,
  then recheck the independent file-read control.

- **Keep the request order.** The isolated order experiment
  showed some losses. Keep the exact copy-index sequence,
  including ties, to preserve the same file access pattern.
  Use 16-bit per-block rows and write mapped requests
  contiguously after restoring the expert priority permutation.
  Cap the prompt so every counter and packed key fit. Target
  3× or more for publication, then confirm the live queue.

- **Live control.** Check exact request order and copied bytes
  with the four-thread reader team and real positional reads.
  Keep a 32-block counter grid for all banks. Timings include
  reader latency and all copies. No file throughput claim.
