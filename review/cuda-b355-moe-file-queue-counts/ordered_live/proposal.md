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

- **Queue control.** Time the real reader team plus request
  and copy kernels with buffered positional reads of distinct
  experts from a generated scratch file. Check held, cold
  and partial routes, split ranges and payloads, and report
  weak cells separately. No claim for cold disks.

- **Isolate the queue.** Freeze a valid plan and publish
  frequency-ordered or ID-ordered expert requests through
  identical kernels. Both schedules pay for real reader
  threads, range tickets and copies from mapped pinned memory.
  Report this separately from request preparation. Also retest
  complete reader-plus-GPU calls with wider banks.
