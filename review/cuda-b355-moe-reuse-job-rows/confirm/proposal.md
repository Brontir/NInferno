### Recover copy priorities from the existing prompt jobs

- **Regime.** An untiled offloaded layer has just published
  expert-major jobs, including each job's exact number of rows.
  A nonadmitting staging plan still scans all top-k IDs and
  constructs the same counts again.
- **Prediction.** Read counts from the existing jobs. Form a
  strict integer priority from rows and expert ID, then use
  lane groups to rank misses and emit the copy plan directly.
  Compare 4 and 8 lanes per expert against the current dispatcher
  including the frequency proposal. Target 3× at 32K assignments
  with 32- or 64-column jobs for Qwen scale prompts.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.

- **Confirmation rule.** From 32768 assignments and more than
  64 rows per expert, E≤512. Leave the existing wide-bank compact
  frequency schedule intact where it is enabled. Confirm the
  512-thread, 4-lane rank across prompt densities and job widths.
  Check boundaries, partial copies, hit-only and no-stats calls.
  Compare against the independent base and include an ablation
  with the new rank but all IDs scanned again.
