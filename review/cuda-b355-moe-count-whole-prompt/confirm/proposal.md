### Count all prompt routes before the first offload tile in parallel

- **Regime.** An offloaded request beyond one tile has no
  expert-major jobs yet. It stages the entire prompt once.
  A single CTA counts every assignment. This is separate from
  consuming a prestaged layer or using existing untiled jobs.
- **Prediction.** Split a nonadmitting prompt histogram across
  8, 16 or 32 CTAs. Reuse the copy-plan scratch before handoff.
  Reduce bins by expert, then publish the same stable priority
  order. Target 3× shorter plan time from 131072 assignments
  with 64–512 experts. Include short, concentrated, all-held
  and partial-copy controls. Time both launches.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.

- **Confirmation rule.** Use 32 CTAs above 131072 assignments,
  strictly beyond the maximum untiled job count in assignments
  (4096 tokens at top-32). Cap counts below 2^22 so the priority
  key fits. Confirm unseen lengths and include a single-CTA
  alternative with exactly the same scoring rule.
