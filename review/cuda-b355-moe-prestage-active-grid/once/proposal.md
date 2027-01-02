### Stop a prestaged prompt lookup when the active set closes

- **Regime.** A prompt consumes a previously filled bank. No
  admission or histogram is needed. A one-CTA gather currently
  visits every assignment, even after it has seen every expert.
  The tiled route stages the whole prompt once, before its tiles.
- **Prediction.** Stop once every expert is present. Use 1024
  threads to mark many assignment records per pass. Compare a
  warp ballot filter, plain marks and replicated stripes. Expect
  3× lower lookup time from 64K assignments for a full pool.
  Test concentrated, partial, last-hit and uniform pools. Include
  halted and exhausted scans. This targets metadata, not copies.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.

- **Revision.** Repeated barriers penalized incomplete coverage.
  Test a single early completeness check following 8, 16 or 32
  rounds. On an incomplete pool, pay only that check and retain
  the original thread count and tail loop. Target 3× at 64K+
  assignments in uniform routing on 128–512 experts.
