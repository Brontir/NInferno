### Delay global expert offsets until sparse MoE index publication

- **Regime.** Q4 and NVFP4 prefill maps above eight route tiles.
  One block scans a 256-expert matrix up to 512 tiles deep twice.
  It writes absolute bases before a separate launch consumes them
  for the permutation.
- **Prediction.** Process groups of experts in parallel. Each
  group writes inclusive counts in a single pass. The last row
  contains everything needed to recover the global offsets with
  the index launch. Keep the two launches, existing scratch and
  exact route order. Expect 30% savings over 512 tokens and
  increasing benefits with slice length.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Confirmation.** Eight neighboring experts per 256-thread
  block supplied the highest sustained gain. Keep the existing
  single-segment path through sixteen route tiles, then switch to
  the two-stage inclusive map. Probe different slice lengths,
  varied local rank permutations and aliased map buffers.
