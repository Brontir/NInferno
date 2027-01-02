### Keep Gemma 4's split router moving across K tiles

- **Regime.** Gemma 4 26B-A4B prefill produces two exact
  partials per logit. Every 64 channels the block waits for all
  weight copies. A pending input and two FP32 scale vectors must
  also arrive before the next tile can start.
- **Prediction.** Use a fixed pair of K slices. Overlap three or
  four activation packets per lane with a deeper asynchronous
  weight pipeline. Keep head and tail double buffered. Recycle a
  weight slot only after every warp has crossed the next barrier.
  Expect at least 25% savings at moderate token counts. Check
  larger grids for pressure on resident blocks.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** Four slots (three pending steps) and a
  fully unrolled 22-step K split through one grid wave. Preserve
  the two-stage walk for larger grids and uncommon split counts.
  Repeat with the shared implementation and probe both sides of
  the wave on each GPU. The later waves lost on Ada.
