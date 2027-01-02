### Feed the sparse 257-row router from a private rotating K32 ring

- **Regime.** The short BF16 MMA route (Qwen sparse prefill)
  uses 48 KiB to double-buffer K256. Four warps share the
  columns. Even a one-token tail pays for all 32 columns.
- **Prediction.** Decouple the warp schedules with four, six or
  eight K32 stages in 6–12 KiB, aligned for the paired activation
  matrix load introduced by the prior router. Rotate each eight-
  value sector to avoid bank conflicts. Expect at least 20% shorter
  on underfilled grids. Test all three stock regions. Preserve the
  contiguous K16 accumulation order, 257th gate score and padding.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Confirmation.** Keep eight K32 stages while all 17×ceil(T/8)
  warp tiles fit on distinct SMs and within the first original
  32-column block. Repeated reads past that point lost throughput.
  Wider asynchronous slabs lost on a 4060 Ti. Check every width
  through the cap using the original narrow and both long grids as
  controls. The 4060 Ti has not yet run the K32 screen.
