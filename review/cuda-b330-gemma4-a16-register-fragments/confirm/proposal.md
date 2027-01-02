### Feed Gemma 4 A16 MMA from compressed operand registers

- **Regime.** The exact Gemma 4 26B-A4B prompt route decodes every
  128×64 NVFP4 tile into a shared BF16 array before loading it
  again for tensor cores. The conversion and reuse impose three
  CTA barriers per K tile and 16 KiB of intermediate shared writes.
- **Prediction.** Give each warp sixteen output rows and the entire
  column tile. Decode only its own B fragment directly into MMA
  registers. Use two or three raw stages with a union for the
  epilogue. Reload after the next step starts, keeping only one
  CTA barrier per K tile. Expect 20% lower grouped latency. Check
  both projections, concentrated and dispersed jobs and all column
  bounds. Preserve token map, divisor, GELU and BF16 boundaries.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Confirmation.** Use three raw stages with a tiled epilogue for
  down and for gate/up when at most 32 tokens are available. Across
  wider grids gate/up was close to stock. The direct quad store
  epilogue was slower. Validate all three packing transitions,
  sparse selections and concentrated batches on a new seed.
- **Correction.** The 16-column down tile lost on RTX 3080. Its
  original thread layout already gives each warp the full column
  tile. Keep all 16-column down grids on the old algorithm.
  Repeat on a third seed and include every fallback region.
- **Final scope.** Retain only the 32- and 64-column A16 down
  tiles. The register gate lost on a concentrated pool of eight
  experts during the boundary check. Keep stock gate everywhere.
  Include the rejected gate results and repeat on unseen inputs.
