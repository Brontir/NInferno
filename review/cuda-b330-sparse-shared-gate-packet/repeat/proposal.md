### Distribute the dense shared Q8 branch by token groups

- **Regime.** The Q8 shared gate in the sparse Q4 and Q8 routes
  keeps the same 64-column schedule as a routed expert. Through
  64 tokens it occupies only 16 blocks despite a full 2048-wide K.
- **Prediction.** Split a block along its token axis so that a
  warp independently loads and consumes one eight-token packet.
  Keep one matching pair of 16-row output tiles per warp.
  The shared weights fit L2 and can tolerate redundant loads.
  Expect at least 30% savings near the grouped path's lower bound.
  Retain the adaptive path and probe long saturated grids.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Scale aggregation.** Each group revisits the same FP16
  scale from four lanes. Preload eight scale words per output
  row, one row per lane, and exchange the four scales of a quad.
  Compare several pipeline depths with the initial warp kernel.
  Probe the last tail token in every early block.
- **Confirmation.** One warp per CTA with four raw stages
  covered the short slice. Cap the grid at eight warps per SM
  and the slice at 64 tokens, one original column tile. Longer
  slices pay for repeated weight reads. Probe every tail with
  both dyadic CPU checks and dense BF16 inputs.
