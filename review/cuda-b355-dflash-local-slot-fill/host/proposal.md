### Move short DFlash host checkpoints as complete layer groups

- **Regime.** Qwen device StateImage save and restore of the DFlash
  local context, five sliding layers with two or eight D128 heads.
  A short prefix asks for K/V × layers × boxes small pitched DMA
  transfers. The full planes and GDN state have different costs.
- **Prediction.** Retain all layouts, read or write mapped prefixes
  in one grid, leave larger transfers on the copy engine. Include
  the host mapping query in time. Target 3× on prefixes of up to
  128 rows, with latency to completion at the stream boundary.
  Measure the DFlash local component alone in both directions with
  registered and driver-allocated pins. No change to planning.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.

- **DMA alternative.** Mapped reads and writes lost on long
  live prefixes. Instead use the current packed host planes
  as depth slices for pitched CUDA copies. Require uniform
  device and host strides. For split planes use this only
  for integral slices and retain the original DMA for the
  other plane. Include larger frontiers, and full planes.

- **Confirmation.** Reuse the proven K/V pitch for saves and
  restores as well. Test integral layers and split integer planes
  with a nonintegral code stride. Verify the untouched ranges
  at new checkpoint frontiers, including a full ring and
  unaligned widths. Include both host pin methods.
