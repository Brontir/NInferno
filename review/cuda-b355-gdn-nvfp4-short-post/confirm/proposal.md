### Reuse projected post-processing for short NVFP4 GDN snapshots

- **Regime.** Materialized one-sequence NVFP4 projection,
  including exact compute at every width and A4 from four tokens.
  The fixed 1024-thread snapshot convolution launches 32 warps
  per 32 channels and uses just one or two for at most 16 tokens.
- **Prediction.** Reuse the existing tiled convolution dispatch
  or fit the fixed launch to a short history. Target 3× shorter
  post step through T=16. Check full, clipped and empty masks,
  state slot alias, snapshot contents, T>16 and singleton calls.
  Exclude projection and any fused routes.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean of at least 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.

- **Confirmation.** Reuse the stock projected-conv dispatcher.
  Up to 32 tokens use at most four of 32 original warps.
  Keep the original kernel above that. Recheck all masks, width
  transitions, in-place histories and several fresh intermediate
  lengths. Report SM120a, the native path, separately.
