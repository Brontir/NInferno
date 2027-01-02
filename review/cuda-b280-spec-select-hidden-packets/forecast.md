### Use two waves of selected hidden packets for MTP

- **Regime.** Standalone Qwen and Nemotron MTP hidden-column selection. Require two complete
  1024-feature packet CTAs per SM across aligned requests. Controls cover smaller batches,
  invalid selectors, tails and offsets.
- **Counted law.** Four requests did not supply enough work on large chips. A one-wave test
  showed a second dead zone immediately above the threshold, especially on one Blackwell.
  Require a second full wave to help hide the dependent selector read when only 128 threads
  execute per CTA.
- **Prediction.** Expect more than fifteen percent on the selected requests and fewer losses
  than the one-wave version. Bypassed shapes should remain neutral.
- **Check.** CPU selection for every word with random BF16 payloads and untouched marker guards.
  Exercise both sides of the device-specific threshold, offset views, invalid selectors, partial
  packets and several non-power-of-two widths. Require exact results and a conservative gain of
  5% across the primary grid on at least two GPUs. Reject repeatable control regressions above
  2% in the aggregate. Report slower cells and controls separately.
