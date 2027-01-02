### Publish expert-cache loans for several prefill layers in one grid

- **Regime.** A wider prompt using borrowed offloaded expert slots
  calls the single-layer publication path once per affected layer,
  prior to its first prefill step. The owner-per-slot path accelerates
  a single layer. With a 256-expert Qwen4 trunk, that produces one CTA
  per layer out of 170 SMs on RTX 5090, each in a separate launch.
- **Prediction.** Collect up to 16 independent layer prefixes in one
  grid. A compact descriptor holds plane strides, bank and table
  addresses and the pointer to the live owner array. Stay within
  4 KiB of launch arguments and issue one CTA per layer. Expect 3–10×
  over 4–32 affected layers for the lend metadata operation, with
  full and partial final layers and a residual group under four.
  No change to the take-back copies or cache admission.
- **Acceptance.** Compare submission plus completion at the eager
  metadata boundary and report graph replay as a control. Require
  a strict geometric mean above 1.05× on RTX 5090 with new inputs,
  exact pointer, empty-slot, missing-plane and guard checks against
  the CPU and a repeat of current dispatch. Keep calls below four
  layers on their usual launches. This does not predict prompt
  throughput or the frequency of loans in served requests.
