### Pack R8 activations beside a direct projected expert plan

- **Regime.** A projected, sigmoid-scored gate with more than 256
  experts can feed its short plan from BF16 scores directly. When
  R8 needs an activation, it still widens every score through an
  intermediate FP32 plane before launching the selection and plan.
  Mistral 5 Nano has a 768-value latent, 512 experts and top ten.
- **Prediction.** Give the first CTA the direct projected plan and
  sibling CTAs the independent R8 quantization. No CTA needs another
  CTA's output before the following launch. Expect 10–30% shorter
  routing at one to eight tokens, with one fewer node. Require exact
  jobs, ticket clearing and bytes of the padded R8 codes and scales.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Confirmation.** Preserve the projected scorer's three existing
  width choices. Verify more expert and top-k boundaries with
  both real and padded K, including partial last groups. Compare
  the two-node route to the new single launch under graph replay.
  Keep all other routes unchanged.
