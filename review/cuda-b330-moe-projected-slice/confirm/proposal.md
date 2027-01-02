### Consume projected BF16 scores in the long sigmoid selector

- **Regime.** Mistral 5 Nano routes a 768-element latent to ten
  of 512 experts. Above 16 tokens, both the original and staged
  score selectors widen the entire logit matrix first. This
  costs a launch and two FP32 transfers per expert.
- **Prediction.** One warp can consume the projected row directly
  and select beside independent R8 blocks. With a sigmoid score,
  keep the exact 23-bit distance from a rank floor and the entire
  inverse ID in a single word. Each pick becomes just one warp
  max. Retry rows that cannot fill every pick with the original
  full ranking. Expect at least 20% shorter selection with both
  ordinary and repeated logits. Compare to the pending wide scorer.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Plain direct variant.** The extra scan for an exhausted
  rank window regressed on some inputs. With the original selector
  reading BF16 directly, high top-k counts can still cost more
  with R8 work on a saturated grid. Recheck the four-warp
  projected selector through 16 picks with and without packing.
  Include multiples and partial groups and extreme score ties.
