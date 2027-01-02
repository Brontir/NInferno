### Walk the generic I8 activation blocks in the order of the code plane

- **Regime.** Q4, Q5 and Q6 G64 prefill quantization streams 128 bytes
  of inputs and writes 64 code bytes with a token-stride separation,
  just to write the eight scale and sum bytes per task contiguously.
  The padded grid is a multiple of 256 tokens.
- **Prediction.** Change the lane traversal to the code order and
  exchange byte pairs inside each fragment. Compare a four-lane
  gather with an independent-lane transpose. Preserve the 256-task
  CTA and the exact code permutation. Expect 15–35% faster at K
  2048–16384. Check both input pitch and output token padding.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
