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
- **Revision.** Reading adjacent tasks in code order hurt the small grids.
  The four-lane version in the existing scale order instead amortizes one
  scale and sum address over four packets. Measure only after the grid has
  two 256-thread blocks per SM, where the cooperating loops can hide latency.
  Exercise the shorter original path as a control and check the same
  outstanding calls with a single complete scale group at the tail.
- **Scope check.** Keep ranked calls on the original quantizer. The
  change is for prompts over 128 tokens only. Add controls across that
  boundary and exercise the final selector using the same product code.
