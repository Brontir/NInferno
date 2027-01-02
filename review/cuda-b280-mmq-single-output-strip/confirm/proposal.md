### Strip single-output MMQ planes across their contiguous dimension

- **Regime.** The current GGML matrix epilogue computes segment,
  leading dimension and dispatch mode at run time, per four outputs,
  even for a single contiguous plane. A 1536-row projection wastes a
  quarter of a 1024-row grid and a 256-row projection three quarters.
  A gated plane contains a gate and an up span per token instead.
- **Prediction.** Fold adjacent tokens into the grid for plain stores
  and residuals. For gates, advance by the known up-plane stride and
  remove dynamic output segment resolution. Compare four- and eight-
  value work assignments. Expect 10–30% faster for short prompts.
  Include outputs above L2, row tails, and control paths.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Revision.** Use four outputs per lane. The eight-value variant
  lost throughput. Retain the original dispatcher for pitched outputs,
  multiple segments or when the FP32 plane plus BF16 output exceed L2.
  Validate both the new branch and adjacent control sizes.
- **Scope check.** The 128-thread grid slowed large L2-resident stores
  on the widest GPU. Keep this version within four CTAs per SM, where
  the saved indexing matters. Use it under the prefill profile alone.
  Exercise both profiles on a common plane across the grid boundary.
