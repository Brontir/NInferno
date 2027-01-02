### Pack short per-tile prefixes for the resident top-eight planner

- **Regime.** At 4097–16383 tokens with 256 experts and top-eight routing,
  the resident planner replicates the whole route scan up to 32 times,
  then leaves one thread to emit all jobs for a concentrated expert.
  The long planner requires 2048 writable entries per tile. A 64-way
  split here only guarantees 512.
- **Prediction.** Give 64 tiles 512–2048 choices each. Pack both per-expert
  metadata words into the unfilled local inverse map, exploiting the
  bounded tile counts and 8/16/32/64 job widths. Rank each choice locally
  once, use the job boundary lane to publish, then overwrite the metadata
  only after a block-wide handoff. Expect 2–4× over the dispatched plan.
- **Acceptance.** Require the complete plan on RTX 5090, including
  ticket resets and unused slots, to match an independent CPU solution.
  Include held-out token counts at each end, full, concentrated and hot
  route distributions and each job width. Report the strict paired
  geometric mean over the whole selected grid against the dispatched plan
  and a repeat of that plan. Accept above 1.05× and record slower cells.
