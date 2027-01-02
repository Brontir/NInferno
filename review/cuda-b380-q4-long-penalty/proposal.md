### Stage long Qwen4 repetition inputs once and coalesce the updates by token

- **Regime.** Qwen4 long prompts and resumed generation with repetition,
  frequency or presence penalties, RTX 5090. The pending 768-word parameter path above aeca5ceaa stops at 4096 words.
  Above it both the base and the pending overlay clear, scatter and upload a full lane. No gap-map row exists for request setup.
- **Law.** In a domain V=248077 that means 992308 bytes over PCIe. For
  4097–floor(V/4) tokens, stage at most one quarter of those bytes in a
  borrowed arena slice, clear one lane and visit the input once. Within a
  warp group by token, ballot the prompt/answer split and let the leader
  set the seen bit and add the exact number of answer occurrences. Even
  all-equal prompts cannot overflow bit 30. Keep an older-chip fallback.
- **Prediction.** 0.06–0.32 of ordinary setup time, tapering at the long
  edge. Include a ready-made host histogram and an experimental extension
  of the old parameter transport as controls. Require >=1.05x aggregate
  over the shipped fallback and no repeatable regression beyond 5%.
  Compare integer bytes on every output and both neighbouring lanes for
  random, repeated, out-of-range and mixed IDs. No decode throughput claim.

