### Isolate short-list merges from wide speculative finalization (#2783)

- **Regime.** WS23d BF16 speculative group finalization. Supports 2 to 8, controls 1 and 9 to
  64. Against db862efbe, the initial short merge is 1.216x strict but loses 3.4% paired on
  support 33 on one GPU. A second seed repeated the loss.
- **Counted law.** The short path still needs one block join rather than four per merged level.
  Inlining the extra four-warp reducer twice increases code size and adds two support checks per
  last-group CTA. Large lists always use the existing merge. Reverse the branch, mark the short
  route unlikely, or move it into a scalar-returning out-of-line helper with one call per
  participating level. Also test a single dispatch for both levels and a shared out-of-line
  reducer with a narrow argument list. Keep the wide algorithm and launch geometry intact.
- **Prediction.** Preserve at least 1.10x strict on supports 2 to 8 and recover 2 to 4% on the
  weak support-33 control through code isolation. With no demonstrated register spilling this
  recovery is a hypothesis. A call may instead cost more on the short branch.
- **Check.** Run the same whole non-sparse kernel against db862efbe, include #2783 unchanged and
  compare CPU ranks, counters, emitted state and input preservation. Require 1.05x strict or
  better across the original short grid on at least two GPUs and no repeatable paired loss above
  2% in singleton, wide, support 33 or support 64 on any measured GPU. Recheck with the
  independent seed and with #2784 before proposing an update.
