### Resolve long Qwen4 logit-bias lists with an in-place winner index

- **Regime.** Qwen4 request setup with long token exclusions or adjustments on
  RTX 5090. The base aeca5ceaa and the pending short-list proposal both
  transfer the full dense vocabulary above 256 entries. A literal extension
  of the latter scans subsequent entries for each token, 32640 potential
  comparisons in each full 256-entry block. There is no gap-map row.
- **Law.** For V=248077 and 257..floor(V/8) entries the active list
  consumes 2056..248072 bytes instead of 992308 bytes. Use the precleared
  output table as one-based winner indices. Atomic max gives each token's
  last writer regardless of CTA order. A second grid materializes actual
  FP32 adjustments after the grid boundary, preserving signed zero.
- **Prediction.** 0.08–0.40 of existing CPU build plus upload for the
  whole active range. Require at least 1.05x aggregate without repeatable
  >5% regression. Compare a stacked short-list extension and a transfer
  of an already built table too. Test random, clustered, repeated and
  all-equal IDs, bans, fractional values, both signed zeros and bounds.
  Include both neighbours and the scratch guard in the byte checks.
- **Second screen.** All 13 losses against the forced 256-entry transport
  occurred with a single repeated ID in short lists. Collapse an initial run
  of identical IDs before validation and transfer. Every discarded entry
  has the same token as its retained successor. If there is a single
  survivor, pass that adjustment by value. Predict no more than half
  the time of forced repeated lists in the previously losing cells. Include
  partial runs with a later winning rewrite and repeat the original grid.

