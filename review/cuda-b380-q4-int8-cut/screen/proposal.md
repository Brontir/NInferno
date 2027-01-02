### Keep every completed QSA pool but prepare only the queries after the dense cut

- **Regime.** Qwen4 35B INT8-G64 prefill that crosses the 2,051-key frontier.
  The dense operator consumes a strict prefix, the indexer serves the remaining
  rows. Require a single segment, at least 1,024 rows, at least seven eighths
  of them dense, and at least one sparse row. No such row in the gap map.
- **Law.** At a width W with D dense rows the current index preparation issues
  W four-warp query CTAs and ceil(W/4) pool items. Every query reads 1 KiB
  and produces 2 KiB. Selection slices away the first D queries. Dispatch a
  warp-based pool prefix plus W-D query items at their original offsets.
  Keep all projections, cache slots, query space, positions and sparse work.
- **Prediction.** 1.7–4× over current preparation on RTX 5090. Compare one
  and four pools per CTA. Freeze the faster geometric-mean schedule before
  fresh confirmation. No credit for the query projection or attention.
- **Acceptance.** At least 1.05× paired geometric mean over the entire band
  above. Target 3×. Alternate ABBA or BAAB over graph replay and eager execution.
  Require byte equality of every pool byte and every consumed FP32 query.
  Check the map against a host reference, including carried keys and one or
  three axes. Repeat shorter prefixes as controls. Leave non-crossing and
  padded calls on their old paths.
