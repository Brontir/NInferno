### Expand one IQ1 index into eight BF16 multipliers

- **Regime.** Aligned GgmlIq1S and GgmlIq1M embedding gathers over at least 1024 complete prompt
  tiles of 1024 outputs.
- **Counted law.** A grid word and its delta reconstruct eight outputs. Load it once and use the
  exact six-value table already used by the projection decoder. Each lane unpacks one scaling
  group and one delta, replacing up to eight nibble extractions, integer conversions and
  additions. The final FP32 multiply stays unchanged.
- **Prediction.** Expect more than 20 percent from fewer address, conversion and arithmetic
  instructions in long gathers. Retain the current dispatcher on shorter grids.
- **Check.** Check every active BF16 word against an independent CPU decoder using the
  repository grid. Include signs, repeated and random ids spanning the table, complete and
  partial CTA counts, offset destinations and both format variants. Require exact results and a
  conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
