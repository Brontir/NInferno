### Use full Q6 and Q8 quartets for narrow prefill tables

- **Regime.** Native Q6 G64 and Q8 G32 embedding gathers, width below 2048 features, at least
  512 complete 128-lane quartet blocks of output.
- **Counted law.** A scalar Q8 gather divides a 64-bit index by the row width in every thread.
  Q6 groups use one thread per output and repeat high-byte reads. The existing quartet kernel
  avoids that division and writes four values per lane. Allow it on narrow widths when at least
  512 complete blocks remain. Keep small grids, width tails and misaligned views on their
  existing routes.
- **Prediction.** Expect 15 to 60% lower time on narrow bulk prefill. Require separate coverage
  of Q6 and Q8 and panel widths close to 2048.
- **Check.** Call the production launcher. Cross-check every BF16 output against an independent
  scalar codec on CPU with scattered and repeated ids, offset outputs, threshold neighbors,
  guard words and untouched inputs. Require exact results and a conservative gain of 5% across
  the primary grid on at least two GPUs. Reject repeatable control regressions above 2% in the
  aggregate. Report slower cells and controls separately.
