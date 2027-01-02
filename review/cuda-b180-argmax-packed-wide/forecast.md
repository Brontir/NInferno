### Reduce the number of contenders for a large BF16 argmax

- **Regime.** At least 1,024 current tiles across all columns, columns aligned to 16 bytes, e.g.
  four or more large-vocabulary predictions.
- **Counted law.** A CTA currently reads 512 BF16 entries and contends for a per-column atomic
  winner. Retaining a tile-local 16-bit index allows 1024, 2048 or 4096 entries per tile. The
  8-wide pack halves the number of active lanes. Compare with 4-wide at 2048 to isolate the
  effect of contention. Keep smaller grids on the stock path.
- **Prediction.** Expect 8 to 20% off the full kernel if thread-level work offsets the reduction
  in occupancy. Select one width at screening, freeze it before confirmation. Report one-column,
  two-column, ties and prior winning id separately.
- **Check.** Compare against a host serial argmax on signed zero, NaN, infinity, ties across
  adjacent tiles, misaligned starts, arbitrary incumbent ids and poisoned padding. Restore
  output before every measurement outside events. Require exact results and at least 5% paired
  speedup on multiple GPUs in the stated regime. Report slower cells and controls separately.
