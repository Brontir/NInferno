### Restore unsigned INT4 embedding zero points with exact packed differences zpad

- **Regime.** Generic U4 asymmetric embedding tables, groups of 32, 64 or 128. At least 2048
  complete 1024-value tiles and aligned output. Smaller, transitional and offset grids as
  controls.
- **Counted law.** A zero byte and a half multiplier serve every nibble in the packet. One code
  word can provide four packed subtractions using exact half spacing at 1024 or exact FP32
  mantissas at 2^23. Defer scaling until after the subtraction. Earlier small-grid packet
  versions showed unstable throughput. Require sufficient output traffic for the reduced CTA
  count.
- **Prediction.** Expect more than 5 percent on large gathers while retaining existing small
  dispatch.
- **Check.** Exercise both random and repeated ids, arbitrary zero bytes, varied finite FP16
  scales, alignment offsets, both sides of the threshold. Compare every BF16 word with a
  separate host unpack and check guards. Require exact results and a conservative gain of 5%
  across the primary grid on at least two GPUs. Reject repeatable control regressions above 2%
  in the aggregate. Report slower cells and controls separately.
