### Retain the generic gather minimum of 512 complete blocks

- **Regime.** Q4_0, Q4_1, Q5_0 and Q5_1 gathers. Use the same rule across GPUs. The primary
  regime is at least 512 full 128-thread blocks at eight outputs per thread, with widths 1536 to
  6144 and contiguous aligned storage.
- **Counted law.** The stock prefill schedule requires 512 full blocks at four values per
  thread. Reusing the element count for the double-plane kernel halves block parallelism and, on
  partial final blocks, loses more. Retain the same lower bound measured in complete blocks.
  Count full blocks in each row before multiplying by tokens. A stricter 1024-block pilot
  excluded many profitable prompts in the 512 to 1023 block range.
- **Prediction.** Expect at least 8% less time per full prefill gather. Below the limit preserve
  the stock path, including the repeated-id 2048 by 128 regression. Compare against both stock
  and the first proposal and disclose foregone gains in the disabled band.
- **Check.** Check exact BF16 results with the original and the independent CPU unpack. Include
  all four formats, scattered and repeated ids, offset outputs, neighbors of the element
  threshold, and neighbors of 512 and 1024 fully populated blocks. Require exact results and a
  conservative gain of 5% across the primary grid on at least two GPUs. Reject repeatable
  control regressions above 2% in the aggregate. Report slower cells and controls separately.
