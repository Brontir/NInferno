### Select the bar seeds with a warp merge tree

- **Regime.** BF16 output head with a bound, sampled columns, 2 to 64 candidates.
- **Counted law.** Each of 256 threads holds four ordered keys. Comparing each against all 1024
  costs 1048576 integer comparisons per column. Sort two runs of 64 in a warp, keep the winning
  half, then merge eight lists. A 10-bit inverse slot already in the key retrieves the seed row.
- **Prediction.** Fewer than 36 compare/exchange layers per candidate. Expect 10 to 30% off the
  full bar kernel, with little impact at cap one.
- **Check.** Measure the full bar kernel. Check seed order against a CPU sort, and every bar and
  norm against the prior kernel. Include greedy, ties, suppression, penalties and partial
  domains. Require exact results and at least 5% paired speedup on multiple GPUs in the stated
  regime. Report slower cells and controls separately.
