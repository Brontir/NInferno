### Reuse the score shortlist workspace for radix merging

- **Regime.** ProgramImpl scoring slabs on 128 to 1024 columns, 131072 through 262144 finite
  BF16 rows, K=32 plus K=1,8,64. Same fixed grid, concentrated, flat, cutoff and short controls
  as the independent-buffer trial.
- **Counted law.** Independent storage for 2048 row ids, the 256 winners and radix sorting
  raised the footprint from 8 to 35 KiB per block. That left just two resident blocks on smaller
  devices and slowed low-selectivity controls. Collect keys into registers, synchronize once and
  reuse the list buffer for radix sort. Keep the original fallback separate and leave short
  grids untouched.
- **Prediction.** Target 3x on ordinary full scoring slabs and reduce the earlier tails while
  retaining the same ranking algorithm.
- **Check.** Require exact values against the original and a sorted CPU FP64 oracle for ids,
  window truncation, ties and gathered values. Repeat seed and provide results on all controls,
  including slower cases. Require exact results and a conservative gain of 5% across the primary
  grid on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate.
  Report slower cells and controls separately.
