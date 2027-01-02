### Complete a projected sixteen-way shortlist inside one block

- **Regime.** LinearTopK projected BF16 shortlist, 131072 through 262144 head rows and one to
  128 columns. The producer emits one sorted list per 1024 rows.
- **Counted law.** Up to 256 lists of sixteen ordered BF16 keys fit in 4096 words when the local
  id tie-break is represented by the list position. Every pair of lists covers disjoint, ordered
  id intervals. A single block can merge independent sets of two or four pairs per half warp
  then complete the tree without an extra launch or a global intermediate. Compare retaining the
  full-key lookup at the end and staged ids.
- **Prediction.** Expect 10 to 30% less time per full merge chain. Include partial producers,
  remapped and ordinary columns, all-equal scores and native controls.
- **Check.** Verify all sixteen score/id pairs against host order, including ties at a shortlist
  boundary and remapped ids. Exercise the actual dispatch, unsorted Q4, FP32 producers and small
  projected controls. Require exact results and a conservative gain of 5% across the primary
  grid on at least two GPUs. Reject repeatable control regressions above 2% in the aggregate.
  Report slower cells and controls separately.
