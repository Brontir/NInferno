### Reuse the fused continuation op after a partial speculative commit

- **Regime.** Qwen-family partial terminal correction in MTP and masked draft verification.
  Hidden [D,T,B] and index vectors are contiguous frame slices. The selected columns and
  continuation store are separate outputs. Measure all tested widths and batches on both aligned
  and offset views.
- **Counted law.** The correction currently reads the selected hidden slice, writes the
  temporary and then reads the same bytes from that temporary to update the continuation store.
  Use the existing op that writes both destinations in one launch. Preserve host selector
  staging and the following state repair.
- **Prediction.** Expect more than 20 percent lower GPU time for the select/scatter pair. Only
  partial terminal commits pay these costs.
- **Check.** Check every hidden byte, selected row, touched and untouched state slots and both
  index vectors against the host. Include first, last and mixed accepted indices and a scatter
  into non-monotone distinct destinations. Require exact results and a conservative gain of 5%
  across the primary grid on at least two GPUs. Reject repeatable control regressions above 2%
  in the aggregate. Report slower cells and controls separately.
