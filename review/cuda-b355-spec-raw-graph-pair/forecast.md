### Omit empty verification ranks and narrow the raw winner grid on replay

- **Regime.** Original MTP and DFlash graph profiles with at least 8192 vocabulary tiles,
  already greedy target ids, no penalties, bias or mask on any row. Keep eager, narrow, mixed
  and updated profiles on their established paths.
- **Counted law.** The first partial kernel reads config and exits on all such blocks. Every
  group and every column of the finalizer also exits, apart from group zero and column zero per
  request. At capture retain the two nodes with their owner. At a transition into raw greedy
  mode disable the first node and set the second grid to exactly its live blocks. Restore both
  before changing a profile. No extra graph node or launch and no change to dispatch when graph
  parameters have been updated from another definition.
- **Prediction.** Expect at least threefold on a warm captured raw workload. The sampled path
  should stay flat apart from the first transition to a different replay mode.
- **Check.** Check all state against the full acceptance pair, with a CPU oracle on the raw
  path. Vary extents, qualification, token counts, drafts, side paths, replays and profile
  update. Include sampled and mixed controls and measure first-switch costs separately. Require
  exact results and a conservative gain of 5% across the primary grid on at least two GPUs.
  Reject repeatable control regressions above 2% in the aggregate. Report slower cells and
  controls separately.
