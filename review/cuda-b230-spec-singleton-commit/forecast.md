### Commit a one-candidate speculative draw at rank zero

- **Regime.** BF16 speculative group finalization, WS23d geometry in the December register, 1 or
  4 rows of 2 to 16 columns. The launch uses 512 or 1024 threads. Test the complete non-sparse
  group and conditional emission kernel on SM80 through SM120. Positive temperature and support
  one, including adjusted rows.
- **Counted law.** One available token always occupies rank zero. The non-sparse branch still
  runs the singleton exponential normalization, the indexed random draw, division and warp
  election. The RNG is position-keyed without state. Hand the rank directly to the existing
  commit path.
- **Prediction.** Expect 6 to 20% off the full finalizer for a single retained candidate. Keep
  larger supports and sparse acceptance unchanged.
- **Check.** Independently rank all groups on CPU, including ties above 65536, and compare all
  stored ranks, counter resets and emitted state against the shipping binary. Check the
  singleton, adjusted and wide controls. Require exact results and a conservative gain of 5%
  across the primary grid on at least two GPUs. Reject repeatable control regressions above 2%
  in the aggregate. Report slower cells and controls separately.
