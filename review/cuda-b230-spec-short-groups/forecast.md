### Merge short speculative groups with eight-lane subgroups

- **Regime.** BF16 speculative group finalization, WS23d geometry in the December register, 1 or
  4 rows of 2 to 16 columns. The launch uses 512 or 1024 threads. Test the complete non-sparse
  group and conditional emission kernel on SM80 through SM120. Raw and adjusted support 2 to 8.
- **Counted law.** A 32-list merge of eight valid ranks fills 256 out of 2048 slots. One warp
  can merge four pairs and then combine the four outputs in registers. Four such warps produce
  32 keys for the terminal warp. Each merge needs one block barrier instead of four and retains
  full score precision.
- **Prediction.** Expect 10 to 30% off group time at supports two to eight. Check the cost of
  the new branch above eight and at one.
- **Check.** Independently rank all groups on CPU, including ties above 65536, and compare all
  stored ranks, counter resets and emitted state against the shipping binary. Check the
  singleton, adjusted and wide controls. Require exact results and a conservative gain of 5%
  across the primary grid on at least two GPUs. Reject repeatable control regressions above 2%
  in the aggregate. Report slower cells and controls separately.
