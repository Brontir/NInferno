## INT8 G64 prompt reductions on sweep and parallel CTAs

With the non-RDC attention build, the two 32-bit magnitude
reductions saved 11% on pure parallel launches on the 3090 and
4090. All 49 losses there needed the 256-thread sweep. Unlike
the 128-thread parallel CTAs, a sweep keeps eight query warps
and two stages live for many blocks. The long loop makes its
resource costs more important than a faster query reduction.
On RTX 50 both layouts won. Keep the original sweep reduction
before sm_120 and the new one elsewhere. Use no width table.
Expect unchanged sweep time, 8–12% on fully parallel work and
no loss over 5% on any group. Test against both stock and
unrestricted reductions on master and the #2437 attention tree.
Verify outputs, all scratch bytes and guards with a fresh seed.
