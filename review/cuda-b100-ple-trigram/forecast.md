Qwen4-35B and Flash-Next, Qwen4 PLE, master 1bf0bcb3b
The non-disk embed call in text.cpp evaluates a variable uint64 remainder per warp,
divides the work index by the head count and does two loads per random IQ4_NL
row. The context form fixes the n-gram window. Try (1) passing reciprocal
floor((2^64-1)/v) from the host, recovering the exact remainder by one correction,
(2) specializing the 16-head trigram case and (3) both. Compare against all routes.
Expect 5–18% on VRAM-resident tables at 256–4096 prompt columns, much less on
PCIe-mapped tables or single columns where random fetches dominate. Exact bytes
in all formats and EOS/parent cuts are mandatory. No change to staged disk decode.
Discard the idea if only a tiny hot cache wins. Include random rows across a device
working set above L2 and a host-mapped control. Synthetic tables, real dimensions.

The argument mutation in plans 2,3 was slow. Now use scalarized trigram inputs, no parameter writes. Preserve the context and parents paths, check for steady 5% or higher across boards.
