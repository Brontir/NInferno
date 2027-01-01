## Bound the paired-head grid by matrix size

A half-cache bound lost up to 0.71 percent versus the current split
launcher in the pilot. Use one quarter of reported L2 for the combined
read and write volume of Q and K. The rest can hold unrelated projection
data and writes on other streams. Keep the 256-token short behavior.
Only uncalibrated text rows are eligible. Test the final bound exactly
and one token outside it, all five geometries, using a fresh activation
seed, stressed positions, repeated graphs, and single calls after evicting
128 MiB. Compare to split, current fused, the earlier dedicated producer
and the 8-warp paired variant. Expect 10 to 45 percent against split for
eligible rows, lower when the input rows are cold. Reject any byte mismatch.
