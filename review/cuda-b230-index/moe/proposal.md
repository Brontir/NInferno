# Verify shared-gate dispatch after #2778

db862efbe only changes the path up through four tokens. Expect no performance
change to the paired path above four tokens, with a retained 5% or better
speedup at native BF16 on several GPU families. Check T=1–4 and K divisible
by 32 but not 64 as unchanged controls. Reject a single output bit difference.
