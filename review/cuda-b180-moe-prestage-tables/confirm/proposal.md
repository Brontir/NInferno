### Publish a prestaged call's tables with fixed plane offsets

- **Regime.** Wide MoE calls can consume a bank that the previous layer
  already staged. The last step of this plan walks six or nine planes for
  every live expert and computes a full prefix for three optional counters.
- **Prediction.** Unroll the small plane loop, resolve source table entries
  and slot addresses independently, and take only the needed counts for
  statistics. Expect 10% lower latency. Compare the unrolled loop alone.
- **Acceptance.** Require identical live and inactive pointers, counters,
  headers, untouched storage and a host oracle. Check held, staged,
  uncopied and absent planes across two or three banks, with and without
  counters. Time only the consume launch. Require 5% geomean on two GPU
  families and hold out sizes and a fresh seed before publication.

- **Confirmation plan.** Use direct plane addresses and count reductions
  together for at most 256 experts. Include partial warps and non-round
  assignment counts, with a separate seed. Check the original fallback
  on larger banks. Time with counters enabled as in the runtime cache.
