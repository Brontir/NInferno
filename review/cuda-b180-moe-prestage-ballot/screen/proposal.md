### Use per-warp hit masks for the next layer's expert prestage plan

- **Regime.** A prestage scans the next layer's relocation table in increasing
  expert ID. The plan reads hit status once to rank misses, then reads it
  again to fill the selected slots. A CUDA CTA of 256 lanes covers many
  complete production layers, including banks of 128 and 256 experts.
- **Prediction.** Rank cold experts by warp ballot and a prefix of eight
  popcounts. Keep the table choice and all six or nine plane addresses in
  the same order. Expect 10% or more for a single wave of expert IDs.
- **Acceptance.** Compare all slot IDs, pointers, order, count and untouched
  entries against stock and a scalar CPU planner for partially resident,
  held and absent caches. Keep cases beyond capacity and above 256 experts
  as controls. Require 5% geomean on two GPU families and a fresh seed.
  Time only scheduling, with no transfer or serving claim.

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
