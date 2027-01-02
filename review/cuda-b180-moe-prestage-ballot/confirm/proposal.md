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

- **Confirmation plan.** The ballot plan won at 32 through 256 experts.
  Include incomplete warps and more than a CTA of experts in the timing
  sweep. Compare one CTA of 256 to the original for at most 256 experts.
  Keep the existing method for larger banks and check its controls.
