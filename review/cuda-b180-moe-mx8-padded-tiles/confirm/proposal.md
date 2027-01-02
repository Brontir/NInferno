### Give an MXFP8 activation one warp of contiguous 32-value blocks

- **Regime.** On gpt-oss-20B the 2,880 BF16 values of each row take 90 blocks and two pad
  blocks. At fewer than 192 slots per expert, a single thread often quantizes all 32 values.
  Above that, the 128-slot kernel reads 16 values per thread in two transactions at stride
  32 bytes, then stores two halves with gaps. Both compute 64-bit row division per thread.
- **Prediction.** Have an octet read neighbouring quartets and scatter one E4M3 word per
  lane in the order the selected MMA consumes. A row is tiled explicitly to avoid wide
  division, including the two zero blocks. Test four and eight lanes. Expect >=15% at
  128–1,408 tokens, >=10% beyond 1,536.
- **Acceptance.** Require at least 1.05x geometric mean against the best existing pack for
  each retained layout on two GPUs, including an independently forced warp pack where
  available. Check row padding, signed zeros, nonfinite cases, finite scalar E4M3 oracle
  and guards. Report losses. Only the activation pack is timed.


- **Recheck.** The wide order lost the screen. Keep it as it is. The narrow padded order
  won the three confirmation means, but lost 6–12% on a 5080 for 382 and 388 rows. Verify
  the two cells with their neighbours on distinct inputs. Leave flat and unpadded calls as
  they are. Add other padded strides to expose assumptions about the 2,880-wide case. Keep
  a release block on any repeated loss greater than 5% in the same regime.

- **Occupancy check.** The 5080 repeat at 382 and 388 rows recovered to 0.959x and 0.995x,
  but some neighbours remained around 0.95x and short padded widths left up to 28 of 32
  block slots idle at the last CTA. Compare 16- and 24-block CTAs, plus one pair of lanes per
  G32 block instead of four. Keep 32-block quads as the prior control. Recheck all widths
  against stock and forced warp. Require the aggregate margin, then repeat for confirmation.

- **Revised dispatch.** The 96-thread version was more robust on awkward strides.
  Small packs still suffered periodic losses near one wave, with up to 12% at 388 rows
  on the 5080. Streaming widths also regressed. Limit the new launch to padded rows that
  have more than 2,048 threads per SM and fit all three planes in L2. Recheck every
  earlier size in that regime plus points on both sides of the wave boundary. Verify
  the original launch for all other cases.
