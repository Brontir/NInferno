### Publish the Qwen4 PLE piece metadata in slabs

- **Regime.** Qwen4-35B-A3B on RTX 5090, joint or checkpointed prompt with at least two
  state pieces. No isolated gap-map cell. The counted work in TextContext::cut_qwen4_pieces
  at aeca5ceaa is three calls of set_i32_scalar per piece.
- **Law.** For N pieces, 3N single-thread submissions write just 12N bytes. At 1,792 GB/s
  even 32 sectors take under a nanosecond by the DRAM bound. Launches bind. Set the same
  addresses from a single warp carrying eight triples by value, repeated per eight pieces.
- **Prediction.** 0.06 to 0.33 of existing wall time on 2–8 pieces, allowing for packing.
  Include a one-piece control, partial final slabs, displaced destinations and more than
  eight pieces. The single-piece case also uses the slab.
- **Acceptance.** Require every destination and surrounding word exact, with at least
  1.05x aggregate and no technical change outside piece metadata. Measure eager submission
  through synchronization, with a second graph control. No graph claim for prompt input.

