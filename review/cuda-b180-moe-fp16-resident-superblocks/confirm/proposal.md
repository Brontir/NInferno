### Give each FP16 expert superblock a warp of its own

- **Regime.** The grouped FP16 activation copy at K of 256 to 4,096 visits one token per warp,
  first to find its peak then to write FP16 quartets in operand order. A warp scans K / 256
  chunks twice and moves 4K bytes through shared memory. The four concurrent staging rows cost
  16 KiB at K=2,048 and 32 KiB at 4,096.
- **Prediction.** Give each 256 values a warp. Each lane keeps its eight values live across a
  reduction of 1 to 16 peaks. Only one 32-bit word per warp goes to shared memory. Two shuffles
  complete the permutation of nonadjacent quartets. The one barrier also protects in-place Down.
  Expect 20% at K >= 2,048 and 10% at 512, with smaller gains when the row exceeds L2 in total.
- **Acceptance.** Against the present launch and an identical repeat, require at least 1.05x
  geometric mean on at least two GPUs. Compare every byte, including aliases, padding, signed
  zeros and nonfinite rows. Check the finite results independently on CPU. Exercise each
  permutation and probe an alternative of two 8-byte requests. Report individual regressions.
  Only the preparation is timed.

- **Confirmation plan.** The exploratory screen of complete superblocks and paired loads gave
  similar overall results for both candidates. Use one load for adjacent quartets and two
  direct quartet loads otherwise (D), which needs no cross-lane exchange. Include every original
  cell, plus K=2,304 and new lengths. Test the proposed production body on fresh inputs and
  keep the acceptance above. In-place copies run once after reset and separate copies in batches
  of eight with a reset before each graph. Include copy-only timing, without reset, not prefill.

- **Revised dispatch after the first confirmation.** Unconditional D lost cells at short widths
  and streaming sizes. Keep the existing implementation below 16 KiB of staging per original
  CTA (eight superblocks), and if the sum of the padded input and output sizes exceeds the
  device's L2. These two limits use shared staging and cache capacity, with no board lookup.
  Expect at least 1.15x geometric mean on the selected widths. Repeat all widths and lengths
  including the fallback with a fresh seed and also time in-place 2,048-wide copies. Distinguish
  D (selected) from F (identical original path). Report the unguarded experiment as well.
- **Scope after the alias stress.** Down at K=2,048 had 9 cells with >5% regression on RTX 4090.
  Restrict the dispatch to the stages with a separate destination. Keep the two physical guards.
  Recheck on another seed. Group D and F results separately, and show dispatch coverage.
- **Cache headroom.** Counting only the two planes lost 17% at exactly 32 MiB on the 4060 Ti
  and 8% at exactly 64 MiB on the 5080. Count the scale as well and reserve one activation-sized
  buffer for concurrent live traffic. Test the final predicate below and above its calculated
  boundary without fitting per-board thresholds. Compare fresh data and preserve all results.
