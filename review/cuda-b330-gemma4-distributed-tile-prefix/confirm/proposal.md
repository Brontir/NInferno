### Use distributed prefixes of existing Gemma 4 tile counts for long slices

- **Regime.** After the 256-token short map, a single CTA scans
  every tile twice, writes up to 65536 integer bases and launches
  a second grid for their uses. The selector has already computed
  the rank within every tile and all 128 counts per tile.
- **Prediction.** Each CTA scans the compact count matrix in stripes
  and retains only its own bases. Fuse publication of the exact
  per-assignment permutation. Compare 8 and 16 tiles per CTA.
  Expect 30% savings at 257–1024 tokens. Redundant reads across
  CTAs could consume the savings near the end of a full slice.
- **Acceptance.** Compare against master and a stock repeat. Require a strict
  geometric mean above 1.05x on multiple GPU families and repeat on unseen
  inputs. Check the numerical contract independently as well as output bytes.
  Include regressions, bounds and controls. Claim only the measured stage.
- **Confirmation.** Keep one 512-thread block for eight tiles
  until 32 such blocks would be exceeded. Then give each thread
  two independent assignments. This bounds rereads of the compact
  count matrix at 32 while retaining full coverage through the
  4096-token slice. Revisit the old and new boundaries on a fresh
  permutation. Compare the retained short path as a control.
