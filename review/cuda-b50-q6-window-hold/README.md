# Four-step Q6 product for a wide verification round

Run `python3 verify.py > rebuilt.csv` with Python 3.10+ and compare with cells.csv.
Each tarball contains a self-checking standalone CUDA experiment and the relevant
engine source. Unpack a kit into its own empty directory. Run
`bash run.sh 89 9 107073 > run.csv 2> test.log` for the final **api** kit.
The first argument selects the target, e.g. 89 or 120a. Ada used CUDA 12.8.93
with relocatable device code. Blackwell used CUDA 13.4.59 with whole-program
compilation. version.log is the base image. For Blackwell the compiler override
is recorded in test.log. Values are generated on the fly, no model files needed.

## Final comparison

Both arms use the stable bar in #2482 at 9745fbb11. before.cu renames the two
public entry points to link both implementations side by side. after.cu contains
the proposed translation unit. Each file has an appended wrapper for the two
measurement modes. All kernels, including the BF16 product and its launch,
are built here. Only the engine error handler is supplied by the harness.

- Mode 5 calls the engine's Q6 launch helper on the actual copy made by the
  bound builder. Twelve widths K=2048 through 6144, all T=17 through 32.
- Modes 0–4 call pruned_head_launch with a fixed BF16 sum order (four K warps,
  one rank). Each graph clears the three state words to start a fresh round.
  K=2048, 2688, 3840, 5120, T=17, 23, 26, 32, greedy, top-20, top-64,
  penalties with suppression and softcap, and suppression with softcap.
  No frequency or end-to-end throughput is inferred from this probe.
- A different initial fill per arm detects missing writes. Compare every BF16
  logit and every best-row seed, the count, round state, bars and norms.
  Logging one cell requires those checks to have passed.
- A trial records CUDA event time for one graph per arm, then reverses the order,
  starting at a random arm. Use the geometric mean of each arm's two samples.
  Each cell uses the median of nine paired ratios. The PR table takes a geometric
  mean across those cells and independent medians of both time columns.
  The second 5080 allocation repeats the same seed. It has separate rows
  and is excluded from the aggregate to give all GPU models the same weight.

## Development screens

These kept the unchanged copy as arm 0. Extract each kit separately. The
arguments following the architecture and the arm names are listed below.
Compiling a subset of the device helpers gave different results from a full
translation unit. None of the screens are pooled with the production test.

| Kit | Arguments | Arms after stock, in order |
|---|---|---|
| copy | 7 14921 | Whole-turn loop, then windows 4, 2 and 8 |
| decode | 7 14993 | Whole-turn loop, five alternate decoders, two half-word loaders |
| lanes | 7 15113 | Whole-turn loop, four-step whole, general 4/3/2/5, whole 3/5 |
| pick | 9 15403 | Unselected template, old pilot, general four, whole template |
| av | 9 101911 | Original guarded-turn prototype over all 16 widths |
| wide | 9 102111 | Guarded-turn prototype in the four-kernel graph |
| split, splitrdc | 7 10573 | Guarded-turn, proven whole turn, separated tail with 4/2/3 loads, two occupancy variants |

The early short-tile screen regressed sharply for some widths. On Ampere the
whole four-step screen ranged from 1.008× on a 3070 to 1.050× on a 3090.
The guarded-turn version on a 4060 Ti had 59/176 losses, down to 0.860×.
Removing the redundant loop guard changed code generation. The final API
test supersedes those timings. The 5070 Ti still has small negative cells.
