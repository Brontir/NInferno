Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# Q4_K fragment Down on the grouped FP16 path

The submitted source change is `frozen55.patch` against a441c49ca, with `test55.patch`. The less selective `candidate55.patch` documents the earlier, rejected unrestricted route. See `tables.txt` for per-board and per-width results. Its columns are GPU or group, cells, mean A μs, mean P μs, geometric mean paired speedup, geometric mean strict speedup, worst strict speedup, ≥1.05× count and below-parity count. `cells.csv` gives each individual control and observation. The kernels, launch order and original proposals are in the kits.

## Reproduce

From the extracted archive run

```sh
sha256sum --quiet -c files.sha256
python3 verify.py > fresh.csv
cmp fresh.csv cells.csv
mkdir frozen55 && tar -xzf kits/frozen55.tgz -C frozen55
cd frozen55
bash run.sh 86 24 58519 > run.csv 2> test.log
```

Use 89 on Ada. Linux CUDA 12.8.93, C++20, O3, -rdc=false for moe_wide.cu as in the repository. Each independent kit should be extracted into its own empty directory. The run script checks its source, builds the test and obtains one tensor using anonymous public byte ranges. See `fetch_public.py` and `manifest.json`. No model weights or executables are distributed.

Pinned unsloth/Qwen4-35B-A3B-GGUF revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda, UD-IQ3_XXS, blk.16.ffn_down_exps.weight type 12, 150,994,944 bytes. The GGUF table verifies Q4_K Down with IQ3_S GateUp in blocks 16 through 23. `fp16_bank` on Ampere/Ada and the resident fragment layout select this operation. With 8 picks among 256 experts this mixed layer uses widths 16 through T384, 32 through T1024 and 64 after that. The condition in production uses the ratio of assignments to experts. The test only supplies K512, N2048, E256 from this model for the release check. Other Q4_K banks that meet the predicate can also use it. There are no SM120a claims.

## Controls and boundaries

A/R are the present fragment kernel and its repeat. H uses the published-layout kernel. P is the new launch_moe_wide path. Each recorded duration includes in-place preparation and consumption of the prepared input. This excludes sorting, dispatch on the host, expert computation up to this point and any later consumers. BF16 inputs and expert IDs are generated. Skew 0 samples experts uniformly, skew 1 draws half the candidates from the first quarter of experts, skew 2 balances assignments deterministically.

For each admitted shape and each unmodified fallback, inspect the graph for the exact consumer function and two nodes, compare all activation copies, scales and final BF16 output against A, and check guard bytes. In the release run all 24 permutations of A/R/H/P were timed and each was followed by its reverse. Three sizes of the L2 cache are streamed from separate memory, then the original BF16 data is restored before each measurement. The stream and restore are outside the timed interval. These are isolated stage timings.

For each sample average the two observations of each arm. The paired statistic is median(A/P). The strict statistic is the smaller of this and min(median(R),median(H))/median(P). The tables show unweighted geometric means. Thresholds for individual cases can differ from group results.

## Earlier rounds

| Source | Samples | Seeds | Interpretation |
|--|--:|--|--|
| stripe54 | 8 | 57349 | Rejected interleaved activation layout |
| lane55 | 8 | 57571, 57583 | Separate controls for loads, direct addressing, dead fetch and ordering |
| direct55 | 8 | 57853 | Unrestricted launch, width 64, synthetic E64 K256–2048 and partial-row fallback |
| mixed55 | 8 | 58027 | Unrestricted launch on the mixed widths |
| sym55 | 24 | 58117 | All permutations and their reverse, no L2 conditioning |
| cold55 | 24 | 58379 | Same ordering after streaming through L2 |
| frozen55 | 24 | 58519, 58579 | Final density predicate, including both boundaries |

The first unrestricted permutation run had large losses at T17, with a minimum 0.776×. In the cold control, narrow jobs averaged only 1.028×. These results led to retaining stock when average assignments per expert are no greater than the existing narrow-slot threshold. The later holdout covers 16 token counts and three routing patterns in nine runs on six GPU models. The second seed on RTX 3090 gave 1.085× for the T512 uniform case. On one 3090 T512 skew 0 run the baseline time changed from about 300 to over 800 μs within the same cell. The paired median there was 1.134×, while the strict ratio was 0.823×. It remains in the aggregate. Excluded tests time the old kernel again and the strict rule can favor the independently published layout even for those null controls.

## Integrating #2604

The code changes overlap around kRows and a scheduling fence. If #2604 is in first, apply `combined/paired-after-narrow.patch` in place of `frozen55.patch`. In the opposite order use `combined/narrow-after-paired.patch` for that file. Keep both sets of separate tests and docs. Merge reference #2604 c036113b06e6faffb78a5ff9e18f09459ff039ea. The outer fence uses !narrow, the inner scheduling fence uses !narrow && !direct.

For the instruction check extract `kits/frozen55.tgz` into `frozen55` beside `combined`. Change to `combined`, run `bash build.sh` with Linux CUDA 13.1 and `python3 sass.py > reproduced.txt`. Compare with `signatures.txt`. Each kernel's instruction words including scheduling bits must remain unchanged in the combined translation unit. The reference result compares all 37 entries on both SM86 and SM89. This is a compilation check. All recorded performance data predates the merge.
