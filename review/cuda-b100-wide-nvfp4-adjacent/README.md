Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# Paired NVFP4 replay

The primary nvhead replay and source patches use 0610e00960f010cf2fc50bee7f644f5ae95dd694, including BF16 and FP8 WideMma. Earlier studies through nvmix precede this merge. The nvmix source was pinned to 897e956dfb39aa746932b33f602dbe876ecdab43. The source, direct regression and rationale patches are separate. No credentials, models or weights are bundled. These are isolated projection replays using synthetic BF16 activations. Timing includes production activation preparation, physical PDL selection, the wide tile and its collector when needed, with a rotating working set exceeding twice the board's L2. A call to an alternate width uses its own legal plan, buffers and collector as returned by the shipping width planner. This does not constitute a whole-model benchmark.

## Recompute offline

From this directory run

    sha256sum --check SHA256SUMS
    python3 verify.py

The verifier checks kit manifests, compiler versions, correctness markers and all raw CSV arms. It reverses the candidate patch on the final kit headers and compares SHA-256 digests of the restored files against commit 0610e0096. It also checks the exact packaged patch against the one used for this replay. It regenerates results.md and cells.csv in memory and compares to the supplied copies. Use Python 3.10 or later. Each arm has eight turns. One random order followed by its reverse forms a pair. The displayed times are the medians of four pairwise geometric means. The speed ratio uses the median of the four corresponding ratios and can differ slightly from the ratio of the two displayed medians. Time saved uses the median within-pair difference. Speeds are stock time divided by candidate time. Aggregates use the geometric mean across distinct shapes.

The final mixed run keeps the three existing plans resident together. Each turn shuffles the three stock widths, the candidate when applicable and a second run of the selected stock. It reverses that list on the next turn. For the strict ratio, take the minimum of the median paired ratio, the fastest stock median divided by the candidate median, and the median per-pair ratio to the fastest of all three stock widths and the repeat within that pair. Positions and frequencies can still vary. Earlier phases used serial inter-plan measurements, useful for finding candidates but weaker for comparing width alternatives. Negative and unselected cases are included. The source kits include the predictions recorded before the corresponding runs.

## Repeat with a GPU

Unpack each kit into its own empty directory, change into it, set sm=86, 89 or 120a to match the board and use the matching command below. Linux nvcc was 12.8.93 on Ampere/Ada and 13.4.59 on Blackwell unless the per-board compiler.txt notes otherwise. All builds use -rdc=false, as required by the wide translation units. The public tensor fetchers validate the pinned byte ranges and digests before running.

| kit | sample folder | command |
|---|---|---|
| pilot | nv | `bash run.sh "$sm" 8 54331 >run.csv` |
| controls | nvctl | `bash run.sh "$sm" 8 54379 >run.csv` |
| proof | nvproof | `bash run.sh "$sm" 8 54383 >run.csv` |
| large | nv96 | `bash run.sh "$sm" 8 54401 >run.csv` |
| nvmix | nvmix | `bash run.sh "$sm" 8 54437 >run.csv` |
| nvhead | nvhead | `bash run.sh "$sm" 8 54453 >run.csv` |

The public model is nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4 at bee7596271d1495f6992ae224aefde4410e816b8. Its index contains 23 shared expert pairs. The tested matrices are from backbone.layers.1.mixer.shared_experts. Up has 3,712 rows at K 2,688. Down has 2,688 rows at K 3,712. Each uses 4,988,928 packed bytes, 623,616 E4M3 bytes rearranged for the 128-row swizzle and one FP32 weight multiplier inverted to a divisor then back as in the conversion and resolution paths. The original arrays, URLs and hashes are identified in manifest.json.

The first pilot used a plain store for both Up and Down. Subsequent kits set relu2 for Up, matching moe.cpp. The proof tests complete K and all three remainders with synthetic additional grouped-divisor matrices, plus raw E2M1 and E4M3 conversion checks over 65,536 pairs. The NVFP4 input widens before the FP16 product, and accumulation, growth, collector and output operations remain unchanged. The large screen forces 96 columns to compare other code load combinations. It is not the selected path. The final mixed test is the primary comparison.

The proof's first line contains a literal backslash-n immediately before the first byte-check marker. The verifier extracts that marker as printed. For the final kit the line break was corrected. The unpaired template in the proof is compiled beside the candidate. A separate compilation audit checks the untouched specializations against the base.


The extra nvrepeat sample repeats nvhead on another RTX 5090 with the same arguments. It stays separate in the sensitivity section. The verifier restores and checks source files before collecting the samples.
