Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

# IQ2 four-step replay

The primary iqhead replay and source patches use 0610e00960f010cf2fc50bee7f644f5ae95dd694, including BF16 and FP8 WideMma. Earlier studies through iqmix precede this merge. The iqmix source was pinned to 897e956dfb39aa746932b33f602dbe876ecdab43. The final reference copies the unchanged wide_kernel from this earlier base under another name. The surrounding tile and codecs use the new base. The source, direct regression and rationale patches are separate. No credentials, models or weights are bundled. These are isolated projection replays using synthetic BF16 activations. Timing includes production activation preparation, physical PDL selection, the wide tile and its collector when needed, with a rotating working set exceeding twice the board's L2. A call to an alternate width uses its own legal plan, buffers and collector as returned by the shipping width planner. This does not constitute a whole-model benchmark.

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
| hands | hands | `FORMAT=16 bash run.sh "$sm" 8 53971 >run.csv` |
| fence | fence | `FORMAT=16 bash run.sh "$sm" 8 53987 >run.csv` |
| fence | fence22 | `FORMAT=22 bash run.sh "$sm" 8 53987 >run.csv` |
| broad | broad16 | `FORMAT=16 bash run.sh "$sm" 8 54361 >run.csv` |
| broad | broad22 | `FORMAT=22 bash run.sh "$sm" 8 54361 >run.csv` |
| grids | grids | `bash run.sh "$sm" 8 54397 >run.csv` |
| iqmix | iqmix | `bash run.sh "$sm" 8 54439 >run.csv` |
| iqhead | iqhead | `bash run.sh "$sm" 8 54451 >run.csv` |

The pinned model is unsloth/Qwen3.8-27B-GGUF, UD-IQ2_XXS, at 4af51b3542f775b0a8e4b310bfb3f17e01c306c9. The 48 SSM output tensors at K 6,144 and 5,120 rows include ten GGUF type 16 (IQ2_XXS), eleven type 17 (IQ2_XS), ten type 22 (IQ2_S), nine type 18 (IQ3_XXS), one type 21 (IQ3_S) and seven other tensors. The final kit checks blk.5, blk.21 and blk.4 respectively for the IQ2 types. Tensor offsets, ranges and checksums are in manifest.json.

The first three studies used a plain store for SSM output and a residual for FFN Down, initially exploring a helper-only entry that proved unnecessary. The five-type grids kit corrected the SSM output to residual addition for the Qwen3 execution path. Its IQ3 losses reject the wider proposal. The final mixed test uses only the three IQ2 types with the residual epilogue and retains all old width alternatives. In an ordinary fast prefill, a standalone 1–64 token call admitting A8 normally takes Ring. A wide call above 1,024 tokens is divided into 1,024-token passes, including a final 1–32 token pass without routing anew. The short rows here represent those tails. For longer lengths only the width selected by wide_grid is counted as a production change.


The extra iqrepeat sample repeats iqhead on another RTX 5090 with the same arguments. It stays separate in the sensitivity section. The verifier restores and checks source files before collecting the samples.
