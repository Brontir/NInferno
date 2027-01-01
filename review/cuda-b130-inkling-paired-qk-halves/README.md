# Paired key reduction in Inkling 2 attention

These are isolated operation timings and byte comparisons. The public UD-IQ3_XXS GGUF bias ranges are from unsloth/Inkling-2-Mini-GGUF revision 8078d149286eec7193795413b9e0643da6d11fa1. Each kit carries a manifest and a script for three 65,536-byte ranges. The measured sliding and global paths use the relative biases from blocks 14 and 17. Queries, key and value caches, gates, positions and synthetic sink inputs are generated locally.

## Reproduce

Use Python 3.11+ in the unpacked evidence.

    python3 verify.py > fresh.csv && cmp fresh.csv cells.csv
    python3 summary.py > computed.csv && cmp computed.csv stats.csv
    python3 check.py /path/to/branch
    mkdir qk7 && tar xzf kits/qk7.tgz -C qk7
    (cd qk7 && bash run.sh 86 9 76391 > repeat.csv 2> repeat.log)

Use CUDA 12.8.93 on Linux for 86 (Ampere) or 89 (Ada), and CUDA 13.4.59 for 120a. version.log describes the base image. Blackwell test.log records a compiler overlay. The SM86/89 build uses RDC. The SM120a build does not use RDC. On supported targets cuobjdump prints an additional instruction inventory. SHA-256 sums in kits.csv cover the uploaded bundles. Only machine-specific temporary directory names were replaced in compiler logs.

## Scope of the test

The measured launch uses the existing 128-wide, three-query-head specialization with 24 query heads and 8 KV heads. A 128-thread block reduces adjacent keys. The first XOR at distance 16 duplicates each sum across the two half-warps. One half finishes key zero, one finishes key one. All lanes execute each shuffle and the FP32 additions still follow 16, 8, 4, 2, 1. On SM12x the hardware path instead broadcasts weights after a shared maximum. All lanes perform the two broadcasts, with exact zero restored after the second broadcast if the odd key is absent.

qk7 includes timed complete short attention calls at T1 to T8, 7,013 keys, ring and paged addressing, a 1,024-key sliding window or global attention. It adds shorter rows, forced split counts and two-batch cases through T16. Splits otherwise follow min(16,ceil(2 SMs / (8 columns))). Correctness cases also cover odd lengths and split counts 1 to 16. Timed split cases include the existing gated wide join. The gate uses the query plane as synthetic gate values. Correctness compares output bytes, guards and all FP32 split records for both join forms when the join is used. Each run also checks 16,256 values of the ungated reference against a scalar CPU calculation. The byte checks use rotation zero, the event graphs rotate KV storage according to the rot and graphs columns in run.csv.

The driver measures ABBA and BAAB samples alternately, shuffles candidate order per round and times three graph replays per event pair after warmup. cells.csv gives the per-cell median stock and candidate microseconds and median paired ratio. stats.csv reports median cell times, geometric mean speedup, minimum ratio, count reaching 1.05× and median savings in microseconds. The full model was not timed.

## Search history

- qk at 7 rounds and seed 76247 compared the split tree, a closer fold and accumulator transposition. qk2 used 7 and 76301 and added half-warp softmax alternatives.
- qk3 used 9 and 76313 and qk4 used 11 and 76331. They confirmed score broadcasts on SM86/89, including a separate non-RDC control in qk4. An early RTX 3090 run in qk3 exited during initialization. Its empty events, error and later successful rerun are retained.
- qk5 used 9 and 76369. The conditional broadcast kept SM12x gains close to 2.6%. Its measurements motivated the unconditional broadcast before zero selection in qk7. The seed changed and both controls were retained in qk7. Use qk7 to verify the final implementation against ed4406f4e. Earlier screens predate the final patch.
- qk7 A is stock, B broadcasts scores, P is the production choice, U omits the explicit zero after the broadcast, X selects zero through integer masking, V uses the earlier conditional shuffle. On SM86/89 P retains score broadcasts. X and P were essentially tied overall. P expresses the old zero rule directly.

## Object comparison

sass.csv came from cuobjdump on standalone Windows MSVC CUDA 13.4.59 objects, using the architecture flags in build.sh. Compile the old and new src/ops/inkling2/inkling2.cu and qk7/main.cu and give each set of three objects to the script. It compares all instruction words including padding and prints differences on stderr.

    python3 sass.py 86 old86.obj new86.obj bench86.obj 89 old89.obj new89.obj bench89.obj 120 old120.obj new120.obj bench120.obj > code.csv

The old and new timed kernels matched their production counterparts. Only attention_kernel<3,true> changed in the TU. Compiler versions and build flags may affect the instruction stream.
