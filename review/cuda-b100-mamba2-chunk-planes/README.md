Run python3 verify.py here to validate the archived data and reproduce cells.csv.
Extract replay.tgz and copy kits/ beside its contents for the original file layout. The following
instructions refer to the extracted files.

## Fewer barriers and narrow stores in the chunked Mamba2 scan

Builds on #2523 at bd28e87aa. Nemotron 3.5 Lightning 30B runs 23 Mamba2 layers at H64 G8 P64 N128 with FP32 state. The change reaches ordinary native BF16 tensor-core prefill at T≥32. Invariant routes, record and replay, token steps and short scans retain their own paths.

| GPU | T4096 cold µs, #2523 → here | T4096 paired | 23 × saving | T≥256 cold / warm | Worst of 40 |
|---|---:|---:|---:|---:|---:|
| RTX 3090 | 710.66 → 640.00 | 1.1104× | 1.63 ms | 1.1033× / 1.1022× | 0.9775× |
| RTX 4070 Ti | 708.17 → 656.40 | 1.0797× | 1.20 ms | 1.0713× / 1.0718× | 1.0243× |
| RTX 5070 Ti | 901.96 → 854.35 | 1.0557× | 1.09 ms | 1.0456× / 1.0398× | 0.9669× |
| RTX 5080 | 434.18 → 412.67 | 1.0521× | 0.49 ms | 1.0464× / 1.0369× | 0.9604× |

Synthetic XBC and dt with the model's offsets and stride. The 23-layer column multiplies the paired median difference by the call count. No end-to-end timings. The 160 comparisons include other head counts, batch two and boundary lengths. 85 reached 1.05×. Seven fell below parity, all at T33 or T64 on the 3090, 5070 Ti and 5080. The largest slowdown was the 5080 at T64 cold. Blackwell long means stayed below 1.05×. No length or board exceptions.

### Change and controls

#2523 removed a duplicate copy of B. Spend that space on independent scaled planes so the readers of old H and writers of those planes can proceed without an intermediate barrier. The next barrier publishes both planes and the last still protects reuse by the next chunk. Warp zero computes each token's decay once. The existing products stay in the same order. Store split mix by pairs in transposed order, transpose it back with ldmatrix, and assign full adjacent pairs of scaled X to each lane.

Shared bytes rise from 35,072 to 43,392, still allowing two allocations on a 100 KiB SM. Full translation-unit disassembly for sm_86, sm_89 and sm_120a shows 4 → 3 block barriers, 20 → 4 STS.U16 and 44 BF16 HMMA in each state specialization. The first 5–10 % forecast for separation was high, about 3 % at best on long chunks. Reserving extra bytes alone helped little. Pairing X helped more consistently than changing the full X layout. The packet keeps both factorial screens and losers.

### Validation

The confirmation compiled both actual chunked launchers in separate translation units. Each GPU ran 42 untimed state cases plus 20 timed shapes in two cache conditions. Token tails, no-store, FP16, BF16, FP32, state and output bytes, guards, admission and inactive slots were checked. Each shape ran six randomized forward/reverse pairs. Take the median of paired speed ratios and geometric means across T≥256, H64 G8 B1. Before and after times use independent medians of the same pairs. The new in-tree check adds a signed second tap, including future entries, to the existing public exact integer case. A compact build of test_mamba2.cpp passed on RTX 3090, RTX 4080S.

## Reproduce

Run python3 verify.py in this directory to check the hashes, run logs, timing order, cells.csv and results.md. Run from a fresh subdirectory per source archive on Linux. Set arch to 86, 89 or 120a. The captured confirm runs used CUDA 12.8.93 at 86 and 89 with device linking and CUDA 13.4.59 at 120a without it. The shell scripts print the compiler version to stderr.

    arch=86
    for cmd in "pilot 8 103217" "pairs 8 103439" "confirm 12 104129" "public"; do
        set -- $cmd
        name=$1
        shift
        mkdir "$name"
        tar xzf "kits/$name.tgz" -C "$name"
        (cd "$name" && bash run.sh "$arch" "$@" >run.csv 2>test.log) || exit 1
    done

Pilot and pairs directly launch the kernel variants. Confirm builds actual before and after launchers and uses the ordinary prefill scope. A cold CUDA graph runs once after a cache sweep. Warm graphs run 8 times up to T128, 4 up to T1024 or 2 above, with a priming graph and a state reset before the event. Both arms share the same reset, seed and stream ordering.

Public compiles test_mamba2.cpp, the unchanged chunked TU from the candidate and a reduced mamba2.cu with unrelated state dimensions above 128 omitted. A single-device support shim supplies hardware attributes. Use the repository target ninferno_mamba2_test for the full build. Apply full.patch at bd28e87aa992b83431b708d55fa80cc4fe78ea87. The individual patches split code, test and decision notes.

To check codegen use python3 sass.py old.sass new.sass 86 on cuobjdump -sass output of the two full chunked translation units, with the appropriate target label. The codegen tables record static instruction counts. The actual tests use generated activations, no model weights or prompt text.
