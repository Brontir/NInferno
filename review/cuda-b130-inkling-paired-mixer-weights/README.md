# Paired depth mix output

Base a441c49ca436cce2f08ec9bf0f207c0695065222. Extract into an empty directory and run with Python 3.11 or later.

    python3 verify.py > fresh.csv && cmp fresh.csv cells.csv
    python3 summary.py > computed.csv && cmp computed.csv stats.csv
    python3 check.py /path/to/branch
    mkdir dp2 && tar xzf kits/dp2.tgz -C dp2
    (cd dp2 && bash run.sh 86 7 76811 > run.csv 2> test.log)

Use 86 on Ampere and 89 on Ada with CUDA 12.8.93, or 120a on Blackwell with CUDA 13.4.59. Linux with RDC on 86/89, full-target builds on 120a. The 120a test logs include the compiler overlay, the initial image version log predates it. The 5070 Ti host started at P5, 1350 MHz for dp2. Compare the paired runs on each device. Archive hashes are in kits.csv.

The kits fetch small SHA-checked FP32 residual and message query ranges from unsloth/Inkling-2-Mini-GGUF revision 8078d149286eec7193795413b9e0643da6d11fa1. No weights are bundled. BF16 activations use a seeded generator. The tests use the exact two entry points extracted from src/ops/inkling2/inkling2.cu. The output-only case (producer 0) first checks the full producer and output, then measures just the second launch using the same scratch and 24 input addresses. The other case measures 24 complete pairs. These are isolated latency measurements.

- dp, seed 76747, blocks 6, 7, 11, 13 and 17. A is the original pair. F fixes the original loop at nine chunks with both barriers. P sums over nine chunks with the narrowed warp. W adds preloading. N repeats the sums in multiple warps. D also preloads but checks the actual chunk count at each of up to nine iterations. P, W and N lost to A on all boards. Each test includes a zero / signed-zero stress case per layer.
- dp2, seed 76811, blocks 6, 10, 11, 16 and 17. New layers 10 and 16 and independent activations at T1, 2, 3, 4, 6, 8, 12 and 16. A is the original, B is the proposed D implementation and F the nine-chunk control. Smaller widths use generated query vectors with T1 and T8 timing on the layer 10 and 17 shapes, plus T4 stress on all five patterns. Each active grid and symbol is checked. BF16 outputs and FP32 scratch bytes are compared across all generated states. A sampled CPU oracle checks scores and final mixed values in FP64 for the last column of the initial input. Only the outputs are compared to this real-valued oracle. The two CUDA variants must agree bytewise.

Each row contains two A and two candidate readings in alternating ABBA and BAAB order. Each reading averages two graph replays. The displayed cell times are medians of the seven pair means and the speedup is the median of the seven paired ratios. Group speedups are geometric means. "eligible" denotes 2304, "boundary" the smaller legal grid heights. "new" contains layers 10 and 16 only in dp2. stats.csv reports the median per-cell time difference separately from the two absolute medians.

counts.csv is the count of depth_pair_out_kernel grouped by profile, T and launch geometry from the earlier SM89 synthetic graph fixture (ed4406f4e, edbefore.csv in the filter-combine packet). The paired guard and graph geometry are unchanged through a441c49ca. It measures exposure only. The new tests exercise the paired kernels and verify their graph symbols. They omit the host planner and other model ops.

sass.csv came from cuobjdump on standalone Windows MSVC CUDA 13.4.59 objects with the architecture settings in run.sh. Compile the stock and patched src/ops/inkling2/inkling2.cu and dp2/main.cu and run

    python3 sass.py 86 old86.obj new86.obj bench86.obj 89 old89.obj new89.obj bench89.obj 120 old120.obj new120.obj bench120.obj > code.csv

The script compares the padded instruction words across 81 prior entry points. The active pair sum and both original and revised pair output kernels match the standalone test on all three targets. Toolkits and build flags can affect instruction hashes.
