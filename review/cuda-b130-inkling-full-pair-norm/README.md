# Controller input normalization with one barrier

This packet compares the two Inkling 2 controller input norms against the existing resident FFN and joint Q/K/V paths. No model weights are bundled. From the unpacked packet use Python 3.11+.

    python3 verify.py > fresh.csv && cmp fresh.csv cells.csv
    python3 summary.py > computed.csv && cmp computed.csv stats.csv
    python3 check.py /path/to/branch
    mkdir pn2 && tar xzf kits/pn2.tgz -C pn2
    (cd pn2 && bash run.sh 86 7 76567 > run.csv 2> test.log)

Use 86 on Ampere and 89 on Ada with CUDA 12.8.93, or 120a on Blackwell with CUDA 13.4.59. Linux with RDC on 86/89, full-target builds on 120a. See test.log for the compiler overlay on Blackwell and version.log for the initial image. Scratch directory names are redacted. The archive hashes are in kits.csv.

The helper downloads the 3,538,944 bytes of controller Down weights for the Q, K, V projections in block 9 of unsloth/Inkling-2-Mini-GGUF revision 8078d149286eec7193795413b9e0643da6d11fa1. Each pinned range is verified. The FP32 source values have to round trip through BF16 exactly. Input activations are synthetic. The normalization stage itself takes no learned weights.

kind 0 is the FFN pair, 1 shares a current among three Q/K/V pairs, 2 has three independent currents. Direct cells (wk 0) use T1–8. Chain cells add the current grouped down_triple with 8 or 16 K warps, the same control and order on both sides. They cover T1, 3, 4 and 8 for kinds 1 and 2. They exercise explicit schedules, independent of which one a particular plan selects. The production selector still controls whether the triple fits in L2. The single-pair fallback can itself benefit at the same width.

- pn1, seed 76521, 7 rounds and independent block 16 weights. A current, B trim 16 to 9, C and S generic single-barrier forms, P and Q compress two or four logical lanes. The compressed paths need aligned loads and had several losses.
- pn2, seed 76567 and 7 rounds. A current and B, P, Q as above. D fixes the full width in the existing specialization. F also gives each CTA a fresh reduction area with a single publication barrier. G additionally spells the partial reads as two vector copies. F and G were effectively tied. F keeps the established loop. CTA scratch alone uses 16-byte alignment, with no change to the caller's BF16 operand alignment.

All normalized BF16 output planes, untouched slots and canaries are compared byte for byte. The downstream projections are compared too when requested. There are 24 calls in each graph, three warmups and four replays per CUDA-event duration. Inputs rotate through as many as 24 allocations within 8 MiB. The correctness check reads rotation zero. The timing order is randomized ABBA or BAAB with candidate order shuffled each round. cells.csv gives the medians of both times and of the paired A/B ratios. stats.csv reports medians of the cell times, geometric mean speedup and the median per-cell saving. No service throughput is inferred from these numbers.

check.py compares the scalar expressions, guard and Down chain on a441c49ca436cce2f08ec9bf0f207c0695065222 plus the PR. The captured isolated kernels use a constant width in the benchmark. The production implementation uses the template argument to select it in the new specializations only. The original 8- and 16-pass paths keep their four-byte scratch alignment. Run ninferno_inkling2_test to test both dispatches and neighboring widths via the repository.

sass.csv came from cuobjdump on standalone Windows MSVC CUDA 13.4.59 objects with the architecture settings in build.sh. Compile the stock and patched src/ops/inkling2/inkling2.cu and pn2/main.cu and use

    python3 sass.py 86 old86.obj new86.obj bench86.obj 89 old89.obj new89.obj bench89.obj 120 old120.obj new120.obj bench120.obj > code.csv

The script compares padded instruction words across 81 prior entry points. It matches the three production specializations to arm F and the three stock controls to the prior TU. It excludes the standalone projection control and rejected packed experiments from this comparison. Compiler toolkits can affect the hashes.
