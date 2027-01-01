# Paired tanh updates before controller RMS

Current base 2727af5839946619ad7cd9c51e4bc0475e9b242f. Source kits were cut at 8a54a60bd. The Inkling 2 CUDA unit, common reduction header, model call and repository test have identical source at both revisions. No model weights are bundled. From an extracted archive with Python 3.11+ use

    python3 verify.py > fresh.csv && cmp fresh.csv cells.csv
    python3 summary.py > computed.csv && cmp computed.csv stats.csv
    python3 check.py /path/to/branch
    mkdir cn2 && tar xzf kits/cn2.tgz -C cn2
    (cd cn2 && bash run.sh 86 7 76917 > run.csv 2> test.log)

Linux, CUDA 12.8.93 on SM86/89 with RDC, CUDA 13.4.59 on SM120a full-target. Set the first argument to 89 or 120a as appropriate. For SM120a, test.log shows the compiler overlay, while version.log describes the original image. The 5070 Ti and 5080 reported 1350 and 172 MHz before compilation in cn2. Those are idle snapshots. Compare timings within each board.

Each fetch downloads a verified public attention normalization vector of 9216 FP32 bytes from unsloth/Inkling-2-Mini-GGUF revision 8078d149286eec7193795413b9e0643da6d11fa1. All held-out weights round trip exactly through BF16. Current, message, gain and forget use generated BF16 data. Kind 1 has a common current and natural alignment. Kind 3 gives all controllers distinct input planes and offsets them and the outputs by four bytes to exercise the API alignment. All three groups use the same real norm vector. No full model or projected gain/forget values were measured.

## Experiments

cn1 uses seed 76879 and layer 9. The original controller_norm_kernel is A. B trims to five passes and F also fixes width. D and E use two or three groups of 256 physical threads and publish a single shared scale. W, X, Y repeat the final warp fold for two, three or four groups. At T1, 2, 3, 4, 6, 8 the three-group X measured 1.304×. The screen also included wider grids, with a four-group loss at T32. Epsilon in this initial screen was 1e-5.

cn2 uses a fresh activation seed 76917, saturated stress values, layer 15 and the model epsilon 1e-6. X is the production implementation with a compact array of 1152 FP32 squares. A, B, F, E and W are retained controls. T1 through T8 use 768 threads under the guard, T9 uses the unchanged 256 threads. The function route contains the actual production launch tail following existing host validation, with explicit counts for the SMs and heads. Its boundary test captures and inspects 72 launch combinations, including guard refusals. It does not execute null-input graphs. The active timing cases execute on real buffers, compare every BF16 output byte and also verify the symbol and geometry on every node of the candidate graph. The linked repository test covers the public API.

Each CUDA graph contains 24 grouped launches. Four graph replays per timing, two readings per arm, randomized ABBA or BAAB order. Medians of seven per-arm pair means give cell timings, medians of their paired ratios give cell speedups. Group times are medians, group speedups geometric means. In cn1 the field wk is a placeholder. In cn2 it marks guard eligibility. best_ABF divides X's speedup over A by the greater of 1, B's and F's speedup in that cell. best_ABFEW also includes two intermediate implementations of the same physical layout. Both comparisons are normalized to A and indirect.

The application path is the three-element call to try_inkling2_control_norm in src/models/inkling2/pass.cu. It follows gain/forget materialization on repeated passes. It is independent of whether Down was grouped. counts.csv counts controller_norm_kernel by profile, T and geometry from the synthetic SM89 model graph edbefore.csv in the filter-combine packet at ed4406f4e. That fixture measures reach and has 24 such Q/K/V calls at each measured width. The new route has the same number of launches. It changes only the number of threads and the symbol. This is separate from the input-pair normalization in #2625.

## Additional SASS, ELF and PDL checks

Use a stock checkout, the patched checkout, the standalone cn2 source and the patched checkout with #2625 applied. For the last one, apply only the source and test delta of 10d7109313cc1358a0d676b8157539f5dcda4e94. Both orders give the same files at these paths. On the measured Windows objects the source and test SHA-256 with LF endings were 33608992a68a8f422911e5ae4aca8beabb15cef19ad2517c0fd0a0f1da5799bf and c81349896d0c63beedfaa1a0184422fb7047e12169f622e8dc819f83ad4e241f respectively.

Compile src/ops/inkling2/inkling2.cu in each checkout and cn2/main.cu separately, using the architecture flags in build.sh, -c and the normal include, src and generated header directories. Name the four objects old, new, bench and combined plus the SM number. The recorded build used MSVC with -Xcompiler=/Zc:preprocessor and CUDA 13.4.59. Example verification commands follow.

    python3 sass.py 86 old86.obj new86.obj bench86.obj combined86.obj 89 old89.obj new89.obj bench89.obj combined89.obj 120 old120.obj new120.obj bench120.obj combined120.obj > code.csv
    nvcc -arch=sm_86 --device-link new86.obj -o link86.obj
    nvcc -arch=sm_89 --device-link new89.obj -o link89.obj
    nvcc -arch=sm_86 --device-link combined86.obj -o both86.obj
    nvcc -arch=sm_89 --device-link combined89.obj -o both89.obj
    python3 audit.py 86 link86.obj linked 89 link89.obj linked 120 new120.obj full 86 both86.obj combined 89 both89.obj combined 120 combined120.obj combined > measured.csv
    cuobjdump --dump-elf link89.obj > sections.txt
    cuobjdump --dump-resource-usage link89.obj > resources.txt
    cuobjdump --dump-ptx new120.obj > instructions.ptx

sass.py checks all 81 preexisting padded instruction streams on the isolated patch, then compares the launchable control kernels with the bench and combined build. The extra five-pass variant in the bench is a timing control. The combined build adds three input-pair normalizations and preserves all 82 entries from this patch.

audit.py compares the .nv.shared section and resource report and checks for zero stack and local memory on the new kernel. The source has 4608 bytes of pair squares and 32 bytes of warp totals. The linked SM86 and SM89 object reports 4640 bytes. The SM120a ptxas listing reports 4640 bytes and the ELF and resource report show 5664 bytes including the target's additional 1024-byte allocation. Registers are 35, 35 and 36 respectively.

The host uses ordinary stream launches. PDL is compiled out below SM90. Keep the PTX in the SM120a object for the audit. It checks all four controller normalization entries for griddepcontrol, and the attention join entries as a positive control. Each full build had zero instructions in those controller kernels and 15 in the attention join group. No PDL dependency was introduced. These are structural checks on the scoped CUDA units and can vary with compiler versions.
