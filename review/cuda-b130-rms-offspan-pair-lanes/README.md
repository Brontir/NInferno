# Short plain RMSNorm with a partial final pass

The live source data are block 9 and block 15 attn_norm.weight vectors from pinned public UD-IQ3_XXS GGUF files of Inkling 2 Mini, NVIDIA Nemotron 3.5 Lightning 30B-A3B and Gemma 4 26B-A4B-it. Each kit fetches three public FP32 ranges totaling 31,232 bytes, verifies SHA-256, checks finiteness and rounds each coefficient to BF16. Inputs and the other seven widths are synthetic. No model bytes are bundled.

From the unpacked packet use Python 3.11+.

    python3 verify.py > fresh.csv && cmp fresh.csv cells.csv
    python3 summary.py > computed.csv && cmp computed.csv stats.csv
    python3 check.py /path/to/branch
    mkdir rgb && tar xzf kits/rgb.tgz -C rgb
    (cd rgb && bash run.sh 86 9 76679 > run.csv 2> test.log)

Use 86 on Ampere or 89 on Ada with CUDA 12.8.93, or 120a on Blackwell with CUDA 13.4.59 on Linux. test.log records the Blackwell compiler overlay. version.log covers the base image. A separate local object audit uses CUDA 13.4.59 for all three architectures. Scratch path names in compiler output have been redacted.

The short route is inside the existing plain, contiguous, off-span branch. The kernel requires D divisible by four, D between 2,048 and 3,072 exclusive, and eight-byte alignment for all three planes. D=2,560 and the end points already match earlier full-width branches. Two neighboring logical BF16 pairs share one lane. Their sums stay separate until the original last butterfly. The 16-lane shuffles reproduce distances 16, 8, 4 and 2, then the original neighbors add locally. The ordered eight partials duplicate the original lane-zero reduction. One barrier suffices before any output write, including in-place calls.

- rga, 7 rounds and seed 76631. A is the original branch. B uses the existing FinalCheck with the exact pass count. C and D use one barrier with a single tail and one or two BF16 pairs per lane. F and P use two conditional passes in one kernel. The controls include T32 through T256 on public vectors.
- rgb, 9 rounds and seed 76679, uses held-out block 15. A and B remain. P is the final two-pair implementation derived from D. The 254 eligible widths each pass an in-place comparison including the trailing canary, alongside 160 out-of-place checks over ten widths, eight row counts and two alternatives. The eligibility test also excludes four-byte-shifted pointers, other epilogues and longer grids. The new device code comes directly from the production header. The benchmark selects the kernel and checks the address predicate on the host. Repository cases in ninferno_rmsnorm_test exercise the launcher, including the 16/17 boundary and graph replay.

Timing events cover four replays after three warmups. The number of rotating rows per graph is max(4, min(48, 1024 / T)) with integer division. Candidates are shuffled and the paired order is randomized ABBA or BAAB. cells.csv gives per-cell medians and median paired speedup. stats.csv gives median cell times and savings in microseconds, geometric mean speedup, minimum ratio and number of cells at or above 1.05×. The equality checks use the first rotation. No service timings are implied.

sass.csv came from cuobjdump on standalone Windows MSVC CUDA 13.4.59 objects with the architecture settings in build.sh. Compile the old and new src/ops/launcher/rmsnorm.cu with their respective include paths and rgb/main.cu and use

    python3 sass.py 86 old86.obj new86.obj bench86.obj 89 old89.obj new89.obj bench89.obj 120 old120.obj new120.obj bench120.obj > code.csv

The tool compares all prior padded instruction words across TUs. It also checks the timed stock and both new kernels. Compiler and platform differences can change the hashes.
