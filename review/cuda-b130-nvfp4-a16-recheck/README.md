# Addendum to #2609 after #2597

Use these instructions on ed4406f4e65e5543b89f468d46144db6d899b633 with the PR applied. The original bundle still reproduces its earlier measurements. Its check.py pins the earlier commit including moe_step_tile.cuh. Use this addendum's check.py and kits/ned.tgz to reproduce the rebased implementation. Keep the two sets of timings separate.

    python3 verify.py > fresh.csv && cmp fresh.csv cells.csv
    python3 summary.py > recomputed.csv && cmp recomputed.csv stats.csv
    python3 check.py /path/to/branch
    mkdir ned && tar xzf kits/ned.tgz -C ned
    (cd ned && bash run.sh 86 9 76377 > run.csv 2> test.log)

Use 89 on Ada, CUDA 12.8.93, Linux and Python 3.11+. The public GGUF ranges are pinned in manifest.json. The script fetches and verifies their SHA-256 digests. The same 48 checks, 59,520 CPU samples and exhaustive 256 scales × 65,536 code words × four positions run for each successful trial. The new template helper in the step tile remains at its default. Both baseline and candidate include that revision. Scratch path names in compiler logs are redacted.

The short subset contains T1–8 with direct router spread, separately at W4 and W8. The all subset also includes repeated, rotated, relocated and longer cases. stats.csv reports median cell times and geometric means of paired speedups. Cross-order compares the faster of the two measured stock calls with the faster candidate at fixed GPU, run and T. Repeated cards are retained as separate runs when pooling. These kernel times do not measure throughput.

sass.csv came from standalone Windows MSVC CUDA 13.4.59 -rdc=true objects for ed4406f4e and this branch (src/ops/moe/moe_gemm_nvfp4.cu), plus the kit main.cu, compiled using the architecture flags in build.sh. The script compares instruction words and reports differences on stderr.

    python3 sass.py 86 old86.obj new86.obj bench86.obj 89 old89.obj new89.obj bench89.obj > code.csv
