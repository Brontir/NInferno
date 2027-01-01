# NVFP4 grouped FP16 Down under a 16-slot plan

Use Python 3.11+, CUDA 12.8 with nvcc and Bash on Linux. Use a disposable directory and a GPU at SM 86 or 89. No weights are bundled. fetch_public.py downloads just the public byte ranges in manifest.json, checks SHA-256 and keeps files next to the script. Run w4 first for the final candidate. Paths below assume the extracted packet as the working directory.

    python3 verify.py > computed.csv && cmp cells.csv computed.csv
    python3 summary.py > aggregate.csv && cmp stats.csv aggregate.csv
    python3 check.py /path/to/branch
    mkdir w4 && tar xzf kits/w4.tgz -C w4
    (cd w4 && bash run.sh 86 9 76229 > repeat.csv 2> repeat.log)

Use 89 on Ada. A successful call prints PASS to stderr. Test input randomness in the C++ driver is pinned. The router has genuine weights and synthetic activations. GPU clocks and new host software will vary. To inspect the actual file's type inventory without fetching the weights run

Save bytes 0 through 11979967 inclusive from https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ3_XXS.gguf to header.bin.
    python3 metadata.py header.bin > table.csv && cmp table.csv tensors.csv

Each kit includes its forecast, public data manifest, build recipe, harness and headers. samples/ holds the original run.csv, test.rc and test.log, with remote scratch prefixes removed from the early Python exception. version.log gives the toolkit. kits.csv pins the distributed sources. check.py checks the prefix and function extractions against the base commit and proposal. A and P use the actual prepared weights and tile functions. The benchmark constructs direct-bank jobs and launches them explicitly. The linked operation test checks real planning and compares against a forced wide plan.

## Timing scope

w4 is primary. A includes the unchanged BF16-to-FP16 preparation plus the production Down projection, P includes the same preparation plus the selected 4-warp narrow projection. The new launch has zero dynamic shared memory. The graph replay excludes the reset of BF16 input, formation of jobs, router, other stages, transfer of weights and fetching files. Inspect main.cu for graph dimensions and exact sentinels. CPU sample checks use raw GGUF bytes. There are 11 widths across 3 placements. Spread 1 uses the real norm, router and correction on synthetic inputs. Spread 0 deliberately concentrates tokens on the same eight experts, spread 2 draws uniform random routes. Use spread 1 for the primary comparison. The others measure sensitivity. All arms compare output bytes.

verify.py computes each paired median. summary.py reports geometric mean and minimum over these medians, count reaching 1.05 and the separate median durations over cells. The median duration ratio can differ from the reported geometric mean. Read cells.csv for every loss. Kernels alone cannot establish a full prompt or token throughput gain.

## History

| Kit | Block | nvcc | Repetitions | Seed | Interpretation |
|---|---:|---|---:|---:|---|
| wide | 8 | RDC | 7 | 76127 | Original screen failed a sample or public fetch. Excluded in full. |
| w2 | 8 | RDC | 7 | 76127 | Synchronize pageable uploads, check inputs and repeats, include per-expert divisors. |
| w3 | 9 | RDC | 7 | 76193 | Compare 2/4/8 warps and launch bounds. V selected. |
| w4 | 16 | non-RDC | 9 | 76229 | Independent held-out layer, seed and widths. Match moe_wide.cu's CMake policy. |

The initial driver let a nonblocking stream consume a pageable upload without waiting and used an incomplete scale fixture. Both were corrected together, so the exact cause of that sample failure is unresolved. The corrected layers all passed. For the rejected initial screen some fetches can vary with public service availability.

sass.csv is from local Windows MSVC CUDA 13.4.59 compilation of source files only. It checks collateral code generation separately from the Linux CUDA 12.8 timings. To reproduce, compile the stock and patched src/ops/moe/moe_wide.cu as separate objects and w4/main.cu as a third, using w4/build.sh flags with -c, the appropriate include directories and no RDC. Run

    python3 sass.py 86 old86.obj new86.obj bench86.obj 89 old89.obj new89.obj bench89.obj > alternate.csv

The tool compares the raw instruction words including padding, ignoring only symbol name discriminators. It prints any differences to stderr. Build-specific padding and instruction schedules may differ across toolkits.
