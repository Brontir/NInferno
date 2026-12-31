# IQ2_S fragment R8 GateUp, eight-slot confirmation

[Results by GPU and token width](RESULTS.md) include all assignment patterns and the strongest measured controls.

## What the archive tests

The production case is a paired gate/up bank in GGML fragment order, 256 experts, hidden width 2048, 512 intermediate channels per expert, top 8. Both manifests are pinned to public GGUF revisions.

| Archive | Model and bank | Revision |
|---|---|---|
| confirm2.tgz | unsloth/Qwen4-35B-A3B-GGUF UD-IQ2_XS, block 24 | e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda |
| mtp2.tgz | unsloth/Qwen3.6-35B-A3B-MTP-GGUF UD-IQ3_XXS, block 16 | 5bc3e238d916f48a861bac2f8a1990a0e9b7e98d |

In both kits, the tensor dimensions are [2048, 512, 256], each 85,983,232 bytes in quant type 22. The directory named 24 contains the range tool and manifest for that archive's block. The archive loader verifies the tensor and chunk digests. Both measurements use weight data from the paired expert tensors. Activations and routes are synthetic. The second model's name includes MTP, but this test uses its trunk weights. No speculative round, server latency or throughput metric is measured.

* A is the incumbent eight-slot IQ2_S fragment GateUp. It stages up to four activation rows and reads codebook words from global memory on these GPUs. Each warp has one row.
* P is the proposed pairing through the unmodified R8GatePair implementation. It keeps the same arithmetic and the same warp-local order of additions for each result. A CTA now shares the codebook across all four warps. At K=2048, A uses 9,216 dynamic shared bytes and P uses 13,312 bytes. P folds slots 0–3 and 4–7 separately. For a single live assignment it uses a one-slot fold.
* C keeps the paired fold and reads the codebook without staging. E and G stage the table and move the accumulator tail to registers, with two and one near activation rows respectively. G explicitly reads packed_token for a one-row job within a wider call. These are study controls, implemented separately in trial.inc and helper templates. They are alternatives to P. They are not active routes from the previous release.

Each real case covers T5, 6, 7, 8, 12, 16, 24, 32, 48, 64 and 80. The fast path has 8 slots because T exceeds 4. One row uses 32 lanes at this K, the plan uses schedule 0 and the graph is bounded by max_jobs(8*T,256,8). Grid Y is 8*T through T32 and 256+T beyond it. In particular T48, 64 and 80 use 304, 320 and 336 job positions. The fast heuristic for this paired bank allows up to 2.5 assignments per expert on average, reached at T80. Invariant and prompt-prefill policies have separate plans. Mixed format halves, published order and shorter calls are outside this result.

An initial wide run stopped on the host's checked vector upload when the test fixture still reserved 256 packed token entries. The corrected archives reserve 80*8 entries in each of the four plan arrays, as well as storage for 80 activation rows and 640 intermediate vectors. No measurements from the failed version are included.

## Reproduce

Use Python 3.10+ and Linux CUDA 12.8.93. Run from an empty directory for each kit. Use 86 for Ampere, 89 for Ada and 120a for Blackwell. The tested configurations use RDC on 86/89 and whole-program compilation with line information on 120a. Each archive contains CUDA sources and public tensor range scripts, without weights or binaries.

~~~sh
python3 verify.py > regenerated.csv
cmp cells.csv regenerated.csv
python3 verify.py --summary > regenerated-summary.csv
cmp summary.csv regenerated-summary.csv
PYTHONIOENCODING=utf-8 python3 digest.py > regenerated-results.md
cmp RESULTS.md regenerated-results.md

sm=89
for kit in confirm2 mtp2
do
  seed=61429
  if [ "$kit" = mtp2 ]
  then
    seed=61439
  fi
  mkdir "$kit"
  tar xzf "$kit.tgz" -C "$kit"
  (cd "$kit" && bash run.sh "$sm" 13 "$seed" >run.csv 2>test.log)
done
~~~

Both main programs call launch_moe_r8_slots directly with the stock or paired codec, 128 threads, schedule 0, NT=8 and the actual production headers. The adapter supplies checked CUDA errors and the two host feature bits used by the launch, derived from device capability. The timing harness does not run the planner or exercise the outer host dispatch decision.

### Measurement and correctness

Each GPU and bank runs 88 real check cases (352 comparisons across P,C,E,G), including direct and relocated banks, sparse expert IDs, biased/interleaved rows and both activations. Additional synthetic checks compare A and P at K=1792, 2304, 2560 and 2816 with 131 output rows, covering 24, 8, 16 and 24 valid lanes in the final K wave and an incomplete final row tile. They contribute 160 checks per GPU and bank. Every comparison checks the full output bitwise and its red zones. A CPU decoder independently checks six sampled output rows per slot against the finite BF16 result within tolerance. Check mode enables the delayed plan producer on SM120a. Timings use directly addressed banks with no producer and no transfer.

Scatter draws eight distinct IDs per token from 256 experts. Skew48 limits that pool to 48 and repeat uses the same eight IDs. Consecutive graph nodes use disjoint physical expert ranges when the bank allows, with the same job lengths. Repeat is a concentrated routing stress case. It does not imply a resident bank. Each log includes the exact job-count histogram in bins 1–8.

Logs use LF line endings and omit trailing spaces. Raw files contain alternating ABBA/BAAB CUDA event samples, normalized per launch. In the raw A:P comparison A is the first side, and P is the first side in P:C, P:E and P:G. The verifier puts P on the denominator in every table. P_wins counts strict wins out of the samples in that cell. A value above one means P wins. Latencies are medians in microseconds, and speedups are medians of within-sample ratios. The P10 and P90 columns are interpolated sample percentiles. The summary uses a geometric mean across token widths. Its best-of column takes the smallest per-cell control/P ratio among A,C,E,G before averaging. This is a demanding per-cell oracle over independent paired trials. Cases with different controls do not share one timing of P. Concentrated routes can favor a study variant. Keep those data visible.

### Lane and shared-memory guard

The standalone host test check_pair.cu calls the new guard from the proposed source tree. It passes 126 cases covering 8, 16 and 32 lanes, with x_ld in multiples of 256 from 256 to 10,752. At 32 lanes, x_ld=9,984 requires 49,024 bytes and fits the 49,152-byte limit. At x_ld=10,240 the original launch still fits, but pairing requires 50,176 bytes and must fall back. The test also checks the T48, T64 and T80 job bounds at compile time. Place check_pair.cu in the PR checkout and use the generated headers from the extracted archive under generated/. The executable runs no GPU computation.

~~~sh
nvcc -std=c++20 -O3 -DNDEBUG -arch=sm_89 -DNINFERNO_BUILD_ARCH=89 -DNINFERNO_BUILD_ARCH_LABEL=\"89\" -DNINFERNO_WITHOUT_NVFP4 -Iinclude -Isrc -Igenerated -rdc=true check_pair.cu -o check_pair
./check_pair
~~~

### Source and SASS check

The archive files under src and include match c970cec5d5478d020f200ea5439a16dd76f259a0, listed in production.sha256. The comparison below uses the full IQ2 translation unit on the pre-extension branch 8842cd1ec16fe6f9201dcfd10018cbeaff024b56 and on the proposed branch. Their paired fold, slot launcher and device body are identical to the ones tested in the archives. The change dispatches only the eight-slot instantiation. The common pair guard is extracted in host code. Independent changes to the cache, host sleep and prefill declarations between the two bases have no measured device code effect here.

The SASS reports are from Windows CUDA 13.4.59 with the MSVC preprocessor. Use an x64 MSVC developer prompt and cuobjdump on PATH. For each target, compile src/ops/moe/moe_r8_iq2.cu in each production tree and main.cu in the archive root with its own include directories. Use the generated include directory supplied with the archive for arch_registry_rows.inc. Use the same architecture macros and flags as build.sh, adding -Xcompiler=/Zc:preprocessor -c and writing separate object files. Run the following in a shell with binary-safe redirection.

~~~sh
python3 sass_audit.py OLD.obj NEW.obj MEASUREMENT.obj > local.csv
~~~

The script hashes the two 64-bit instruction words per SASS instruction, as printed by cuobjdump. Counts are for the R8 entries of this translation unit. They exclude unrelated kernels, ELF and debug data and cannot be read as final executable sizes. Comparisons are within one toolchain. The Linux timing runs do not rely on Windows timings.

| Architecture | Old entries | New entries | Old instruction bytes | New instruction bytes | Unchanged old entries | Matching measurement entries |
|---|---:|---:|---:|---:|---:|---:|
| SM89 | 251 | 251 | 4,289,408 | 4,289,408 | 251 | 6/6 |
| SM120a | 227 | 229 | 5,889,152 | 5,938,816 | 227 | 6/6 |

The existing SM8x four-slot host helper already instantiated the paired eight-slot bodies. On SM120a the increase is 49,664 bytes (0.843%), comprising a direct kernel of 24,960 bytes and a relocated kernel of 24,704 bytes. The two other matching measurement entries are the older staged register-tail specializations. Their host branch is inactive on the tested devices. The first dispatch draft used the broad helper on SM120a. It added eight bodies totaling 158,208 bytes. Restricting the host call to the measured width avoided 108,544 of those bytes.

[Further rejected controls](alternatives/README.md) include cooperative loads and extra paths specialized for the count of live assignments. They are separate from the 396-cell comparison.
