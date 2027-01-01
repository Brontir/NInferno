# Partially filled final pass in the exact ring

Reviewer experiment for #2460 at e3e744887b7e1683cbeea6c329a3c07067662d1f. The original host-only change in the PR remains separate. This addendum has an optional device patch. The results fall short of a consistent +5% across all affected lengths. The strongest evidence is at 61-63 tokens.

## What was measured

The before arm uses #2460 grouping and its unmasked multi-pass kernel. The mask arm changes only the multi-pass kernel. The joined arm also admits a partially filled final pass. The screen allowed filling a physical 32-token pass with 17-31 live tokens. Trials below 29 sometimes regressed, so both later kits keep those narrower tiles unchanged. Final passes of 29-32 are already 64 columns in #2460. The optional patch keeps a fixed physical stride of 32 and communicates a separate logical bound to each participating block. The L2 budget, eight-pass cap, grid capacity and original cost comparison can still leave the launch plan unchanged. No board names or model names enter the patch.

| Run and population | Cells | Schedule changed | Median vs #2460 | Range vs #2460 | At least +5% | Median vs per-turn faster control |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| screen, tail 17-20 | 54 | 53 | -1.03% | -11.64% to +23.04% | 11 | -2.04% |
| screen, tail 21-24 | 54 | 53 | +1.55% | -7.08% to +29.28% | 18 | +1.05% |
| screen, tail 25-28 | 72 | 70 | +4.39% | -3.92% to +38.26% | 34 | +4.33% |
| screen, tail 29-31 | 144 | 134 | +6.15% | +0.15% to +35.35% | 83 | +6.05% |
| screen, tail 32-32 | 72 | 0 | +0.85% | -0.05% to +2.93% | 0 | +0.00% |
| proof, tail 29-31 | 324 | 262 | +4.32% | -0.25% to +34.57% | 137 | +3.31% |
| proof, schedules that changed | 262 | 262 | +5.22% | +0.71% to +34.57% | 137 | +4.44% |
| RTX 3090 changed | 96 | 96 | +6.25% | +0.82% to +34.57% | 56 | +6.03% |
| RTX 4090 changed | 94 | 94 | +6.27% | +1.98% to +29.27% | 62 | +6.20% |
| RTX 5070 Ti changed | 72 | 72 | +3.30% | +0.71% to +8.33% | 19 | +2.47% |
| proof, T61-63 with tail 29-31 | 54 | 54 | +7.37% | +1.98% to +34.57% | 39 | +7.14% |
| proof, T93-95 with tail 29-31 | 54 | 45 | +4.58% | -0.20% to +23.81% | 24 | +3.55% |
| proof, T125-511 with tail 29-31 | 216 | 163 | +3.05% | -0.25% to +19.85% | 74 | +2.35% |
| proof, aligned controls | 144 | 0 | +1.02% | +0.00% to +3.23% | 0 | +0.00% |
| proof, 28-tail controls | 36 | 0 | +0.13% | -0.14% to +1.99% | 0 | +0.00% |
| audit, tail 29-31 | 324 | 268 | +3.81% | -0.50% to +37.35% | 136 | +2.97% |
| audit, schedules that changed | 268 | 268 | +5.14% | +0.15% to +37.35% | 136 | +4.31% |
| RTX 3090 changed | 96 | 96 | +7.21% | +0.66% to +37.35% | 63 | +5.91% |
| RTX 4090 changed | 94 | 94 | +6.49% | +1.60% to +28.31% | 52 | +6.21% |
| RTX 5080 changed | 78 | 78 | +2.64% | +0.15% to +11.61% | 21 | +2.02% |
| audit, T61-63 with tail 29-31 | 54 | 54 | +8.65% | +0.18% to +37.35% | 42 | +8.09% |
| audit, T93-95 with tail 29-31 | 54 | 51 | +5.19% | +0.27% to +26.12% | 27 | +4.07% |
| audit, T125-511 with tail 29-31 | 216 | 163 | +2.90% | -0.50% to +21.20% | 67 | +1.92% |
| audit, aligned controls | 144 | 0 | +0.52% | -0.50% to +4.18% | 0 | +0.00% |
| audit, 28-tail controls | 36 | 0 | +0.01% | -0.38% to +2.18% | 0 | +0.00% |

Each row weights each GPU, shape and length once. Within a cell the ratio is 100 x (median(before / joined) - 1) over shuffled turn-matched comparisons. The conservative alternative uses the lower time of before and mask in every turn. This includes an option outside the production baseline. Results from one board or model are correlated.

The final audit had 268 cases where grouping changed and all 268 improved. Among 324 tail-eligible cells, 56 did not change grouping. The median for all 324 was +3.81%, for the changed 268 +5.14%, and for the latter against the faster control +4.31%. The 5080 median on changed calls was +2.64%. The 144 aligned controls ranged from -0.50% to +4.18%. The revised device code is used for aligned groups too. Screen and proof used earlier code and must not be pooled with the final audit.

| Board | Matrix op | T | #2460 us | Mask only us | Joined us | vs #2460 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| RTX 5080 | add 4096x12288 | 63 | 75.98 | 75.98 | 73.68 | +3.12% |
| RTX 5080 | add 5120x17408 | 63 | 127.18 | 127.18 | 124.88 | +1.84% |
| RTX 5080 | gate 12288x4096 | 63 | 145.66 | 145.66 | 145.41 | +0.18% |
| RTX 5080 | gate 17408x5120 | 63 | 279.04 | 279.51 | 264.66 | +5.32% |
| RTX 5080 | store 4096x4096 | 63 | 31.49 | 31.23 | 28.67 | +9.82% |
| RTX 5080 | store 6144x5120 | 63 | 50.69 | 50.94 | 47.10 | +7.57% |
| RTX 3090 | add 4096x12288 | 63 | 119.94 | 119.94 | 103.81 | +15.39% |
| RTX 3090 | add 5120x17408 | 63 | 191.62 | 191.87 | 172.03 | +11.17% |
| RTX 3090 | gate 12288x4096 | 63 | 219.52 | 218.88 | 207.10 | +6.13% |
| RTX 3090 | gate 17408x5120 | 63 | 434.82 | 434.94 | 424.06 | +2.64% |
| RTX 3090 | store 4096x4096 | 63 | 57.47 | 57.47 | 41.98 | +36.28% |
| RTX 3090 | store 6144x5120 | 63 | 93.44 | 93.44 | 76.29 | +22.35% |
| RTX 4090 | add 4096x12288 | 63 | 61.57 | 61.57 | 56.58 | +8.82% |
| RTX 4090 | add 5120x17408 | 63 | 106.11 | 105.98 | 98.82 | +7.36% |
| RTX 4090 | gate 12288x4096 | 63 | 114.56 | 114.56 | 106.62 | +7.57% |
| RTX 4090 | gate 17408x5120 | 63 | 245.63 | 245.50 | 196.99 | +24.69% |
| RTX 4090 | store 4096x4096 | 63 | 27.26 | 27.26 | 21.25 | +28.31% |
| RTX 4090 | store 6144x5120 | 63 | 40.32 | 40.32 | 35.84 | +12.50% |

## Exposure, memory and correctness

* Exact activations use invariant routing in src/models/qwen3_5/program/qwen3_5_execution.cpp. On SM80+ a supported dense non-NVFP4 weight can use RingMma through src/ops/generic/route_authorities.cpp. GPU measurements cover Q4_K only. The 17 codec compile and planning checks include types that have a different preferred route.
* The kits range-read layer 8 GGUF tensors of unsloth/Qwen3.5-9B-GGUF and unsloth/Qwen3.6-27B-GGUF, Q4_K_M. See manifest.json inside each kit for offsets, revisions and digest checks. The main cases cover SwiGLU GateUp, residual Down and the raw attention gate as an isolated Store control. The last omits converter head reordering and any concatenation with QKV. Activations are generated BF16 rows. The model was not loaded end to end.
* A joined group of P passes contains 32(P-1)+r live tokens with r from 29 to 32. Quantization sees that count only. Its exact kernel checks each input block, addresses its scales in 32-token planes and its codes by absolute token. Each warp subgroup reads from one fully supplied 256-value superblock. Buffer sizing still reserves P full sets of columns. A multi-pass block p has offset 32p and a positive remaining count. Direct reads use min(local rank, remaining-1). Staged code copies predicate away dead columns or repeat the last valid column as before. Scale and sum copies may include inactive slots inside their allocated planes, never a later pass's data. Inactive channels have no owner and are deliberately poisoned in the harness.
* The epilogue keeps skip = 32p and the remaining number of tokens. Its usual mask covers residual reads and all output stores, including segmented rows. The partial-sum index is share x P + p, bounded by the launch CTA count. No new signals are allocated. The launch uses the existing signal page and restores every sentinel. The normal application fallback that allocates its own signals was not timed. No WeightWalk marks are attached to a multi-pass CTA.
* A maximum width just below a whole pass boundary may require one additional full set of activation planes versus #2460. The optional patch includes the capacity update and clips the analyzer's quantizer count to the live count. For Q4_K one extra set is K/256 x 64 x 290 bytes on a non-direct launch. Direct launches need no activation planes. cells.csv gives the peak quantized-plane bytes for both plans, before alignment and excluding signals. The peak considers the widest tile in these trials.
* Host checks cover 17 codec geometries, 8 board conditions, 8 matrix sizes and 1,024 widths. The 1,114,112 checks include 870,264 multi-pass first launches. They test CTA divisibility, L2 limits, shape and logical extent of every pass, and workspace for each width and the interval to it. A second loop checks the last pass and batch count for each width through 32,768 on exact, A8 and split, for ten possible cache limits. It checks remainder arithmetic near INT_MAX. This is an independent replay of the host capacity formula.
* The tests compare the complete output bytes of each arm to before, check residual and stride bounds, poison inactive columns differently, place canaries after the last row, and verify all signal words. The screen adds 14 untimed edge cases per GPU. The two follow-ups add 30 edge cases per GPU including nonfinite inputs, signed zero, displaced rows and segment padding. For every timed cell of both follow-ups, the CPU decodes raw Q4_K blocks and computes sampled integer sums at three output rows for the first and last token of every full pass and every live token in the partial pass. The final scalar epilogue runs on the GPU for matching math. No memory-sanitizer run, complete model test or full CTest is claimed.
* The first candidate changed unrelated device instructions and showed a new IQ1_S spill on SM89. The audit version leaves the single-pass expression intact in a compile-time branch. In a separate Windows CUDA 13.4.59 build of the actual Q4_K translation unit, the 53 SM89 and 46 SM120a other device text sections stayed bit-identical. Only the expected four and two multi-pass sections changed. matrix.cu also instantiates 136 exact multi-pass kernels over SM86, SM89 and SM120a for the 17 codec types, each gated and plain, at short and long K. ptxas.csv shows no spill or stack use for iso5 in those builds. Different compilers may emit different machine code.
* Each timing uses actual CUDA graph launches for the entire local projection including the external quantizer when used. It excludes host planning and allocation. For residual Down the nonzero residual is restored before each arm outside the timed interval. The graph warms once and repeats max(2, 512 / T) times with integer division. Each repetition adds to the prior residual. The byte comparison is on the first execution after initialization. The pre-cleared signal page and direct wiring of argument structs bypass the application allocator.

## Reproduce

No credentials, bindings, private host details or model payloads are included. verify.py checks the trial grid, labels, turn completeness, finite timings, device schedule replay, edge and oracle markers, manifest of kits and file hashes. It emits cells.csv offline with LF endings.

    python3 verify.py > rebuilt.csv
    cmp cells.csv rebuilt.csv

The GPU runs used CUDA 12.8.93 on Linux. Use 86 or 89 for Ampere or Ada with RDC enabled, 120a for Blackwell with RDC disabled. The example runs the final version on Ada. The launcher fetches the listed public ranges and checks their offsets, lengths and hashes.

    mkdir trial
    tar -xf kits/iso5.tgz -C trial
    (cd trial && bash run.sh 89 9 931073 > run.csv 2> test.log)
    c++ -std=c++20 -O2 -Itrial/inc/ops/generic capacity.cpp -o capacity
    ./capacity
    nvcc -O3 -std=c++20 -rdc=true -lineinfo -Xptxas -v -DNDEBUG -arch=sm_89 -DNINFERNO_BUILD_ARCH=89 -DNINFERNO_WITHOUT_NVFP4 -Itrial/inc -c matrix.cu
    mkdir compare
    (cd compare && python3 ../check_words.py)

| Run | Kit | Turns | Seed | Contents |
| --- | --- | ---: | ---: | --- |
| screen | mask.tgz | 7 | 931019 | #2460 headers, initial device experiment and expanded eligibility |
| proof | proof.tgz | 9 | 931037 | prototype.patch and 29-31 admission |
| audit | iso5.tgz | 9 | 931073 | masked.patch with isolated epilogue and copy guards |

For the optional source experiment extract kits/patches.tgz. On a clean checkout at e3e744887b7e, apply only masked.patch. The earlier prototype.patch is for inspection. Run the existing full-engine integration targets separately. The host sources and amended test compiled locally.

    git apply --check /path/to/masked.patch
    git apply /path/to/masked.patch
    cmake --build build --target ninferno_linear_ring_exact_test ninferno_weight_walk_test
    ctest --test-dir build -R 'ninferno_(linear_ring_exact|weight_walk)_test' --output-on-failure
