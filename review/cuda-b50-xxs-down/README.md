## Exact eight-slot IQ2_XXS expert Down

At K512 the packed decoder speeds up the existing W4×1 path by **1.366×** and the invariant W1×4 path by **1.114×** on the held-out bank. Each keeps its own K summation order. The change covers one 8-slot subtile of native BF16 register MMA, full row tiles and unit row step. It leaves planner choice, R8, W4A8 and the checkpoint format unchanged.

The 128 threads stage 256 packed level words and form 256 parity sign masks. Each lane expands just its half into byte selectors for the signed BF16 pair. W4×1 reuses the paired Down loop on this stack. W1×4 retains StepTile.

### Independent confirmation

Compared with d95532225 on Qwen4 35B-A3B UD-IQ1_M layer 6. The kernel input uses actual GGUF Down weights and generated BF16 rows and expert assignments. T3/T4 are medians on the 48-expert pool. The ratios use all 13 T values from 1 to 64 and five placement/cache patterns. Times cover this kernel only.

| GPU | W4×1 T3 µs | W4×1 T4 µs | W4×1 | W1×4 T3 µs | W1×4 T4 µs | W1×4 |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 22.61 → 14.12 | 27.02 → 17.41 | 1.404× | 19.07 → 16.09 | 24.18 → 20.31 | 1.111× |
| RTX 4060 Ti | 34.52 → 23.64 | 43.75 → 29.92 | 1.405× | 31.06 → 25.73 | 39.65 → 32.94 | 1.129× |
| RTX 4090 | 10.37 → 7.29 | 12.06 → 8.48 | 1.324× | 9.22 → 7.89 | 11.49 → 9.90 | 1.091× |
| RTX 5080 | 13.43 → 8.97 | 15.98 → 10.72 | 1.334× | 12.96 → 10.52 | 15.51 → 12.73 | 1.125× |

W4×1 improved in 260/260 cases, 260 at least 1.05×. The minimum ratio was 1.113×. W1×4 improved in 260/260 cases, 199 at least 1.05×, with a 1.004× minimum. The initial screen on UD-IQ1_S layer 8 across RTX 3070, 3090, 4090 and 5080 gave 1.419× and 1.130×. These shapes occur on 32/40 UD-IQ1_S and 8/40 UD-IQ1_M trunk Down banks. Actual execution depends on the selected schedule.

### Stronger comparisons and limits

- Against the faster median of the two old orders per case, W4×1 gives **1.302×**, with 255/260 at least 1.05×. This comparison permits a different reduction order. Only the within-order comparisons verify exact outputs. W1×4 remains necessary for invariant calls and gives 0.979× on the same cross-order comparison.
- Against the strongest port of the earlier #2445/#2471 ideas per case, S gives 1.033× and 1.047×. Against the fastest prototype per case across all alternatives, it gives 1.007× and 1.006×. Prototypes also win individual cases. These alternative paths do not ship for this operation. The production gain comes from the complete decoder and launch change.
- CUDA graph timings used seven alternating ABBA/BAAB quartets for screening and eleven for confirmation, with a new seed on a different quant. 14,512 direct/relocated output comparisons had zero mismatches. The kit checks all selectors, a CPU sample, write guards, delayed planning on Blackwell and rejection of 34 invalid calls per confirmation schedule. The full project test was syntax-checked only.
- SM86 and SM120a object audits compare all four old and four new measured entries to production. SM86 is byte-identical. SM120a differs in constant-address slots only. Additional instruction bytes were 46,976 and 48,512 respectively, plus 7,168 bytes of static device data before linking.

The review packet contains the source kits, raw timing and test records, proposal forecasts, per-case tables, controls and reproducible verification. It includes integration patches for the current mixed GateUp drafts. No end-to-end inference claim is implied.

### Additional statistics

| Schedule | Rotating direct | Same-bank hot | Moved | All direct | T3–4 rotating |
|---|---:|---:|---:|---:|---:|
| W4x1 | 1.396× | 1.256× | 1.393× | 1.360× | 1.427× |
| W1x4 | 1.127× | 1.056× | 1.136× | 1.109× | 1.160× |

Across the 520 held-out S cases, 0 order comparisons differ by more than five percent, with a maximum ABBA/BAAB relative gap of 1.52%. The largest per-cell old max/min ratio was 1.166. No raw samples have been removed. The absolute minima and wins against the strongest synthetic prototype appear in controls.csv and summary.csv. A per-case optimum over many controls favors those controls. The confirmation retained the single packed implementation across all devices and input distributions.

### Workload and boundary

The two standard eight-column jobs have different K orders. The ordinary short decode computes K512 using four 128-value steps per warp (W4×1, schedule 3). The invariant profile splits those steps across four warps before summing in the original order (W1×4, schedule 1). The implementation preserves both orders and uses a single 128-thread decoder. It touches only Stage::Down, IQ2_XXS, native BF16, K512, two complete groups, unit row step, one subtile and whole CTA rows. The software never chooses between the two arithmetic orders by timing.

In src/ops/moe/moe.cpp, down_schedule_of computes four steps, down_streaming_schedule selects schedule 3 at six or fewer steps, and the decode heuristic reserves R8 Down for builds without tensor MMA. The invariant plan applies streaming_schedule(512), schedule 1. Table, tuner or wide-prefill overrides and R8/W4A8 Down can bypass both. The packet does not infer a rate of dispatch from a checkpoint. The two GGUF headers contain matching Down banks in 32 of 40 trunk layers for UD-IQ1_S and eight of 40 for UD-IQ1_M. The raw activations and top-8 assignments are generated. No model-throughput estimate or PCIe timing is inferred.

### Kernel work

At 64 rows and 512 input elements the W4×1 CTA reads 8,448 unique weight bytes and resolves 8,192 signed operands. Each W1×4 tile reads 16 rows and resolves 2,048. A single level word now serves both sides of each 8-value index. Each of the 128 threads creates the low and high sign selectors for one possible parity index. Shared memory uses 256 level words plus 256 sign words. Each use needs an extra byte permutation versus pre-expanding two selector words for every entry. The level selectors are 0, 1 or 2 and the signed selectors are at most 7. Plain PRMT is therefore valid. The scale formula constructs 4+n/4 then subtracts 3.875. The result is exactly (0.5+n)/4. No change to MMA ordering, placement, bias, final conversion, checkpoint encoding or workspace.

In W4×1, reuse the paired two-step helper already on the stack. The split path uses the original StepTile. The mixed-precision GateUp draft applies to separate Stage::Half launches. Neither existing draft runs this Down stage. The first screen allowed a 1.15–1.40× gain and 1.04–1.09× over helper transfers. The confirmation forecast was at least 1.20× and 1.08× respectively for the two rotating direct paths. These counts are an engineering estimate. Warp stalls and timing outliers were not profiled in Nsight Compute.

### Arms and controls

- A is the production kernel at d95532225 with the actual K order for each schedule.
- B transfers #2471's pre-expanded selector table to 128 threads. Its execution strategy is unchanged.
- W uses #2445's paired helper with the original decoder. P uses the same helper and B. These two apply only to W4×1.
- N adds unmasked PRMT. F also uses the exact nibble scale. H leaves scales in the high bits of the original sign words. D uses separated, skewed planes. G combines D and H.
- S packs levels at four bits per value, then expands only the requested half and applies the parity selector. It was selected before the independent confirmation. The screen measured B/W/P/N/F/H/D/G/S. The confirmation repeated B/W/P/F/G and S and launches the shipped source and guard for S. W1×4 uses the same corresponding decoders and the original split backend.

Only A ships for these paths. The ratio to the fastest prototype in each cell is descriptive and includes selection bias. controls.csv reports S relative to the fastest measured non-S arm and to the fastest of A/B/W/P within the same schedule. cross-order.csv compares the absolute times against the faster of the two old schedules' medians. That is an additional speed comparison, not a byte-equivalence claim between reduction orders. Neither a generic schedule sweep nor other precisions are measured.

### Reproduction

Run from this directory. Python 3.9 or later and standard libraries suffice for verification. The scripts validate hashes, the raw case matrix, error logs, paired timings and compiler evidence.

~~~sh
python3 verify.py
mkdir -p tmp/first tmp/hold
tar -xzf kits/first.tgz -C tmp/first
tar -xzf kits/hold.tgz -C tmp/hold
python3 audit/proof.py tmp/hold
~~~

Optional public-header check. This fetches only the two pinned GGUF headers when invoked without an argument. Alternatively supply a local directory containing UD-IQ1_M/header0.bin and UD-IQ1_S/header0.bin.

~~~sh
python3 audit/headers.py > tmp/layers.csv
diff audit/layers.csv tmp/layers.csv
~~~

To rerun timings, choose the actual GPU architecture. Use 86 for Ampere, 89 for Ada and 120a for Blackwell. The examples below use 86. run.sh builds the probe, verifies the source manifest and fetches two 69,206,016-byte Down tensors in separate runs. Use temporary run directories with appropriate storage. Each request is public and pinned to the revision in the kit. No model payload is bundled.

~~~sh
(cd tmp/first && bash run.sh 86 7 60921 > run.csv 2> test.log)
(cd tmp/hold && bash run.sh 86 11 60977 > run.csv 2> test.log)
~~~

The architecture-specific 120a run used CUDA 13.4.59 via a compiler wrapper. Its test.log takes precedence over version.log, which identifies the underlying CUDA 12.8 image. SM86/89 used CUDA 12.8.93. All other clock, driver and machine conditions remain uncontrolled. CUDA-graph events alternate ABBA and BAAB. Each ratio is the median of paired quartet ratios. Reported times are medians of the two measurements on each arm within each quartet followed by the median across quartets. The ratio of separately rounded timing columns can differ slightly from the paired ratio. Geometric means give each case equal weight. drift.csv gives order and range diagnostics, with no case filtering.

The first run uses T=1,3,4,8,16,32. The independent layer adds T=2,5,6,12,24,48,64. For scatter, skew48 and repeat, each graph rotates over disjoint banks of active experts. Compact IDs preserve route lengths and slot order for timing only. For warm, every replayed node uses the first eight experts. Moved uses a reversed device pointer table with a 48-expert pool. Wide T stresses the narrow schedule explicitly. Correctness additionally tests gapped IDs from the full expert pool, biases, both placement paths, a delayed PDL plan where available, all digit and sign combinations, guarded outputs, a sample of independently decoded CPU rows and byte comparison of every output. The 34 rejection checks per confirmation schedule cover other stages, shapes, subtile counts and malformed group or row geometry.

### Production audit

The confirmation kit contains complete changed source files, the previous CU, and the original #2445 helper. It reproduces the exact launch guard and GPU code. The other arms use standalone calls on the same input descriptors. The device facts and host schedule table are the only required standalone bindings. The LevelGrid data and the production IQ2_XXS source use repo headers. audit/patches.tgz contains stack.patch against codex/cuda-iq2s-frag-short at 9ba11cdd29, plus helper.patch only where that identical header is absent. after2471.patch and afterj682.patch provide alternate integration orders for the two Stage::Half changes, checked with git apply --check only. In each case also supply helper.patch if the target has no such header.

audit/audit.py compares both instruction words per SASS instruction. audit/offset.py emits every changed instruction over intersecting function names. Compile the complete before and after production translation units as objects using the same include roots and build flags as build.sh, prioritizing the before/ source tree for the baseline. Compile main.cu as a separate object. The included object audits used MSVC with CUDA 13.4.59, /Zc:preprocessor and -c. They are an independent code-generation check, not a disassembly of each rented host. In the extracted hold directory an example with the same SM86 compilation mode is

~~~sh
flags=(-arch=sm_86 -DNINFERNO_BUILD_ARCH=86 -DNINFERNO_BUILD_ARCH_LABEL='"86"' -DNINFERNO_WITHOUT_NVFP4 -std=c++20 -O3 -DNDEBUG -Iinclude -Isrc -Igenerated -rdc=true -c)
nvcc "${flags[@]}" before/src/ops/moe/moe_gemm_ggml_iq2xxs.cu -o old.o
nvcc "${flags[@]}" src/ops/moe/moe_gemm_ggml_iq2xxs.cu -o new.o
nvcc "${flags[@]}" main.cu -o probe.o
python3 ../../audit/audit.py old.o new.o probe.o > object.csv
python3 ../../audit/offset.py new.o probe.o > offset.csv
~~~

On SM86 the 80 existing bodies and all eight common timing/production entries match byte for byte. On SM120a, before120.csv has 160 different LDC/LDCU instructions across 80 old bodies. diff120.csv has 12 across all eight common timing/production entries. Each difference is confined to the constant address. The new device code adds 46,976 and 48,512 instruction bytes respectively and the level headers add 7,168 bytes of static device data before linking. stack86.csv and stack120.csv compare the candidate built with the alternate base's generic W4A8 header. All 84 bodies match on both targets.

The project test adds both plans, an FP64 and forced two-subtile comparison, biases, and relocation including mapped memory. Local MSVC syntax checking passed. Execution of the integrated C++ suite remains a downstream check. No claim is made for end-to-end inference, untested cards, prompt speed, or floating-point equality between different reduction orders.
