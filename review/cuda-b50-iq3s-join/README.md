# IQ3_S A16 GateUp, gathering 9-bit indices

The kernel computes both routed projections and the BF16 activation, using the same two-register MMA operands, the existing signed grid, FP32 accumulation order, bias and output stores. It reads a four-byte grid from shared memory and only changes which bytes are assembled together on the way to its index. Each group of four adjacent indices uses one byte of high bits for each even/odd pair, after accounting for the quad's shift. Two fixed permutes assemble indices 0/2 and 1/3, and two more do 4/6 and 5/7. The high field is masked to one bit. This is different from the earlier IQ2_S PRMT at the point of lookup. U never creates the intermediate eight-byte low-index array.

The reference is e7ff9926d, including decision 377. In the exact decode plan, streaming_schedule(2048) gives one row warp × eight K warps, with eight columns per job. On the pinned Qwen4 35B-A3B UD-IQ3_XXS checkpoint, 32 of 40 trunk layers have two type-21 projection weights with shape 2048 × 512 × 256. The first eight layers use a different format. Fast R8 decode, wide prefill tiles, inactive plans, Up, Down, one-round K, four or more rounds, incomplete K rounds and other decoders retain their current route. No token/s, power, end-to-end inference or PCIe claim follows from these kernel times.

## Experiments

Every kit contains a written forecast, fixed code and SHA-256 digests. The pilots use layer 8. Confirmation changes the weights to layer 23 and the generated activations and routing. Each pair of real GGUF files has 115,343,360 bytes per tensor, at revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda. Scripts verify public byte ranges, including the complete tensor hashes. No tensor bytes are in this archive.

| Kit | Arms in addition to production A | Samples | Seed |
|---|---|---:|---:|
| first | P joins pairs after a normal low-byte gather. S expands a BF16 grid in the CTA. H combines them. F uses planar storage. T also stages signs. B and J have two K steps live in A and H. | 7 | 59311 |
| joined | P, B, D for both, U joins pairs during the gather, C also packs signs, L and X use a mantissa-form scale with and without packed signs, Q and R transpose inside a quad, V and M are two-step U and C. | 7 | 59379 |
| reverse | U/L/X, G/K/Y for a reversed grid and sign-bit permutation through C++ intrinsics, R/T/Z/O for PTX sign extension with four combinations of sign and scale controls. Arm letters are local to each kit. | 7 | 59411 |
| hold | U taken from the proposed production source. P/L/X are controls. The additional relocation and generated K probes time U only. | 13 | 59473 |

Staging did not help. On RTX 3090 H ran at 0.933×, on RTX 4090 at 1.004× and on RTX 5090 at 0.951×. The projected 1.05–1.14× failed. The staged lookup doubled the magnitude bytes per access. The timing alone cannot attribute the loss to a specific stall. Keeping one K step with the existing table was more reliable. The merged gather was expected to deliver about 1.05–1.10× on Ampere. In joined, U reached 1.0478× on RTX 3070 and 1.0665× on RTX 3090. The independent reverse screen using the same U source but a new seed reached 1.0756×, 1.0806× and 1.0751× on RTX 3070, 3080 and 3090. RTX 4090 posted 1.0094× and 1.0083×. RTX 5080 posted 1.0106×. The extra PTX trick did not justify its complexity. The architecture boundary at native BF16 Ampere was frozen before holdout. Only SM86 was measured in this family.

The alternative X was sometimes faster. In reverse it had 1.091× on RTX 3070 and 1.083× on RTX 3090 but 1.074× on RTX 3080. Its earlier RTX 3070 run was 1.032×. U avoids changing the scale arithmetic. The fastest experimental alternative is shown for every cell with controls. That column picks a different alternative after seeing each result. A is the actual shipping code. None of the rejected alternatives is proposed for dispatch.

## Confirmation

| GPU | Direct | Model pattern | Scatter | Repeat | Relocated | T3 model µs | T4 model µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 1.0789× | 1.0865× | 1.0900× | 1.0605× | 1.0895× | 126.967 → 114.944 | 116.379 → 107.349 |
| RTX 3080 | 1.0781× | 1.0836× | 1.0912× | 1.0597× | 1.0900× | 51.455 → 46.958 | 57.677 → 51.279 |
| RTX 3090 | 1.0714× | 1.0781× | 1.0838× | 1.0525× | 1.0785× | 39.241 → 36.059 | 45.525 → 42.112 |

The direct real-weight holdout improved at 108/108 cells, with 88 at least 1.05×. The unweighted geometric mean was 1.07612×. 3/3 boards cleared 1.05× on both the model pattern and all three direct patterns combined. Including the relocated patterns on those weights, 144/144 improved and the minimum was 1.0201×. The direct and relocated cases use different data order.

| GPU | A / P | A / U | A / L | A / X | U speed relative to fastest alternative per cell | Direct cells ≥1.05× | Direct minimum |
|---|---:|---:|---:|---:|---:|---:|---:|
| RTX 3070 | 1.0608× | 1.0789× | 1.0755× | 1.0845× | 0.9907× | 29/36 | 1.0227× |
| RTX 3080 | 1.0670× | 1.0781× | 1.0778× | 1.0924× | 0.9868× | 29/36 | 1.0201× |
| RTX 3090 | 1.0610× | 1.0714× | 1.0697× | 1.0780× | 0.9903× | 30/36 | 1.0235× |

The 3072 and 4096 synthetic control shapes produced 1.098/1.078/1.097× and 1.029/1.028/1.042× respectively in GPU order. Across the final eligible set (real K2048 plus generated K3072), the mean was 1.0799× with 162/162 faster and 140 reaching 1.05×. The 1024 and 2816 cases are outside the initial rule. The holdout initially included four rounds. At K4096 the overall mean was 1.03274× but the RTX 3080 T4 case lost all 13 quartets, 66.271 → 66.983 µs (0.98845×). The final host check keeps two or three complete rounds. No four-round call changes. The raw four-round data remain in the tables.

Absolute timings drifted, especially on the RTX 3070. In its T3 model case the 13 paired baseline means ranged from 101.157 to 207.470 µs. No clock telemetry was captured. A post-hoc check uses only quartets where each same-arm pair differs by at most 2%. For that case 8 of 13 quartets remain and the ratio moves from 1.08189× to 1.08519×. Across 108 direct real-weight cells the sensitivity mean was 1.07616×. All headline figures retain all samples.

The measurements are unweighted across widths. No runs or cells were filtered for speed. A and the candidate alternate whole graphs in ABBA/BAAB order, divided by node count. The per-cell ratio is the median of (A1 + A2) / (B1 + B2). Before and after times are medians of the two-pair means in microseconds. The geometric mean summarizes cell ratios. It is not a production-weighted forecast. A reported 1.05× threshold means a 5% rate gain. Some individual calls fall below that.

The benchmark uses synthetic BF16 inputs and top-8 assignments, the production max_jobs upper bound and real expert banks. The scatter pattern samples all 256 experts. The repeat pattern uses eight fixed experts. The three pilots also sample a fixed pool of 48. In hold, the model pattern samples a growing pool. Its expected distinct counts approximate the four-row figures in tests/fixtures/round_cost/expert_spread.json. These are generated assignments and do not replay exact logs. The graph rotates through disjoint expert subsets when the bank permits, with one traversal per sample. The table pattern reverses device pointers, covering the relocated GPU kernel without offload traffic. The generated data use width 256 and random codes, scales and signs. K1024 and K2816 probe the decoder outside the original candidate. K4096 was measured as a potential target, then excluded.

Correctness passes compare every stored BF16 byte with A, using distinct canaries and checking both guard regions. They include sparse expert IDs, bias, interleaved rows, activation choices, partial jobs, repeated jobs, direct and relocated banks. On PDL devices the producer makes the job count visible late. Additional numeric checks compute scalar products from the packed weight fields and the original unsigned IQ3_S table for six rows per slot. Each 32-value integer dot is exact with the chosen activations, and applies the FP16 scale using the existing split and FP32 FMA order. This reference has a BF16 rounding tolerance. The byte comparison has no tolerance. The holdout also compares every loaded operand pair and scale for every 32-value run against A. The pilots have independent intermediate checks printed in their logs.

## Reproduction

Run *python3 verify.py* in this folder with Python 3.10 or later. It compares all four CSV reports against the samples and checks the raw geometry, arm coverage, seeds, sample counts, correctness status, signed-grid and source digests. The files are cells.csv for before/after times, summary.csv for unweighted means drift.csv for the timing sensitivity check and controls.csv for comparisons with the strongest experimental arm in each cell. The old/new ratio is a throughput multiplier above 1 for a win. The fields named in-scope group qualifying K values only. GPU and study columns must also be considered.

For a new GPU experiment choose one row of the kit table. For example, on an SM86 GPU, from this folder, use a fresh extraction directory.

~~~bash
mkdir replay
tar -xzf kits/hold.tgz -C replay
cd replay
bash run.sh 86 13 59473 >run.csv 2>test.log
~~~

GPU timing used Linux CUDA 12.8.93. For Ada and Blackwell controls use 89 and 120a. The hold driver explicitly launches candidate bodies outside the final dispatch guard for diagnostics. The isolated binary uses the exact production step_tile kernel and header source, with the signed decoder prefix of the production .cu. The launcher substitutes only host device facts and the error hook. Generic route selection, graph construction, weight conversion, fetching, host reference work and plan creation are outside the events.

## Source and instruction audit

The local Windows CUDA 13.4.59 check is additional evidence, with a different compiler from the Linux timings. It compares device instruction words from unlinked objects so link-time addresses are treated alike. On SM86 the original and new full translation units share 82 unchanged grouped kernels. The two extra kernels occupy 33,920 bytes, 5,001,856 to 5,035,776 in this unit. Both direct and relocated A/U kernels in the holdout matched their production instruction hashes. The SM89 build has 82 unchanged kernels, with neither new entry. SM120a was screened, not enabled. The ordinary source diff also extends the existing FP64 and relocation fixture to K3072.

To regenerate comparable hashes, use the hold directory above with the compiler of choice. Absolute hashes can vary across toolchains. Use the baseline unit in the kit and the narrowed production unit in audit/. The hold kit preserves the original, wider rule. The post-holdout edits narrow the host launch condition and omit the unused class from non-Ampere builds. Both versions use identical SM86 device code. The third is the measurement object. The SM89 control only needs the two production units.

~~~bash
src=src/ops/moe/moe_gemm_ggml_iq3s.cu
flags=(-std=c++20 -O3 -DNDEBUG -DNINFERNO_WITHOUT_NVFP4 -Iinclude -Isrc -Igenerated -rdc=true -c)
for sm in 86 89; do
  arch=(-arch=sm_"$sm" -DNINFERNO_BUILD_ARCH="$sm" -DNINFERNO_BUILD_ARCH_LABEL="\"$sm\"")
  nvcc "${flags[@]}" "${arch[@]}" "$src" -o old.o
  nvcc "${flags[@]}" "${arch[@]}" "../audit/moe_gemm_ggml_iq3s.cu" -o new.o
  probe=()
  if [[ $sm == 86 ]]; then
    nvcc "${flags[@]}" "${arch[@]}" main.cu -o probe.o
    probe=(probe.o)
  fi
  python3 ../audit/audit.py old.o new.o "${probe[@]}" >"a$sm.csv"
done
~~~
