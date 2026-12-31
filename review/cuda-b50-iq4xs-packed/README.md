# IQ4_XS Down, eight slots

The branch replaces one register-MMA Down kernel. The baseline is the ordinary kernel from 1283a480a in the same TU. In the newest experiment the shipped header and the header in the guarded kit are byte-identical. The source in each archive is frozen. No model or account credentials are included.

## What runs

On a short Qwen4 35B-A3B UD-IQ3_XXS fast round, the heuristic selects R8 for GateUp when admitted. The Down stage stays on the register MMA on tensor-core builds. In src/ops/moe/moe.cpp see down_r8_rule, down_schedule_of, with_decode_r8 and launch_gemm. There is one 8-slot subtile and four 128-value steps for K=512. Below the six-step limit the schedule has four warps in M and one in K. A tuned or published plan may override the heuristic. Only the actual launch schedule is inspected, so an override getting another tile, R8, W4A8 and the invariant K split stay unchanged.

The code reads both halves of a 256-weight IQ4_XS block together. Two consecutive MMAs use the low and high nibbles of the same four source bytes. One lookup mask for the whole word feeds both. A final byte permutation picks the requested half. On direct banks a lane reads two adjacent words and trades one with its neighbor. The four lanes then have the original decoder's word order with fewer sectors per instruction. There is no new quantization, weight layout, barrier, graph node or approximation.

Direct planes are already required to be 16-byte aligned by require_weight and the register-MMA refusal in generic_select.cpp. We also check the 8-byte load boundary before this kernel. Staged and cached planes use 256-byte alignment. Since custom relocation pointers can change on each replay, the relocated variant always uses the stock decoder's 32-bit loads, even on aligned tables. Its plane, row, bias, scale and accumulation order are unchanged. Cache staging and host transfers are outside the measured operation.

Admission requires native BF16, whole 64-row tiles, step one, 1–3 complete 256-value blocks per row, the four-by-one 8-slot schedule and one subtile. The group's count is checked against K / 256, which matches weight_args in moe.cpp. At K=1024 the usual Down rule would already split K. This patch leaves that rule alone.

## Workload and controls

The kit fetches only the pinned public GGUF ranges for blk.8.ffn_down_exps.weight of unsloth/Qwen4-35B-A3B-GGUF, revision e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda. The tensor is GGML type 23, shape 512 × 2048 × 256, 142,606,336 bytes. The manifest includes per-range and complete hashes. Sixteen of the 40 trunk Down tensors have this format and shape (8–15 and 24–31). The timed payload repeats bank data at different addresses to exceed L2. Activations and assignments are generated. The spread test rounds the distinct-expert measurements from tests/fixtures/round_cost/expert_spread.json and interpolates between widths. T3 has 18 distinct experts and T4 has 21. The warm case reuses the same eight experts and addresses. Other cases include uniform routing, relocated banks, and generated K=256 and K=768. Each column has a real job length. The launch uses max_jobs for the grid even on empty tail CTAs. Timed job IDs are packed to rotate disjoint addresses. Checks keep sparse IDs.

All experiments use stock A, the actual 4 × 1 warp, 1 × 1 tile, Stage::Down register kernel. The same bytes must survive each replacement. Wider K splits would change the summation order. A graph replays one kernel per node, timed with CUDA events divided by node count. Alternating ABBA and BAAB trials use fresh per-arm A observations. Speedup is the median of (a1+a2)/(b1+b2), and reported absolute times are separate medians. Geometric means give equal weight to cases. Round speed is outside this test.

- probe compares A with W (generic 32-slot kernel on the same small jobs), S (one subtile), L and T (two lookup tables). B, C, D pair halves with no table or the two tables. F, G, H additionally preload exactly two blocks. M and N ask for more resident CTAs. Tables had large warm losses.
- geometry compares unchanged generic bodies at one, two, four and eight warps (E, F, A, H). The paired scalar versions are J, K, B, D. The two-word and exchange versions are P, Q, R, S. Retiling alone failed to fix low-bandwidth regressions.
- selectors adds T, the packed selector alone. B is scalar and R is the 64-bit load, F and G set higher residency bounds on R. U, V, W and X, Y, Z add packed selectors, with scalar and 64-bit loading respectively. The three bounds are 2, 5 and 6 CTAs. R and U are experimental controls from this work, absent in production.
- confirm compares direct X with R and U, and also measures all three on aligned relocated banks. U retains the original load alignment. The standalone selector checks every 16-bit input, two source bytes at once. The band hypothesis was frozen in confirm.md after the screens.
- guarded uses X as the label for the shipped launcher, which now uses U for relocation. It runs with both aligned and 4-mod-8 relocated plane starts. It also checks refusal of misaligned direct banks, bad group counts, bad strides, row tails, invalid K, other schedules, wrong stages, missing bandwidth and bandwidth just below the gate.

The CUDA checks compare every BF16 output byte against A, set opposite sentinels and inspect output guards. Selected dot products are independently recomputed in double from the raw block bytes before splitting into planes. That check uses an absolute plus relative tolerance of 1e-5 + 0.0042 × |reference|, independently of exact A/B equality. Full checks vary bias (none, FP32, BF16), job tails and sparse experts and exercise a delayed producer on PDL-capable devices. Timed graph nodes run without PDL. This separates dependency correctness from isolated kernel timing.

## Device facts and cost of the gate

The current production comparison is against generic::kRmmaLatencySwiGluBytes (4.5 bytes per SM clock). This is an empirical transfer of an existing boundary for exposing simultaneous loads, selected after observing the first screens. It is not a universal bound or a property of the IQ4_XS format. On low ratios the cold path already approaches the DRAM roof. The 4090 loses at T3–4. A 5080 can be faster even though its nominal ratio falls below the boundary. The table keeps both results. No card name, PCI ID, model identifier or token count enters the launch predicate.

For full desktop cards facts.csv uses the published rows in src/core/data/gpu_facts.json. Bandwidth is bus bits × rate per pin / 8. The minimum nominal bandwidth in GB/s that passes is 4.5 × SMs × boost MHz / 1000. A missing roofline returns zero. MachineFacts may use an alternate memory bus, a slower driver memory clock, a slice's share or fallback driver facts, and production uses that value instead of matching the printed model. Several 3060 and 3080 desktop PCI IDs have different memory interfaces. The listed reference intervals cover 240–360 GB/s and 760–912 GB/s respectively. These captures record marketing name and architecture, not PCI identity or live clocks. The nominal column is a projection using those facts. The GPU kit forces the bandwidth scalar exactly to the accepted threshold for timing on every device. That allows both negative controls and boundary validation without pretending to measure the real host selector in situ.

The guard precedes launch, outside the graph. It adds scalar checks, one ScheduleInfo lookup, build_features and the cached generic::dram_bytes_per_sm_cycle read on eligible host submissions. Its normal PerDevice path queries cudaGetDevice and observes a completed call_once. A genuinely unavailable device can raise a host exception and falls back. Unknown roofline values take the zero branch. There is no new CUDA synchronization. The captured graph replays without repeating this host work. Event measurements exclude host capture and uncaptured CPU dispatch cost.

## Reproduction

Run these commands from this review directory with Python 3.10 or later. Each kit verifies its sources before building. All captured tests used Linux CUDA 12.8.93. Use 86 for Ampere, 89 for Ada or 120a for the tested Blackwell targets. Replace the first argument with the actual SM. Each run downloads the public tensor into its own working directory unless already present.

~~~sh
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
python3 summary.py > rebuilt.md
cmp summary.md rebuilt.md
python3 facts.py > rebuilt-facts.csv
cmp facts.csv rebuilt-facts.csv
mkdir guarded-run
tar xzf kits/guarded.tgz -C guarded-run
(cd guarded-run && bash run.sh 86 9 68232 >run.csv 2>test.log)
~~~

The other archives use the same commands with these sample counts and seeds.

| Kit | Samples | Seed |
|---|---:|---:|
| probe | 5 | 48273 |
| geometry | 7 | 59288 |
| selectors | 7 | 93155 |
| confirm | 11 | 82621 |
| guarded | 9 | 68232 |

The compiler line at the start of each saved test.log comes from nvcc --version. No other machine metadata is required. The kit's fixture provides the device and schedule plumbing just for this measurement. The last header is identical to the one built in production. For the unlinked instruction check, use these commands after extracting guarded-run, with REPO pointing to the patched checkout. Repeat on 120a by replacing the architecture flags according to build.sh.

~~~sh
cmp guarded-run/src/ops/moe/moe_iq4xs_down.cuh "$REPO/src/ops/moe/moe_iq4xs_down.cuh"
(
  cd guarded-run
  flags=(-std=c++20 -O3 -DNDEBUG -lineinfo -arch=sm_89 -DNINFERNO_BUILD_ARCH=89 -DNINFERNO_BUILD_ARCH_LABEL='"89"' -DNINFERNO_WITHOUT_NVFP4 -Iinclude -Isrc -Igenerated -rdc=true)
  nvcc "${flags[@]}" -c main.cu -o kit.o
  nvcc "${flags[@]}" -c "$REPO/src/ops/moe/moe_gemm_ggml_iq4xs.cu" -o launch.o
  python3 ../sass.py launch.o kit.o
)
~~~

The supplied SASS checks used Windows CUDA 13.4.59 with MSVC and the additional /Zc:preprocessor flag. Compare the hashes within each compiler and architecture. Columns are symbol label, static instruction count, LDG, PRMT, SHFL, HMMA, digest and equality. Compilers can unroll a different number of steps. A static instruction count alone cannot predict runtime.
