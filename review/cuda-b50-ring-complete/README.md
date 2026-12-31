# Keep a final full 32-token pass eligible

This compares a host-side change against **#2457 at 09b0587115e33fd9f9f2a0727cc84059263ad7d8** (decision 399). Each observation covers the complete exact dense projection, including its quantizers, all launches and output epilogue. The GPU timings cover a single call with weights reused across graph replays. The screen, holdout and repeat are separate. No end-to-end inference extrapolation.

## Results

| Run | Tokens | Cells | At least +5% | Median speedup | Range |
| --- | ---: | ---: | ---: | ---: | --- |
| pilot | 64 | 16 | 10 | +6.85% | +0.51% to +32.42% |
| pilot | 96 | 16 | 3 | +2.84% | +0.07% to +11.29% |
| pilot | 128–512 | 64 | 9 | +1.64% | -0.31% to +14.63% |
| pilot | 63 and 95 | 16 | 0 | -0.03% | -0.19% to +0.13% |
| proof | 64 | 30 | 19 | +6.72% | +0.86% to +32.94% |
| proof | 96 | 30 | 11 | +3.99% | +0.04% to +21.78% |
| proof | 128–512 | 120 | 21 | +1.68% | -1.90% to +18.24% |
| proof | 63 and 95 | 20 | 0 | +0.00% | -0.10% to +0.18% |
| repeat | 64 | 12 | 8 | +7.32% | +2.67% to +33.55% |
| repeat | 96 | 12 | 6 | +4.61% | +0.07% to +12.66% |
| repeat | 128–512 | 48 | 11 | +2.70% | -0.04% to +16.77% |
| repeat | 63 and 95 | 8 | 0 | +0.00% | -0.10% to +0.13% |
| gdn | 64 | 9 | 7 | +7.52% | +1.51% to +32.22% |
| gdn | 96 | 9 | 4 | +4.77% | +1.11% to +22.32% |
| gdn | 128–2048 | 72 | 13 | +1.26% | -0.03% to +17.45% |
| gdn | 63 and 95 | 18 | 0 | +0.00% | -0.18% to +0.49% |
| gdn2 | 64 | 6 | 6 | +16.75% | +9.88% to +32.87% |
| gdn2 | 96 | 6 | 5 | +9.85% | +3.97% to +22.01% |
| gdn2 | 128–2048 | 48 | 20 | +3.31% | -0.23% to +18.15% |
| gdn2 | 63 and 95 | 12 | 0 | +0.00% | -0.14% to +0.29% |

The summary counts each combination of GPU, shape and run once. It includes neutral controls in the width bands. Across all 572 cells, the full launch sequence changed in 435 cases, 153 of them reached +5% and 4 got slower. The 137 cells that kept the same schedule ranged from -0.42% to +0.49%. Related cells on the same weights and hardware are correlated.

### GDN with the converter's value-head ordering

| Run | GPU | Projection | T | Before µs | After µs | Speedup | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gdn | RTX 3090 | QKV + Z 27B | 64 | 271.62 | 249.86 | +8.96% | 11/11 |
| gdn | RTX 3090 | Z 9B | 64 | 70.02 | 52.99 | +32.22% | 11/11 |
| gdn | RTX 3090 | Z 27B | 64 | 96.13 | 80.90 | +18.97% | 11/11 |
| gdn | RTX 5080 | QKV + Z 27B | 64 | 129.02 | 127.23 | +1.51% | 11/11 |
| gdn | RTX 5080 | Z 9B | 64 | 33.15 | 29.18 | +13.16% | 11/11 |
| gdn | RTX 5080 | Z 27B | 64 | 52.74 | 49.66 | +6.11% | 11/11 |
| gdn | RTX 4070 Ti | QKV + Z 27B | 64 | 175.62 | 170.62 | +2.60% | 11/11 |
| gdn | RTX 4070 Ti | Z 9B | 64 | 42.11 | 39.17 | +7.52% | 11/11 |
| gdn | RTX 4070 Ti | Z 27B | 64 | 71.30 | 67.07 | +6.30% | 11/11 |
| gdn2 | RTX 3090 | QKV + Z 27B | 64 | 218.50 | 198.78 | +9.88% | 11/11 |
| gdn2 | RTX 3090 | Z 9B | 64 | 61.70 | 46.34 | +32.87% | 11/11 |
| gdn2 | RTX 3090 | Z 27B | 64 | 94.08 | 78.46 | +19.97% | 11/11 |
| gdn2 | RTX 4090 | QKV + Z 27B | 64 | 107.26 | 94.59 | +13.53% | 11/11 |
| gdn2 | RTX 4090 | Z 9B | 64 | 29.44 | 23.68 | +24.19% | 11/11 |
| gdn2 | RTX 4090 | Z 27B | 64 | 43.52 | 38.66 | +12.58% | 11/11 |

### Repeatability of the original holdout

| Run | GPU | Projection | T | Before µs | After µs | Speedup | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| proof | RTX 3090 | GateUp 9B | 64 | 219.90 | 206.85 | +6.32% | 11/11 |
| proof | RTX 3090 | GateUp 27B | 64 | 435.07 | 425.22 | +2.11% | 11/11 |
| proof | RTX 4070 Ti | GateUp 9B | 64 | 266.11 | 212.35 | +25.27% | 11/11 |
| proof | RTX 4070 Ti | GateUp 27B | 64 | 488.96 | 368.51 | +32.69% | 11/11 |
| proof | RTX 4090 | GateUp 9B | 64 | 116.22 | 109.18 | +6.33% | 11/11 |
| proof | RTX 4090 | GateUp 27B | 64 | 313.86 | 311.30 | +0.91% | 10/11 |
| proof | RTX 5080 | GateUp 9B | 64 | 149.50 | 148.22 | +0.86% | 10/11 |
| proof | RTX 5080 | GateUp 27B | 64 | 286.46 | 274.56 | +4.34% | 11/11 |
| proof | RTX 5090 | GateUp 9B | 64 | 83.97 | 80.38 | +4.46% | 11/11 |
| proof | RTX 5090 | GateUp 27B | 64 | 158.72 | 153.34 | +3.51% | 11/11 |
| repeat | RTX 4070 Ti | GateUp 9B | 64 | 265.86 | 210.43 | +26.22% | 11/11 |
| repeat | RTX 4070 Ti | GateUp 27B | 64 | 488.70 | 366.59 | +33.55% | 11/11 |
| repeat | RTX 4090 | GateUp 9B | 64 | 114.05 | 109.06 | +4.57% | 11/11 |
| repeat | RTX 4090 | GateUp 27B | 64 | 244.74 | 199.94 | +22.33% | 11/11 |

The two 4090 hosts disagree about the size of the gain for the 27B GateUp call. The readings were +0.91% and +22.33%. The 4070 Ti shows the largest reproducible gain for that gate. The original prediction of +5 to +18% at 64 or 96 tokens was too optimistic for many cells. Longer prompts amortize any saving across many groups.

### Every negative cell with a changed schedule

| Run | GPU | Projection | T | Before µs | After µs | Speedup | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| proof | RTX 5090 | GateUp 27B | 128 | 292.35 | 296.95 | -1.90% | 0/11 |
| proof | RTX 5090 | GateUp 27B | 160 | 363.05 | 367.95 | -1.49% | 1/11 |
| pilot | RTX 5080 | GateUp 9B | 512 | 1134.59 | 1134.59 | -0.04% | 3/9 |
| proof | RTX 5080 | GateUp 9B | 512 | 1180.16 | 1180.67 | -0.04% | 3/11 |

The extra maximum-pass control bypasses the existing cost test while retaining the L2 limit and grid capacity. The policy and this forced control picked different schedules on 143 cells. The policy was faster on 110, median +3.03% relative to forcing, with range -5.88% to +7.01%. Forcing a larger group can waste SMs. On 60 SMs, six passes can use all of them and eight can use only 56. This extra control is an experiment. The comparison called before uses the candidate from #2457. At T=64 the chosen and maximum schedules always agree. Across the 200 holdout cells the median gains over #2457 were +2.10% for the proposed policy and +2.00% for maximum. In the 50 where their schedules differ, the two medians were +0.33% and −2.14%. The forced arm lost 5.95% on 4070 Ti, T=512, K=17408 residual Down. In the original 4090 screen it did better on the 27B gate at T=96, +6.24% against +0.07% with the policy.

## Read and reproduce

`cells.csv` lists every absolute median in µs (`before`, `joined`, `maximum`) and complete schedules as `tokens x CTAs` separated by +. `gain_pct` is 100 × (median of before_us / joined_us over matched turns − 1). The ratio can differ from the ratio of separate medians. A win means the joined call used less time on that paired turn. `joined_over_maximum_pct` likewise compares the joined call to the forced experiment. `changed` compares the first two schedule strings. `*_planes_B` is the peak activation planes used by the timed launches, excluding the existing signal page.

The verification script needs Python 3.10+ and no network or device. It checks hashes, run matrices, paired turns, edge results, schedule decisions including CTA counts and the correctness markers. It cannot infer the output bytes from a timing CSV. Replay on a GPU to rerun those comparisons.

```sh
sha256sum --check --quiet SHA256SUMS
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

For isolated GPU replay, pick one kit and the architecture of the board. The command below uses the holdout on SM89. The original runs used Linux CUDA 12.8.93, `-rdc=true` for SM86 and SM89 and `-rdc=false` for SM120a. The CUDA compilation targets use the project flags. The run command first verifies the source digests then requests only pinned GGUF ranges from public Hugging Face URLs and checks response length, offset and SHA-256 per tensor. No model weights or signed URLs are included.

```sh
mkdir evidence-proof
tar -xzf kits/proof.tgz -C evidence-proof
(cd evidence-proof && bash run.sh 89 11 934567 > run.csv 2> test.log)
```

The kit, repeat count and seed for each run are recorded in `runs.json`. Use `86` for RTX 3090, `89` for RTX 4070 Ti and 4090, `120a` for RTX 5080 and 5090. The kit archives include all headers needed for these direct calls. For each kit use a fresh extraction directory. The `files.sha256` file covers every input source and manifest.

| Data set | Archive | Turns | Seed | Weight source |
| --- | --- | ---: | ---: | --- |
| pilot | pilot.tgz | 9 | 615311 | 9B layer 12, 27B layer 27, real gate/up. The screen's Store control reads the gate half. |
| proof | proof.tgz | 11 | 934567 | Both models layer 8. Gate/up, residual Down, raw attention gate as a standalone Store. |
| repeat | proof.tgz | 11 | 934619 | Same weights as proof, new hosts and seed. |
| gdn and gdn2 | gdn.tgz | 11 | 934653 | Both models layer 0 Z, 27B layer 8 QKV and Z. Converted head order and two output segments for QKV + Z. The second allocation uses the same seed. |

## Exposure and limits

Both files use GGUF architecture `qwen35` and quantization recipe Q4_K_M. The 9B file is unsloth/Qwen3.5-9B-GGUF, the 27B file unsloth/Qwen3.6-27B-GGUF. See each archive's `manifest.json` for full revisions and offsets. These runs use actual Q4_K blocks with generated BF16 activations. The raw layer 8 Store in `proof` is an isolated matrix control. The `gdn` archive checks the model's real grouping and order.

* `src/models/qwen3_5/program/qwen3_5_execution.cpp` selects the invariant profile for exact activations. `invariant_profile` in `src/ops/generic/route_authorities.cpp` dispatches an admitted non-NVFP4 dense weight to the exact ring on SM80+. A final chunk may have exactly 64 or 96 tokens. Aligned larger chunks reach the same rule. A8, split, unsupported layouts, missing workspace demotions and nonaligned tails have no new multi-pass choice. The change is shared across codecs. Timings cover Q4_K only.
* The files' headers show same-codec Q4_K gate/up on all 32 and 64 trunk layers. Q4_K Down appears in 16 and 32. The 9B model's 24 GDN layers have Q5_K QKV and Q4_K Z. The 27B has 24 with Q6_K QKV and Q4_K Z, and 24 with both Q4_K. In `map_qwen35` the V and Z head order changes. The GDN kit regroups 128-row heads by 16 key heads. A different encoding keeps Z separate. A common contiguous parent permits a single QKV + Z projection with two outputs, as in `src/ops/generic/segmented_projection.cpp`. QKV has 10,240 rows, Z 6,144 in the combined call. Timings exclude the convolution and neighboring projections.
* The benchmark exercises the actual quantizer and ring kernels via the project PDL launcher. The production law computes each pass group in the proof and GDN kits. The before function keeps the old exclusion of a final pass. The pilot has the original header and an isolated candidate helper. Each arm has an untimed warmup. The arm order is shuffled each turn. Events time `max(2, 512 / tokens)` integer graph replays, with the result divided by the replay count. This isolates GPU work and excludes host scheduling. For residual Down the initial nonzero BF16 residual is restored before each arm outside the timed section. Repeated replays then add to the previous result. The harness wires buffers directly and uses a pre-cleared signal page. It does not exercise a decode graph's WeightWalk companion or the application allocator.
* The before graph supplies the BF16 byte oracle. Every output word for each alternative, the trailing canary and the signal page are checked before timing, 1,440,380,928 output words per arm over the timed cases. Each run also checks six cases at 64, 96 and 256 with shifted rows, four output segments, stride padding, signed zeros, nonfinite and subnormal input. Gate cases use GELU there. A failure aborts before the success marker. This tests exact equivalence to #2457. The repository test adds the independent CPU reference and checks a deliberately tight arena.
* This change uses no new kernels. The alternative may enlarge the activation allocation on certain short prompts. For 64 tokens it adds 296,960 bytes at K=4096, 371,200 at K=5120, 890,880 at K=12288 or 1,262,080 at K=17408 if the tile uses a separate quantizer. Ada K=17408 quantizes directly, so no additional activation plane there. The largest extra plane allocation over all measured groups is 1,484,800 bytes. The cap remains eight passes and the L2 limit, and the signal reservation still covers at most the grid capacity. The capacity at 65 must include 64 even when the actual call of 65 uses two different tiles. The host checks cover intervals as well as a single call's groups.
* At width 512 on 128 SMs `8 + 7 + 1` in the prediction referred to the upper bounds before pricing. In the 9B gated test the actual plan is `8 + 4 + 3 + 1`, then `8 + 8` with the change. The 27B gate goes from `8 + 4 + 2 + 1 + 1` to `8 + 8`. The program still uses the original CTA cost rule.

## Structural checks

The offline C++20 test uses the proof's exact geometry header. It checks the closed form against the old loop at every width through 32,768 for all three schedules, plus large-width invariants up to INT_MAX. It replays every width through 1,024 on 17 codec geometries × 8 board scenarios × 8 matrix shapes and compares actual group storage against the capacity bound. Two board scenarios deliberately have only 2 or 7 SMs, including absent L2 data. For all nine Q4_K matrix sizes it compares a board with DRAM rates and bank counts to the harness geometry using just SM count and SM capacity. Their CTA limits, grid lookahead and shared memory padding match. These are host-plan checks, distinct from the GPU sample.

```sh
g++ -std=c++20 -O2 -Ievidence-proof/inc/ops/generic capacity.cpp -o capacity
./capacity
```

With Windows MSVC and CUDA 13.4.59 the host test reports 1,114,112 shape-width checks, 867,510 multi-pass first launches. `check_words.py` also compiles the full Q4_K codec translation unit against both archive header trees and extracts the cubins with cuobjdump. The 57 SM89 and 48 SM120a device text sections matched byte for byte. Run this optional check in a separate directory to avoid overwriting the checked-in rebuild CSVs.

```sh
mkdir compare-words
(cd compare-words && python3 ../check_words.py)
```

With a configured engine checkout containing the patch, run the integration targets separately.

```sh
cmake --build build --target ninferno_linear_ring_exact_test ninferno_weight_walk_test
ctest --test-dir build -R 'ninferno_(linear_ring_exact|weight_walk)_test' --output-on-failure
```

The host ring source and integration test compiled locally. The isolated GPU packets are independent of this integration suite. No full model or full CTest run is claimed here.
