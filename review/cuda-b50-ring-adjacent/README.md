# Exact Q4_K prompt grids

Issue #2447 proposes putting the pass in the CTA index. This packet tests that suggestion in the gated projection. It also retains the losing controls and a separate experiment that replaces integer scale multiplies with two signed MMA streams.

## Read the result

`cells.csv` covers every shape and arm. Filter `kit=proof`, `arm=selected`. An active cell uses the new kernel, including clearing its full partial workspace during the quantizer. An inactive cell runs the original loop under both labels. The baseline uses the original exact quantizer and a separate kernel for each 32 tokens, with its signal page already clean. All timings are microseconds for **one quantizer group**. For example, 8 passes process 256 interior tokens. The existing scheduler reserves its final pass of up to 48 tokens, so a group of 8 can occur with 288 tokens left. A standalone call of 256 tokens would use 7 then a final pass. No whole-model TTFT or tokens/s estimate follows from these numbers.

There were 98 active cells across nine runs on six GPU types. Each cell covers one weight and group width on one run. 76 reached +5%. The worst paired median was −0.046%. The 28 guard cells on weights that fit in cache ranged from −0.119% to +0.071%. These are repeated measurements on related inputs, not independent samples of model performance.

All active 8-pass cells are below. The time columns are separate medians. Speedup is `100 * (median(loop_us[i] / selected_us[i]) - 1)` across shuffled turns, so it need not equal the ratio of the two medians.

| GPU | Run | Weight | Before µs | After µs | Paired speedup | Extra MiB |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| RTX 4060 Ti | proof | 9B | 1816.58 | 1569.11 | +15.81% | 3.72 |
| RTX 4060 Ti | proof | 27B | 3235.50 | 2726.57 | +18.64% | 3.72 |
| RTX 4070 | repeat | 9B | 1218.90 | 1204.91 | +1.28% | 5.03 |
| RTX 4070 | repeat | 27B | 2109.78 | 2094.76 | +0.93% | 5.03 |
| RTX 4070 Ti | proof | 9B | 1066.33 | 851.63 | +25.41% | 6.56 |
| RTX 4070 Ti | proof | 27B | 1958.57 | 1478.32 | +32.50% | 6.56 |
| RTX 4070 Ti | repeat | 9B | 1065.98 | 847.87 | +25.84% | 6.56 |
| RTX 4070 Ti | repeat | 27B | 1956.86 | 1470.81 | +33.21% | 6.56 |
| RTX 4090 | proof | 27B | 1165.99 | 764.93 | +52.74% | 14.00 |
| RTX 4090 | repeat | 27B | 1152.68 | 1161.56 | +0.00% | 14.00 |
| RTX 4090 | third | 27B | 974.85 | 827.05 | +17.95% | 14.00 |
| RTX 5070 Ti | repeat | 9B | 757.42 | 710.66 | +6.72% | 7.66 |
| RTX 5070 Ti | repeat | 27B | 1316.18 | 1231.87 | +7.55% | 7.66 |
| RTX 5080 | proof | 27B | 1087.49 | 1009.32 | +8.26% | 9.19 |

Two limitations matter. A 4070 gained about 1%. A 4090 showed large variation across three machines. On run `repeat`, 27B and 8 passes, the first two selected timings were 748 and 750 µs, then 855 µs, then roughly 1160 µs across all arms. The cause was not measured. Keep this run in the table. The other two 4090 runs gained 53% and 18% at that width. The 4070 Ti repeated within one percentage point at 8 passes.

## Source and reach

- `src/models/qwen3_5/execution/ffn.cpp` calls `linear_swiglu` for a dense combined gate and up without the MTP split. `src/ops/generic/route_authorities.cpp` selects `Family::RingMma, kRingExact` in `invariant_profile` for an admitted Q4_K weight. The branch does not change policy or route priority.
- The guard requires the existing 64-column, 64-row, one-superblock, two-plane tile with a separate quantizer, Q4_K and a gated epilogue. Both weights together must exceed known L2. One pass, a non-full group, weight-walk capture or any other tile keeps the original launch order. This excludes the Ampere 128-row tile and the longer direct Ada form. The 5090 has 96 MiB of L2 so neither weight here crosses the threshold.
- `P` consecutive passes use `P * ctas` physical blocks. Block `b` reads pass `b % P` and original rank `b / P`. The share count for all K boundaries stays `ctas`. Every producer remains at a lower physical block index than its reader. The quantizer already made disjoint activation planes. The partial stride is `ctas * 64 * 64 * 4` bytes. Additional planned scratch is `(P-1)` times that stride, 14 MiB at 128 CTAs and 8 passes. A sufficiently large signal page supplies it directly, otherwise the quantizer clears the entire allocation. The signal page itself is unchanged.
- Shifting outputs at the epilogue keeps pointers out of the unit loop. The largest change to the original pilot is the time to compute these addresses, not a change to the gate, K cuts or conversion order. The estimate and the possible extra workspace are recorded in the PR.
- The 9B file is `unsloth/Qwen3.5-9B-GGUF` Q4_K_M at `3885219b6810b007914f3a7950a8d1b469d598a5`. Each of 32 blocks has type-12 gate and up of [4096, 12288]. The proof reads block 12. The 27B file is `unsloth/Qwen3.6-27B-GGUF` Q4_K_M at `82d411acf4a06cfb8d9b073a5211bf410bfc29bf`. All 64 blocks have type-12 gate and up of [5120, 17408]. The proof reads block 27. `manifest.json` pins the shard size, header digest, byte ranges, GGUF types, pair and per-tensor digests. The ranges total 156,893,184 bytes. No weights are in the kits. Inputs are generated BF16, not recorded model activations.

## Verification without a GPU

Use Python 3.10+ in this directory.

```sh
sha256sum --check --quiet SHA256SUMS
python3 verify.py > rebuilt.csv
cmp cells.csv rebuilt.csv
```

`verify.py` checks archive and source hashes, the range manifests, measured width and cut counts, scratch size, labels, turn coverage, reported byte checks, guard decisions and device-code digest tables. `runs.json` lists the GPU, kit, seed and turn count of every run. `samples` pairs each raw CSV with its compiler and test log. Only line endings and trailing whitespace have been normalized.

For the machine-code check use the CUDA toolkit and a configured host compiler, without a GPU. From a writable temporary directory run `python3 /path/to/this/check_words.py`. It rebuilds the complete Q4_K translation unit from the original and the proposed header sets, compares the raw ELF `.text` payloads and writes `rebuilt89.csv` and `rebuilt120a.csv`. Compare these to `words89.csv` and `words120a.csv` only with identical toolchains. Locally on Windows with CUDA 13.4.59, all 53 old sections on 89 and all 46 on 120a matched byte for byte. There was one additional kernel per target. Recompiling the staged files on `abe9a94c9` also reproduced all 54 and 47 proposed sections. The tested header snapshots precede this unrelated Volta BF16 update to `generic_gemm_internal.h`. In the new launch helper, the staged file differs only in whitespace.

The new mangled name belongs in the existing ring frame check. The patch extends the matcher and handles absent optional fields. It preserves the mean threshold and explicit per-compiler limits. The new kernel had zero local bytes in the Linux timing logs (CUDA 12.8.93), whereas the local CUDA 13.4.59 disassembly had 0 hot-loop frame accesses on SM89 and 3 on SM120a. The repository lists for different compiler versions should be checked in their own build.

## Replay on CUDA

Run each source archive in a clean directory, with `bash`, `sha256sum`, Python and nvcc. For example, with a matching SM89 GPU present and `D` set to this directory:

```sh
mkdir proof-work && cd proof-work
tar xzf "$D/kits/proof.tgz"
bash run.sh 89 11 288491 >run.csv 2>test.log
```

For RTX 50 use `120a` with the native whole-program build, for RTX 40 use `89` with RDC. For the pre-production controls on RTX 30 use `86` with RDC. The proof deliberately compiles only the candidate tile on 89 and 120a. The real-weight kits use verified public HTTP ranges or the matching files already present in the extraction directory.

| Kit | Turns | Seed | Contents |
| --- | ---: | ---: | --- |
| `screen` | 7 | 85393 | Generated Q4_K gate and store. Interleaved groups with and without clearing, merged groups in pass order, original loop. |
| `digits` | 7 | 85393 | Generated inputs. Two 3-bit scale parts against original, with and without load throttling. |
| `pair` | 9 | 446203 | Public weights. Groups of two, four or all passes. Preliminary addressing implementation. |
| `proof` | 11 | 288491 | Final kernel. `signals` assumes a large enough pre-cleared signal page. `clear` includes initializing all private slots. `selected` uses the guard and includes the clearing cost. |
| `proof` | 11 | 933041 | Second seed, including held-out boards. |
| `proof` | 11 | 933067 | Third independent 4090 host. |

The initial screen had real losses on resident weights. The first implementation on the 128-row tile gave only 1–3% on the 3090 public weights at eight passes. Grouping by pass instead of share also lost on 4070 Ti. The scale-split experiment gave identical bytes but lost about 17–27% on the 3090 and 5080 large gated shapes. No code from those discarded paths is dispatched.

The harness calls the actual two kernel specializations through the production PDL helper and uses the same quantizer, board geometry functions and guard. It wires buffers directly and emulates choosing a pre-cleared page or fresh workspace. Each graph gets an untimed warmup, then CUDA event timings around repeated replays with the same weight. Every turn reshuffles all arms. Warm-cache use is intentional for the interior of a long call. It does not time the host dispatcher, the entire inference engine, or the end of the prompt. Before timing, compare complete BF16 output words with the unmodified loop and check sentinels. Six extra cases per proof run cover both models at 2, 5 and 8 passes with shifted rows, four output segments, stride padding, GELU, signed zeros, nonfinite and subnormal inputs. Abort on any byte difference, changed output guard, or unreset signal.

For project integration, with the PR applied in a matching configured checkout, use:

```sh
python3 tests/test_frame_reads.py
cmake --build build --target ninferno_linear_ring_exact_test ninferno_weight_walk_test
ctest --test-dir build -R 'ninferno_(linear_ring_exact|weight_walk|frame_reads)_test' --output-on-failure
```

The added integration case substitutes a small cache so that a three-pass group and its one-pass tail run against the existing CPU reference with both kinds of scratch. The host test sources and the production Q4_K translation units were compiled locally. The frame parser tests ran locally. The complete GPU CTest suite remains separate from the isolated remote kernel checks.
