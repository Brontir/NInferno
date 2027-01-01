# One-byte KV staging in tall FP16-sum prompt attention

[Results](results.md) gives the per-board medians, representative raw times and every ablation. [Cells](cells.csv) gives paired results, resource counts, medians and wins in each measured cell. [Run list](runs.json) records the kit, sample directory, GPU, rounds, seed, CSV row count and early rejection flag in that order. [Proof kit](kits/proof.tgz) contains all four arms in the same binary. No external weights or private model data are required.

## Workload and claim

The target is the `gemma4_attention_fp16_kernel` prompt instantiated by `src/ops/softmax_attention/gemma4/fp16_prompt.cu` in 77c8ee1c0c7380bb5c1905af0936e9491c89e79b. It is the tall, one-byte, one-warp-column path from decision 376. Its name is shared infrastructure. Gemma 4's own D256 and D512 heads use another path.

- `gemma4_fp16_sums`, `gemma4_tall_window` and `launch.cu` select the 8-warp, 64-key tile for prompts with D128 or a supported D64, window 0 or at least 1024, outside `--activations exact`. The patch also requires build architecture 80 or newer. The launch, tile, memory requirements and profile switches stay fixed. The prompt harness measures that production family directly once selected.
- D128 with 32 query and two KV heads, score multiplier 3.87 / sqrt(128), full and W2048, comes from the Muse Glimmer 30B configuration in `tests/convert_native/test_dense_config.cpp`. Its one-full to three-sliding mix motivates the four-call estimate in results.md. The same geometry with standard scaling as in the Nemotron fixture of `tests/test_plan_facts.cpp` is a separate control. D128 with 32 query and eight KV heads is the test geometry of `tests/ops/test_gemma4_attention_fp8.cu`.
- D64, 64 query and eight KV heads with attention sinks represents gpt-oss. On RTX 3090 its full prompt takes FP32 sums, so the proof excludes it. The two RTX 50 runs include the 4-warp, 32-key W128 launch as a control. Its medians were only +1.67% and +1.06%, and D128 narrow was not measured. The production guard leaves narrow tiles unchanged. Narrow controls are retained in the evidence.
- The inputs are reproducible BF16 queries, keys and values generated in the harness. `gemma4_kv_append_fp8_kernel` writes the real cache format, INT8 on 86 and E4M3FN on 89 and 120a. Timings are for the attention kernel. They exclude append, query generation, graph capture and all other model operators. No full model or server throughput is inferred.

## What changed

The BF16 staging round stays. If the absolute row scale is at most 128, even 448 times 128 is only 57344. Round the widened BF16 words straight to FP16. On larger or unordered scales only BF16 magnitudes in [0x4780, 0x7f80) can have overflowed FP16 from finite values. For each half subtract one bit from the signed infinity result in just this interval. Both test additions fit in 16 bits and the infinity corrections cannot borrow. BF16 infinities stay infinite and NaNs still use the same conversion. This preserves underflow, round-to-nearest and signed zeros.

A ballot skips the mask only when the full key tile lies inside both visible intervals in every lane. The original per-score mask handles all edges and inactive rows. Keep the rescale followed by the tile addition separately rounded below Blackwell and fused there, matching the original compiled PV accumulation. This is separate from the softmax normalization update. The unconditional clip and the register-staging trials exposed that the compiler could otherwise contract or split these operations.

The production scope is the intersection of both improvements on the tall tile. No thresholds pick a board name, head group, prompt length, model, number of previous keys or page type based on timings.

## Protocol and earlier failures

- `tiles` compares register reads and overlapping staging on several routes. The RTX 5080 run stopped at the first mismatch in `reg`. Its earlier rows remain in samples. `span` compares masking all scores to testing a lane or a warp. These screens include forced kernel stress calls, including a D64 block mask and separate call storage on full attention, which are outside the public wrapper. Neither screen is part of the proof.
- `safe` tested unconditional packed correction without pinning PV rounding. Every completion failed an output byte check before timing. The conversion-only oracle passed. `trunk` and `fused` then checked the safe scale bound, packed fallback (`hybrid`), interior mask alone and scale-only fallback plus mask (`together`). `fused` pins the Blackwell rescale. Both pilots and the rejected screens retain complete logs.
- `proof` freezes the renamed stock source, packed fallback alone (`packed`), warp visibility alone (`mask`) and their combination (`both`). The common binary measures a shuffled order in each of 11 rounds. CUDA events surround graph replays after a warm-up. Each observation averages four replays, or one for full sweeps with at least 4096 previous keys. The primary column selects `both` against `stock` for every 8x64 proof cell. The denominator is the existing deployed launch for that mode. The two new ablations are experimental controls. There is no measured switch among candidates.
- Speed is 100 times the median of stock microseconds divided by candidate microseconds in each round, minus 100. Absolute before and after times are separate medians. Board medians weight each cell equally. Repeated timing rounds are not independent hosts or confidence intervals. Small changes near one timing tick should be treated as unresolved. 113 of 133 tall cells reached 5%. Median paired gains were +7.98%, +9.80%, +5.40% and +5.56% on RTX 3090, 4080 SUPER, 5070 Ti and 5080.
- The proof checks 210 output calls before timing, including 17-, 65- and 71-token edge cases. They cover 951,508,992 output bytes per candidate including narrow controls. It checks stock finiteness, byte agreement, different output prefills and an end guard. Mode bits 1, 2, 4, 8 and 16 denote shuffled pages, separate call storage, block mask, trailing repeated positions and G16 standard scale respectively. A separate GPU oracle covers every BF16 word in both positions and every code with 19 scale cases including overflow, infinities and NaNs. It is not a test of softmax on arbitrary nonfinite inputs.

## Verify the archive offline

Use Python 3.10+ and sha256sum in this directory.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py > replay.csv
cmp cells.csv replay.csv
python3 -B summary.py > replay.md
cmp results.md replay.md
```

`verify.py` checks kit digests, the stock kernel source, coverage of the output logs, exact rounds in every measured cell, resources, complete arm sets, expected early failures and compiler audit rows.

## Reproduce the GPU runs

Extract each listed kit in a fresh directory. On Linux use a compatible NVIDIA driver, nvcc and a C++20 host compiler. For RTX 3090 use 86, for RTX 4080 SUPER use 89. These runs used CUDA 12.8.93.

```sh
mkdir ada
tar -xzf kits/proof.tgz -C ada
bash ada/run.sh 89 11 592093 > ada/run.csv 2> ada/test.log
```

For the RTX 5070 Ti and RTX 5080 use 120a, CUDA 13.4.59. With the toolchain already on PATH run `bash native/run.sh 120a 11 592093` after extraction. To reproduce the pinned compiler install in a fresh directory use the public wheel URLs, sizes and SHA-256 values in `cuda134/pins.json`.

```sh
mkdir native
tar -xzf kits/proof.tgz -C native
cp cuda134/{new.sh,pins.json,setup.py} native/
(cd native && bash new.sh 120a 11 592093 > run.csv 2> test.log)
```

The run scripts use `-O3 -std=c++20 -lineinfo -DNDEBUG` and architecture macros. SM86/89 use `-rdc=true -DNINFERNO_WITHOUT_NVFP4` and SM120a uses `-rdc=false -DNINFERNO_BUILD_ARCH_SPECIFIC`. For earlier stages use the exact rounds and seeds in runs.json and their own run.sh. A rejected experiment returns 2 on a mismatch. Do not compare absolute speeds across machines.

## Compiler and integration cross-check

The proof launcher uses a copy of the stock header and renamed kernel bodies. The released code keeps 32-key windows on stock and applies Blackwell contraction starting at SM100, including plain generic builds. The proof launcher accepts only 80, 86, 89 and 120a. Its original SM120 contraction threshold produces the same result for every accepted target. Do not extend the experimental guards unchanged to plain SM100.

`windows.csv` records pre-link device text comparisons from CUDA 13.4.59 on Windows. Use a developer shell, nvcc, cuobjdump and a checkout with the production patch and the baseline in its git history. The script compiles actual `fp16_prompt.cu` before and after and the executable harness as an object, extracting device text from the embedded cubin. Compare the candidate and stock with proof, then every BF16 and every narrow one-byte instance with stock.

```sh
python3 -B check_words.py /path/to/checkout 86 89 120a > local.csv
```

All admitted candidate sections match production exactly. The 28 comparisons on 86 and 89 are identical. A repeat of those 28 comparisons with CUDA 12.8.93 also matched, recorded in `windows128.csv`. On SM120a the three candidate sections match, and 40 other comparisons differ only in paired signedness bits of SHF by 6 and IMAD.WIDE by 4, the index of a 64-token page into an int32 table. `gemma4_kv_page_slot` indexes only valid nonnegative key positions. The script requires the same predicate and register path and rejects any other change, preserving raw hashes and signedness counts. A different toolchain can change schedules or contraction, so check exact outputs again when changing compilers.

The production patch adds a paired conversion check to `ninferno_gemma4_attention_fp8_test`. The changed test translation unit compiled locally. Full linked CTest and full-engine inference were not run for this packet. Use this command in an existing test-enabled build tree.

```sh
cmake --build build --target ninferno_gemma4_attention_fp8_test
ctest --test-dir build -R gemma4_attention_fp8 --output-on-failure
```
