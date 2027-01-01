# Two-head D256 normalization and rotation

These are isolated Qwen-family text Q/K preprocessing timings with generated BF16 inputs and offset gains at five real head pairs. The totals cover one fused call or two norms followed by rotation. The main attention projection and MTP tail use text_qk_norm_rope in src/models/qwen3_5/execution/text.cpp. Eligibility requires single-axis positions, head width 256, rotary width 64, theta 1e7, epsilon 1e-6 and no YaRN. Medium chunks and prompt tails can qualify. Short verification, ordinary decode and full 4096-token chunks keep the old dispatch on the measured GPUs. No model throughput is inferred.

## Reproduction

Use Python 3.10+ and a checkout with the patch. The first four commands run offline without CUDA.

```sh
sha256sum --quiet -c SHA256SUMS
python3 verify.py > fresh.csv && cmp cells.csv fresh.csv
python3 summary.py > fresh.md && cmp results.md fresh.md
python3 verify_source.py /path/to/checkout
python3 words.py /path/to/checkout 89 > local.csv
bash reproduce.sh promo 86 > first.csv
bash reproduce.sh dual 89 > second.csv
bash reproduce.sh bound 89 > final.csv
bash reproduce.sh bound 120a pinned > final-sm120a.csv
```

Run each timing command on the corresponding GPU. Linux runs used nvcc 12.8.93 on SM86/89 with relocatable device code, and 13.4.59 on SM120a with whole-program device compilation. The pinned option fetches the exact public NVIDIA tools named and hashed in cuda134/pins.json into a temporary build tree. With a matching local toolkit, omit pinned. Each archive contains run.sh, headers, the timing and correctness harness, and its own file checksums. No model or credentials are required.

|Kit|Shuffled/reversed cycles|Seed|Recorded GPUs|
|---|---:|---:|---|
|promo|7|593331|3090, 4080 SUPER, 5080|
|dual|9|593389|3090, 4080 SUPER, 5060 Ti, 5080|
|bound|9|593417|4060 Ti, 4070 Ti, 4080 SUPER, 4090, 5060 Ti, 5080|

## Scope and alternatives

The successive forecasts are in prediction.md, twin.md and cache.md. The first experiment let one warp generate a CTA's coefficients, either as an additional warp (ded3, ded4, dedB, ded9) or as a participant (same4, sameB). B denotes a group of six heads for 16+2 and seven otherwise. The producer lost up to 7.74% on 5080 at T1–16 even in the balanced variant. The second experiment flattened the grid across tokens (flat) and used two heads per warp at four or eight warps per CTA (dual4 and dual8). Several long calls lost to the existing split. The quarter-L2 rule is an empirical width limit selected after that sweep. It remains a fitted constant, independent of GPU identity and separate from the pending calibrated rule. The 4060 Ti, 4070 Ti and 4090 were additional cards in the final series.

The final bound experiment runs the existing 128-thread offset norms then the text rotation kernel (split). The other existing alternative, stock, forces the original 3-warp fused kernel at every width. The default call uses stock through 256, split later. The new actual arm uses the measured width helper and launch body with a minimal tensor containing its data pointer. It checks the derived admission independently. All five shapes include 256, 257, 512, 1024, 4096, the last admitted width, its successor and the middle of the extension, deduplicated. It additionally runs 17 and 257 untimed with extreme signed positions. Timed positions in this series start at 237621. Each method must match the split output byte for byte in all Q and K fields, with 32 BF16 guard entries on either side of both arrays. Inputs are deterministic, finite synthetic values.

Each cycle is shuffled, then reversed. CUDA events time graph calls, excluding initialization, capture and the preceding warm replay or sweep. A warm graph repeats 24 calls through T64, eight through 512 and two thereafter. A swept sample times one call after writing 128 MiB of scratch outside the timer. This is a cache pressure control without guaranteed eviction. The op itself uses no scratch. verify.py checks every order, shape, count, timing and success marker. It averages each forward and reverse pair, then reports median times and the median of baseline / candidate speed ratios minus one. The faster existing baseline takes the minimum of stock and split inside each pair. The experimental column includes all independent methods in that kit except the target arm. Targets are dedB, dual4 and actual in order. Other arm columns contain absolute median microseconds. Across-cell summaries give equal weight to each observed cell without request-frequency weighting.

The extension gained 27.70% over dispatched split and 14.29% against the faster existing method in 212 cells. All 106 warm cells beat both existing methods by 5% or more. In 106 swept cells, the median fell to 3.52% against the faster existing method, with 14 losses and a worst of −10.00% on 5080 at 8/2 T512. That case was still 40.00% faster than split. The dedicated producer and dual8 are additional unpublished trials. The four-warp pair trails the fastest of all alternatives by 0.12% at the median and by 5.56% on warm calls. It keeps one common body, avoids a producer, a barrier and a shared table, and keeps the original decode machine code. See results.md for negative cells and per-shape results.

## Source and device text

The harness contains the original kernel as prior_kernel and the revised kernel in inc. The final source restores the short arm's original guard order after the timing run, moves the lane and warp declarations into each specialization and names the width constant kTextPairCacheFraction for the fitted-constant registry. Its paired arm and dispatch arithmetic are unchanged. The T256 control row records the timed intermediate short arm. The final short arm is verified separately against stock.

words.py compiles the original launch unit from 0610e00960f010cf2fc50bee7f644f5ae95dd694, the proposed checkout and the bound harness. The master update to 3a461a21d leaves the measured kernel and launch units unchanged. windows.csv records unlinked ELF .text hashes on Windows with nvcc 12.8 for 75/86/89 and 13.4.59 for 120a/120f/121a. Each architecture has eight original-versus-final fallback matches, five original-versus-prior matches and five final-versus-timed paired matches. This verifies device bodies on those compilers. It does not establish hardware execution on 75, 120f or 121a, nor a linked Linux model run. The split reference uses the same kernel headers, with launch parameters selected explicitly. The scope excludes host scheduling latency and unrelated projections.
