# Grouped W4A8 IQ2 prompt evidence

This packet covers an exact change to the **fast** integer-activation kernels. It measures the grouped projection on fixed expert lists. There are no timings of a complete prompt, model, decoding step or server in this packet.

## Offline verification

Use Python 3.10+ and run these commands inside this directory.

~~~sh
sha256sum -c SHA256SUMS
python3 verify.py > recomputed-rows.csv
cmp cells.csv recomputed-rows.csv
~~~

The verifier checks each kit, its internal file inventory, the Hugging Face model revision, expected tensors and formats, SHA-256 verification lines, per-device checks, all seeds, controls, shapes and sample counts, positive finite event times, and the negative dispatch checks. It recomputes 4,160 per-arm summaries from 23,660 four-event samples. Raw samples are under `samples/phase/GPU/`. A GPU rerun is required to independently repeat the kernel checks. No model bytes, binaries or server configuration are included.

## Reproduce the confirmation

On Linux with CUDA 12.8.93, Bash, Python 3.10+, coreutils and outbound HTTPS, extract into a fresh directory. Use 86 for RTX 3090, 89 for 4080 SUPER or 4090, and 120a for 5070 Ti or 5080.

~~~sh
mkdir iq2-run
tar xzf kits/proof.tgz -C iq2-run
(cd iq2-run && bash run.sh 89 7 28489 >run.csv 2>test.log)
~~~

The included downloader reads byte ranges at `unsloth/Qwen4-35B-A3B-GGUF` revision `e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda`. The confirmation uses UD-IQ2_XXS, full 256-expert tensors from blocks 23 and 24, 379,584,512 bytes before retries. The per-bank manifests pin the shard, tensor names, offsets, dimensions, hashes and chunk digests. Nothing needs a login. The CUDA program repacks those bytes into the published planes on the host.

- `xs` is block 24's combined IQ2_XS GateUp, 2048 input and 512 intermediate channels.
- `mixed` uses block 23's IQ2_XXS gate and IQ2_XS up, also 2048 by 512. The BF16 gate intermediate remains between the two launches.
- `down` uses block 23's IQ2_XS Down, 512 by 2048.
- `syn*` is a separate stress suite with 128 experts, alternate K, generated packed bytes, GeGLU and, where allowed, biases or interleaved rows. It is excluded from all real-weight headline ratios.

`proof/arms.cuh` dispatches B through the production helper. Five changed CUDA sources in the proof archive match the primary patch byte for byte. The full codebook translation unit is included as a record. The isolated executable calls the helper directly. Fixture code supplies build features, device information and schedules in place of a full linked engine. The baseline uses the same shared source as B and the unchanged stock codec specializations. Compiling a whole application or running its full-model tests is a separate check.

## Cases and comparisons

The activation vectors are deterministic generated BF16 values. The engine's grouped quantizer supplies A8 codes and scales before timing. Each token has eight distinct selected experts. For skew 1, each draw samples from the first quarter of the experts half the time and from the full set otherwise. Skew 0 draws uniformly. Skew 2 rotates a balanced assignment. These routes were generated, so the results do not describe the distribution of any dataset. Jobs are packed by expert and bounded by `max_jobs`.

The matching-width A tile uses the stock decoder with unrestricted occupancy. W uses the opposite width, 32 or 64. P splits a job into 16-slot subtiles. Q uses 32 slots and the two-CTA carveout, exercising the other 32-column occupancy policy. L measures paired Down stores alone on 64 slots, even though the base commit enables them for other codecs. The controls all consume the same job list, without charging for rebuilding or repacking it. A and Q bracket the ordinary occupancy options. The fixture has no board-fact selection. In particular a mixed bank may choose a different carveout for each launch. Testing a new routing policy is outside this comparison.

B in the confirmation uses the parity table, scale grouping for wide XS, and the existing paired epilogue for Down. The 64-column wrapper picks a 32-column body for a job of at most 32 slots. For mixed banks the 32-column body with a borrowed activation-sum plane is also used directly on the 32-slot list and for short wide lists with fewer than twice the expert count in grid.y. With E=256 and top-k=8 the 64-slot boundary is T=2040/2041. For the shorter wide lists each job has two 32-column subtiles. This policy does not inspect a model or GPU name.

One or two nodes, according to the stage, are captured in a CUDA graph. Two AB warmup pairs precede interleaved ABBA/BAAB event samples. The arm order is shuffled deterministically. Each row has four event times in microseconds. The CSV's A and B microseconds are medians of their two-time sample means. For each arm the ratio is the median of (A1+A2)/(B1+B2). The control is the largest of 1 and the ratios for W, P, Q and L where available. `vs_best` divides the candidate ratio by that maximum. A separate paired A measurement accompanies each arm, so this normalization can differ from comparing unpaired medians. Summaries use geometric means with equal weight per GPU, T and routing. No rate is a tokens-per-second estimate.

Each control and candidate must match every output BF16 bit of A. The gate intermediate is checked separately, as are both output guards and graph node counts. Sampled output cells of A additionally use an independent scalar decoder of raw GGUF blocks with the quantized activation codes. This sanity check allows 1e-5 absolute plus 0.42% relative error, or 0.9% across mixed BF16 rounding. GPU comparisons always require zero mismatches. The confirmation runs refusal checks for invalid stages, shapes, relocation, wrong half roles, explicit positive CTA overrides, split-grid overflow and unsuitable paired stores. It includes untimed T=1,3,7,31,32,33,63,64,65,257 as boundary checks.

## Search history

Run each earlier kit from a fresh directory with the corresponding sample count and seed. All successful pilots are kept. The arm letters are local to each kit. Inspect that kit's `arms.cuh` for the precise mapping.

| Kit | Samples | Seed | Work |
| --- | ---: | ---: | --- |
| screen | 5 | 18879 | Signs, levels, adaptive tile, decode and prefetch for both first stages |
| down | 5 | 18881 | Same search on Down, including paired stores alone |
| packed | 5 | 18883 | Pair the scales by consumer, compare stock and adaptive tile |
| packed-down | 5 | 18885 | Separate scale pairing from output pairing |
| narrow | 5 | 18889 | Borrow an unused activation sum plane, test native 32 and split 64 |
| proof | 7 | 28489 | Frozen production B, holdout blocks, new routes, alternate shapes |

The pilots used block 0, with XS GateUp from UD-IQ2_XS and the mixed and Down banks from UD-IQ2_XXS. Whole-CTA sign caching alone lost to smaller tiles on short jobs. On the first screen XS ratios vs best were 0.941 for signs alone, 0.983 with levels, 1.026 for adaptive width alone and 1.092 for all three. The packed pilot's T reached 1.129 on XS. Packed Down with T still lost up to 12.3% to controls including L. Combining paired stores and the staged codec in X lifted it to 1.117 geometric mean, minimum 1.014. On the mixed bank the packed U pilot had a worst case of 0.951. The narrow E pilot reached 1.106 at native 32 and informed the short-job rule. The frozen proof uses different layers, seed, new sizes and additional routes. The confirmation and pilots share GPU families, so this is a layer and workload holdout.

## Recreate the integration tree

The main patch is based on `94c3aa15991b0c902f8a3427aa020e2b20ed6175` (#2436). To also exercise #2431 at `686bc906f30602fbd800fbb5bbcf13aec9e2b784`, use these two patches in a separate clean checkout at the #2436 commit. The first is the resolved #2431 contribution, retaining both branches' test helpers and calls. The second applies only this IQ2 work on top. Skip the primary branch diff in this sequence.

~~~sh
tar xzf /path/to/evidence/integration.tgz -C /path/to/evidence
git apply --index /path/to/evidence/baseboth.patch
git write-tree
# 63d0154539bfacf071d9ad5323341d5fb5c40488
git apply --index /path/to/evidence/iq2-combo.patch
git write-tree
# cc6f0e28ec9edd27891ebc9d7c443e7ac106f681
git diff --cached --check
~~~

Both paths compiled the full `moe_w4a8_codebook.cu` translation unit for sm_89 and sm_120a locally. The primary test unit and codebook compiled on SM75/86/89/120a. The full linked regression is pending. The integration tree has compile coverage only. The proof measures the original primary branch combination.
