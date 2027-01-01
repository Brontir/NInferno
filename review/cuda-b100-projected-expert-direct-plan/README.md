# Projected BF16 routing for short MoE calls

The base is 1bf0bcb3b77d16a51881295dd3e3df34e5a9bb14. See prediction.md for the original estimate, results.md for the screen, two confirmations, slower alternatives and speed limits, and cells.csv for each timing. The measured unit starts at BF16 logits and ends at the published assignment plan. It excludes the gate projection itself, expert computation and memory transfers.

## Reach and limits

NemoChonk's shortcut_routed in src/models/nemotron_h/pass_nemochonk.cu projects the gate into a BF16 tensor and passes that tensor as the input logits. The direct path requires sigmoid, 257 to 512 experts, up to 16 tokens, at most 128 assignments and no separate R8 activation packing. The invariant exact route meets these conditions for E512 K10 and T1 through T12. Other policies qualify only when the projected router has no activation to pack. The independent prefetch predictor sees a different tensor and produces no assignment plan.

The current route launches projected_router_kernel<false> and then the short wide selection kernel. Each token crosses a full FP32 scratch row, 2,048 bytes written and read at E512. With the proposal each selecting warp either loads BF16 directly, or reads scores from the existing per-warp scratch after one CTA-wide barrier when up to four scores per lane fit. It uses the same rank checks, fallback, ordered sums, weights and short planner. The allocation size stays unchanged. On the new branch the FP32 buffer remains unused.

## Offline validation

Python 3.10+ and its standard library suffice for the replay. Run from here.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py >replay.csv
cmp replay.csv cells.csv
python3 -B summary.py >replay.md
cmp replay.md results.md
python3 -B verify_source.py /path/to/updated/NInferno
```

The last command checks the final isolated selector, dispatch guard and launch against the patched source, with isolated names and the test error handler substituted. All other commands are self-contained. The replay verifies case coverage, exactness logs, mirrored schedules, archive contents, manifests and device text checks. Each runs.json record identifies kit, GPU, cycle count, seed and Linux CUDA compiler version. All per-arm event times are in samples.

## Linux reproduction

Run from this directory. The script creates an isolated directory and prints its path. Use 75, 86 or 89 for CUDA 12.8.93, or 120a for CUDA 13.4.59. On 120a the optional pinned argument fetches the x86-64 Linux toolchain from the wheel URLs in cuda134/pins.json with exact size and SHA-256 checks. All builds use C++20, -O3, -lineinfo, -DNDEBUG, with relocatable device code except on 120a. No fast math flags.

```sh
bash reproduce.sh test 86 >test.csv 2>test.log
bash reproduce.sh proof 75 >proof.csv 2>proof.log
bash reproduce.sh safe 89 >safe.csv 2>safe.log
bash reproduce.sh safe 120a pinned >blackwell.csv 2>blackwell.log
```

Each kit reconstructs three 2,048-byte public FP32 expert probability bias vectors from [NemoChonk Nano UD-IQ3_XXS](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429). The archive includes no model weights. manifest.json pins the model revision, byte ranges, types, shapes and checksums. The downloader rejects a full-file response and checks Content-Range, byte count and SHA-256. A fresh public download reproduced the bytes actually benchmarked. check_weights.py reconstructs the original uncompressed test tar and verifies its digest against the one used for timing.

The pilot test uses block 4 biases, nine paired cycles and seed 593097. The proof uses held-out blocks 12 and 37, eleven cycles and seed 593113. The safe kit repeats the same protocol after isolating the BF16 pointer, nine cycles and seed 593133. Input logits are generated in BF16 from uniform steps of 1/512 within [-4, 4]. E512 K10 exercises the model geometry. E257, E384 and E511 use prefixes of the same bias tensors. Extra K8, unusual values and producer tests cover the dispatch boundaries. These are isolated replay workloads with real bias tensors and generated activations.

## Controls and checks

- **Stock** times the production conversion and selection plan. **Ready** gives the existing selector a free FP32 widening step. A BF16 producer cannot skip the conversion in the current implementation.
- **Direct** widens BF16 in each selecting warp. On T5 and above this intentionally repeats the proposed code and shows the noise floor. The pilot also tests a separate staging pass, a smaller CTA for scoring and a 512-thread scoring CTA. Both collective scoring strategies can lose time on wider inputs.
- **Candidate** calls the proposed launch wrapper. All arms on the PDL rows include a common producer with an early dependent-launch trigger. The isolated host support check uses the compiled architecture. The shipped device wait and launch attributes are retained.
- For each sample one graph warms the kernel, then CUDA events time a second graph of 16 copies. A random order and its reverse form one cycle. The cell times are medians of the mean of each pair. A gain is the median paired ratio minus one in percent. The sum gain weights each reported shape once. Clocks were not locked.
- Before timing, ordinary launches and graph replay compare all words against stock including the float weights, public ids, packed tokens, inverse slots, job experts, offsets, counts, total, cleared tickets and guard words. Untimed checks exercise width 3 jobs and 513 tickets, saturated values, all equal rows, NaN and infinity, signed zeros, subnormals, null bias, expert scales and K through 32. The independent CPU reference checks stable grouping, unique ids, inverse maps, totals and bounds. On finite ordinary cases it also checks FP64 ranks within 2e-6 and weights within 3e-6 times one plus the absolute reference. GPU-to-GPU acceptance remains byte exact for every case.

## Device text audit

An initial implementation stored the BF16 pointer in WideScratch. This changed the Windows sm_89 instruction stream of unrelated selector instantiations. The final patch uses a separate ProjectedRow argument and keeps WideScratch unchanged. The proof kit retains that first candidate, the safe kit contains the final candidate. All three measured new entry points have identical raw device text in the production patch and first proof for each Windows target tested. The second confirmation independently times the final source on Linux.

windows.csv compares the raw ELF .text sections in moe_route.cu and moe_router_simt.cu. All 344 prior global kernel entries across the four builds match the unmodified base. The 12 stock and 12 candidate comparisons against proof also match. These compare compiled Windows objects before device link. The comparison does not imply a binary match with Linux or across compiler versions.

To repeat, use a Visual Studio x64 developer prompt with nvcc and cuobjdump in PATH. Pass a repository containing the original git object with only this patch applied, using CUDA 12.8.93 for the first command and 13.4.59 for the second.

```sh
python -B words.py path/to/NInferno 75 86 89
python -B words.py path/to/NInferno 120a
```

A full NInferno build should also run test_moe_route. Compare end-to-end decode separately before extrapolating any throughput gain. Branch streams may hide part or all of these isolated savings.
