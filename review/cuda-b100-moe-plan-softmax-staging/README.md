# Short softmax MoE plans on Qwen3.8 Flash-Next

This experiment starts from 08eec7f8c2bae2b243afe611da81c1752c3908ae. The BF16 projected sigmoid path in that revision and this FP32 softmax path have different inputs and dispatch. The implementation uses the same prepared-score reader. See prediction.md for the original hypothesis, rank.md for the negative queue experiment, results.md for the complete comparisons and cells.csv for each case.

## Eligibility

Qwen3.8 Flash-Next has 48 MoE layers, hidden width 2560, 512 experts and 10 picks per token. In src/models/qwen3_5/execution/prepare.h this goes to the generic Op with softmax and ordered renormalization. SparseMoe only admits eight picks. At one through eight tokens these calls fit the short plan. The new path covers softmax, 257 through 512 experts, T1 through T8 and up to 128 assignments, including quantized experts. Sigmoid, longer rows, standalone selection and other counts keep their original code.

One 256-thread CTA gives a row the largest power of two warps that fits. The maximum is the only reduction split between warps. The selecting warp sees every exponent in its original row, with the original 16-term FP32 lane sum and butterfly, ordered picks and normalization. Unused rows issue no global loads. The same scratch holds warp peaks, then planner words. The score row is reused as before after a block barrier. There is no extra buffer, extra kernel launch or model name test.

CMake defines NINFERNO_BUILD_ARCH_SPECIFIC for the full sm_120a, sm_120f and sm_121a builds. The side-by-side resource and performance tests inform this boundary. In the full 13.4.59 build the old selector uses 75 registers per thread and the staged versions use 64. On sm_86 and sm_89 in the generic 12.8.93 build, it rises from 90 to 120-122. There, none of 72 eight-warp rows improved by 5% and T8 lost up to 4.55%. The comparison changes compiler as well as target, so register pressure alone does not establish a hardware cause. The generic targets keep their old launch. The other full builds match sm_120a device text. Only sm_120a has timing data.

## Reproduce the offline analysis

Use Python 3.10+ and the standard library from this directory. The supplied event samples and correctness logs are in samples. Each runs.json row lists kit, GPU, cycle count, seed and Linux nvcc version.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py >replayed.csv
cmp cells.csv replayed.csv
python3 -B summary.py >replayed.md
cmp results.md replayed.md
python3 -B verify_source.py path/to/patched/NInferno
```

The last command checks the exact proposed selector, launch guard and shared headers against the patch. Isolated kernel names differ, the host CUDA error handler is the test helper and bypassing the intended branch fails the timed test. The other checks need no repository or network.

## Reproduce on Linux

Each command uses a new directory and prints its path. CUDA 12.8.93 was used for 86 and 89 with relocatable device code. CUDA 13.4.59 was used for 120a without relocatable device code. An optional pinned argument fetches the exact Linux x86-64 CUDA tools via the wheel URLs, sizes and SHA-256 digests in cuda134/pins.json. All kits use -O3, -std=c++20, -DNDEBUG, -lineinfo and no fast math.

```sh
python3 -B verify_header.py
bash reproduce.sh pilot 86 >pilot.csv 2>pilot.log
bash reproduce.sh rank 89 >rank.csv 2>rank.log
bash reproduce.sh mixed 120a pinned >mixed.csv 2>mixed.log
bash reproduce.sh proof 120a pinned >proof.csv 2>proof.log
bash reproduce.sh adapt 120a pinned >adapt.csv 2>adapt.log
bash reproduce.sh nostep 120a pinned >nostep.csv 2>nostep.log
```

The final four kits fetch just two 5 MiB matrices from [Qwen3.8 Flash-Next UD-Q2_0](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-Q2_0). The fixed byte ranges contain blk.2 and blk.35 ffn_gate_inp.weight from the second shard. fetch_public.py checks the manifest, Content-Range, exact byte count, SHA-256 and finite values. check_weights.py reconstructs the original uncompressed test packet and verifies its digest against the packet used for measurement. This comparison passed on a fresh public download. No model data is included. verify_header.py independently requests the 77,728-byte tensor table plus the pinned [Qwen configuration](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json) and checks all 48 gate shapes and the selected offsets.

## Timings and exactness

- The isolated selection input for model-shape rows comes from the actual router_simt_kernel on these matrices and generated BF16 features. Every published FP32 matrix value must round-trip exactly through BF16. The timed chain includes that same gate projection immediately before selection. This is the ordinary BF16 SIMT producer without R8 packing. The invariant policy uses a different producer. Its selector still qualifies, but these chain numbers apply only to the producer tested.
- The inputs are replayed in CUDA graphs of 16 copies per sample. Each timed graph follows one warm-up graph. A random order with its reverse forms one cycle. The cell times are medians of averages within a cycle. Gains use the median paired ratio minus one in percent. All public-model matrix runs use the same two layers with independent activation seeds across those kits. They are repeated measurements on warm weights with generated features, excluding the experts, stream contention and sampling. The 48-call calculation is an estimate.
- Every GPU comparison checks bytes of the ids, FP32 weights, stable packed tokens, inverse slots, job lists, counts, ticket clearing and guards, both direct and in graph replay on timed rows. Coverage includes ties, tiny values, infinities, NaNs, saturated inputs, negative zero, no bias, expert scales and K through 32. The CPU oracle in mixed, proof, adapt and nostep verifies stable slot and job order and unique picks. For regular finite inputs it also checks FP64 ranks within 2e-6 and weights within 3e-6 times one plus the reference magnitude. GPU-to-GPU comparisons require exact bytes.
- The first pilot compares stock against making the score law constant and moving the peak and exponents to groups of eight or sixteen total warps. The rank kit bounds each lane's priority queue at two, three or four, checking all discarded keys. It loses on concentrated rows and is excluded. Mixed combines both ideas and adds production gate projections. Proof keeps the two-warps-per-row candidate as a control against automatic grouping. Adapt found a repeated maximum reduction in the shared prepared-score reader. Nostep keeps the same dispatch and explicitly omits this already-completed reduction. The isolated test sources differ by exactly that one condition. A control field in cells.csv names the additional arm for each ratio. For the last kit this is an independent implementation of the same approach and exposes measurement variation.

## Compiler audit

On Windows, run from an x64 Visual Studio developer prompt with nvcc and cuobjdump in PATH. Use a checkout containing the baseline commit with this patch applied, CUDA 12.8.93 for the first command and 13.4.59 for the second.

```sh
python -B words.py path/to/NInferno 75 86 89
python -B words.py path/to/NInferno 120a 120f 121a
python -B reduction.py
```

windows.csv compares raw pre-link device .text bytes. The 31 existing kernel bodies in moe_route.cu match the baseline in each of six builds, including all projected sigmoid variants. The old prepared BF16 boolean maps to its full scoring CTA. The eight unchanged projection producers are separately checked against their baseline in each full build. In each full build the stock selector, eight projection variants and four staged widths also match the isolated kit. The four new entries total 158,464 bytes on sm_120a. reduction.py repeats the isolated comparison and shows the effect of removing the second peak reduction. The four entries shrink by 1,536 to 1,664 bytes each. These comparisons do not assert identical binaries between Windows and Linux.

Run test_moe_route in the full build as an integration check. Additional tests include the missing T2 and T5 widths and E383 and E511 row ends.
