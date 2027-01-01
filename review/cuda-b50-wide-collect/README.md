# Final partial sums of dense WideMma projections

The production change affects only `wide_collect_kernel`. Start with `results.md`, then `cells.csv` for absolute times, counts and paired results in each cell. `samples` holds all measured timings. The collector chosen for submission is `split`. It uses no new buffers.

## Reach and limits

The automatic profile favors the one-pass A8 ring where permitted up to 64 tokens. WideMma supports eligible prompts from 17 tokens in passes up to 1024. The invariant profile selected by `--activations exact` takes a different route. The kernels in this experiment must preserve every byte within a GPU and profile. Rounding already differs across generations.

After the projection's whole waves, the planner can assign its last units to cooperating CTAs. When those CTAs leave all their partial sums for a separate kernel, the original collector gives each warp the full unit width of 32, 64 or 96 tokens for 32 rows. Now two, two or three warps cover those columns. Each warp holds three parts plus their running sum for only 16 or 32 tokens. The row units still follow the last full-width plane. The part order, powers of two, arithmetic, input positions and output operation are unchanged. Each physical warp has separate scratch for its stores. An inactive token group exits only after the PDL wait. If the split needs more than eight warps per SM, the collector stays full-width and uses the original warp count. No producer scheduling or route price changed.

This collector is shared by all eleven WideMma codecs. The projection measurements exercise Q4_K and Q5_K, including Store, AddResidual and SwiGLU. The tests use production WideMma grids and compiled kernels after choosing this family. They do not measure an engine selecting WideMma over other families, the invariant profile, model throughput or serving.

## Replay the evidence offline

With Python 3.10+ and sha256sum in this directory, run the following.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py > replay.csv
cmp cells.csv replay.csv
python3 -B summary.py > replay.md
cmp results.md replay.md
python3 -B leverage.py > estimate.csv
cmp leverage.csv estimate.csv
```

`verify.py` checks archive contents, the source of the original collector, matching activation preparation, raw event samples, edge oracles, compiler comparisons and the shapes selected by an independent replay of `wide_grid`. It checks every eligible width and each warp count, including the guard. Timings use microseconds. A cell gives one vote to the paired gain `100 * (median_turn(stock / candidate) - 1)`. Separate median times can disagree in sign with a paired ratio at small gains. The benchmark keeps losses and ties.

## CUDA replay

Use Linux with a compatible NVIDIA driver, nvcc, a C++20 host compiler and Python 3.10+. Unpack each kit into its own empty directory. Example for the RTX 4060 Ti, CUDA 12.8.93.

```sh
mkdir guarded
tar -xzf kits/guard.tgz -C guarded
(cd guarded && bash run.sh 89 11 591403 > run.csv 2> test.log)
```

For the RTX 5080 the optional installer obtains the pinned CUDA 13.4.59 compiler using the public wheel URLs, sizes and digests in `cuda134/pins.json`.

```sh
mkdir native
tar -xzf kits/proof.tgz -C native
cp cuda134/{new.sh,pins.json,setup.py} native/
(cd native && bash new.sh 120a 11 591379 > run.csv 2> test.log)
```

| Kit | GPUs | Turns | Seed | Contents |
|---|---|---:|---:|---|
| cuts | 3090, 4090, 5080 | 9 | 591361 | Five-way pilot with generated sums |
| proof | 3090, 4090, 5080 | 11 | 591379 | Four-way isolated and whole-projection tests |
| guard | 4060 Ti | 11 | 591403 | Same test with guarded full-width fallback |

SM 86 and SM 89 use `-rdc=true -DNINFERNO_WITHOUT_NVFP4` and SM 120a uses `-rdc=false -DNINFERNO_BUILD_ARCH_SPECIFIC`. All use `-O3 -std=c++20 -lineinfo -DNDEBUG`. The 3090 uses architecture 86 and both 4060 Ti and 4090 use 89. CUDA 12.8.93 ran on the Ampere and Ada boards. The paired activation preparation from 8cb31f143 is common to every arm. The original collector comes from d95532225.

Run `python3 -B check_words.py /path/to/changed-checkout > words.csv` for the separate build check, with the original commit available to git. It compiles the original and updated production translation units as well as both projection harnesses. It compares ELF .text before link for the corresponding kernels. `windows.csv` records all 90 matching pairs using Windows CUDA 13.4.59 with MSVC across 86, 89 and 120a. Stock references use the original production unit. Full-width guard references use the updated unit. The guard preserves the original arithmetic and width, but can change compiler scheduling. Different toolchains can emit different bytes.

## Benchmarks

Full projections use nine actual GGUF banks from six revisions/quant combinations and deterministic synthetic BF16 activations. `fetch_public.py` in the archive only requests the specified public byte ranges, checks the response range and size and verifies whole bank and component hashes. Total weight bytes are 192,184,320. The nine matrices come from Qwen4 35B UD-IQ2_XXS and UD-IQ1_M, Inkling 2 Mini UD-IQ3_XXS, Nemotron 3.5 Lightning 30B IQ3_XXS, Qwen3.6 27B and Qwen3.5 9B Q4_K_M. See `manifest.json` in the archive for the exact layers, formats and revisions.

The tested widths are 65, 72, 80, 96, 112, 128, 144, 192, 209, 256, 337, 384, 512, 768 and 1024. Out of 540 plans, 109 require a separate collector. All 83 on the first three boards admit the chosen split. On RTX 4060 Ti, three of 26 plans use the full-width fallback, q5k_q4 at 1024 and down17408 at 337 and 384. All three are in the aggregate. `guard` reproduces the final decision for any of the four boards. `proof` measures the unguarded split only on boards where every selected plan fits.

The pilot compares stock against equal halves, groups of 16 with four parts at a time, groups of 16/32/32 with three parts and the same grouped slices with more warps per CTA as needed. The last choice retained one wave most reliably. In the full harness `kept` keeps the preexisting warp count per CTA, `thin` uses 16 tokens and four parts, and `split` regroups the warps to finish within one wave. `thin` wins some workloads but loses up to 42.39% on the collector and 7.14% on the projection. `kept` loses up to 20.58% and 3.54%.

Each run also checks 75 forced collector cases. The three widths, five tail sizes and five epilogues include signed zeros, nonfinite partial sums, split output segments, odd strides, masked stores, residual addition, ReLU squared, SwiGLU and GeGLU. The oracle compares output bytes on the same board. In the full harness the original and candidate share producer setup. Each graph checks outputs, scale and activation planes, finite values and guards before timing.

CUDA events surround warmed graph replays. Arm order is shuffled every turn. A collector-only sample replays the final kernel 24 times over the actual partial sums. The earlier synthetic pilot uses 16 replays. A full single-pass projection includes preparation, projection and final collection. The test rotates weight addresses across more than twice the GPU L2 and measures at least six projections per sample. Residual outputs reset before warmup outside the timed interval. The 4096 and 8192 windows instead replay four or eight consecutive 1024-token passes using one weight address and distinct activations and output addresses, with two or one graph replays per sample. They check the full sequence against stock. Only seven weight and board pairs planned a collector at 1024, none of them on RTX 4090.

## Conditional exposure

`shapes.json` counts matching trunk layers using names, dimensions and codec from the pinned GGUFs. Optional `python3 -B inventory.py --download` rereads the public headers. `leverage.csv` multiplies each 4096 or 8192 graph's paired median time saved by the number of matching layers. It lists the elapsed time at which this conditional saving would amount to 0.3%. This assumes the same operation, selection and timing once per matching layer. It ignores overlap, fusion and other layers. Actual dispatch and time in a served request still require a trace.
