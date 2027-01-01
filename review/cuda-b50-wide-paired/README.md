# One barrier per pair of prefill activations

Read `results.md` for aggregates, `cells.csv` for absolute times and paired gains, and `leverage.csv` for conditional 4096-token estimates. The final implementation runs in `fleet` and `fleetproj` as `paired`. The other four kits document earlier experiments. All use the stock kernel from commit `d95532225401be5d3395df3814a50f2bb01847a7`. It is unchanged since the initial prediction at `8d9426ed3`.

## What runs

The change is in Family::WideMma's only activation preparation. For an eligible weight with an automatic prefill profile, `route_authorities.cpp` gives priority to the one-pass A8 ring where permitted. Its limit is 64 tokens. WideMma then handles the other eligible calls from 17 tokens, in passes of at most 1024. The upstream invariant profile used for `--activations exact` takes a different route. The measurements compare exact output bytes within the same device and profile. They establish neither bit identity between GPU generations nor a throughput change for the invariant profile.

One CTA still prepares tokens q and q+8. Four warps per token find both maxima before one CTA barrier. The per-thread maximum starts at +0 and takes fmaxf of absolute values, so it remains nonnegative and ignores NaNs. Warp maxima have the same ordering as their unsigned float bits. The power floor, per-token scale and FP16 conversions stay unchanged. Four lanes now write four neighboring 16-byte chunks of one K step instead of writing chunks for four widely separated steps. With K a multiple of 256, p in [0,K/4) enumerates (step=p/4, column=p%4) exactly once. No new scratch, family, admission rule or plan. The four lookahead steps remain reserved. The launch still clears every pending flag and fills the last unit's unused tokens with positive zeros.

The six physical orders cover all eleven WideMma codecs. Halves carries Q4_K and Q5_K, Quarters Q2_K and Q3_K, Eighths Q6_K, Nibbles Q4_0, Pairs IQ4_NL and IQ4_XS, Straight Q8, IQ3_S and IQ3_XXS. The full projection test uses the Halves order only.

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

`verify.py` checks every artifact and archive member, the expected shape, turn and control sets, log confirmations, finite positive timings and absence of duplicate rows. It replays the unit width, cuts, launch counts, PDL-under choice, flags, collectors and L2-ahead predicate from the shipped model of the board and launch. No device ID in this kit changes the candidate. The fixed board facts stand in for the engine device context in this reduced binary.

## Reproduce the measurements

For the production standalone test on Linux with CUDA 12.8.93, use SM 86 for RTX 30 and SM 89 for RTX 40. Substitute `fleetproj` for `fleet` to run the full projection. Extract into a fresh directory per kit.

```sh
mkdir test
tar -xzf kits/fleet.tgz -C test
(cd test && bash run.sh 89 11 591323 > run.csv 2> test.log)
```

For the SM 120a builds the CUDA compiler was 13.4.59 on Linux x86-64. The optional helper sets up the same pinned compiler in the test directory using the wheel URLs, lengths and SHA-256 values in `cuda134/pins.json`. Use an appropriate driver.

```sh
mkdir test120
tar -xzf kits/fleetproj.tgz -C test120
cp cuda134/{new.sh,pins.json,setup.py} test120/
(cd test120 && bash new.sh 120a 11 591323 > run.csv 2> test.log)
```

The scripts compile C++20 with `-O3 -lineinfo -DNDEBUG` and native architecture macros. The SM 86/89 builds set `-rdc=true -DNINFERNO_WITHOUT_NVFP4` and SM 120a sets `-rdc=false -DNINFERNO_BUILD_ARCH_SPECIFIC`. No model files, rented-host identifiers or credentials are included.

For an optional code generation check run `python3 -B check_words.py /path/to/changed-checkout > words.csv`. This builds the isolated harness and the real generic_wide.cu translation unit, the latter with and without the original header overlaid. It compares all six raw ELF .text sections for the stock and changed preparation kernels at each architecture, before link. `windows.csv` records the Windows CUDA 13.4.59 check with MSVC. All 36 pairs matched exactly. Compiler versions and platforms can change the bytes, so compare matching pairs within a build.

| Kit | Turns | Seed | Purpose |
|---|---:|---:|---|
| screen | 9 | 591271 | 84 cells plus 36 edge cases for peak reduction, stores and shared-memory permutation |
| chain | 9 | 591283 | 36 full projection cells, stock versus groups and swizzle |
| proof | 11 | 591307 | 114 cells plus 90 edge cases comparing stores alone, one-barrier stores and swizzle |
| full | 11 | 591307 | 36 full projections with the same intermediate choices |
| fleet | 11 | 591323 | Final preparation in 114 cells plus 90 edge cases |
| fleetproj | 11 | 591323 | Final kernels on 36 complete projections |

The recorded executions are enumerated by `runs.json`. In the first four kits `once` reduces both peaks ahead of one barrier with the whole CTA, `groups` divides the CTA, `run` adds the grouped writes, `swizzle` adds codec-specific shared-memory permutation, and `stores` only regroups writes. Final `paired` expresses `run` directly in the engine header. Their compiler output differs. The final performance tables use only `paired` from the last two kits. Earlier results are retained separately. The baseline is the only stock preparation in WideMma. Other families use different activation arithmetic.

## Correctness and cost

The final standalone kit runs 19 timed shapes for each of the six orders. Host conversion of every finite case independently computes the power, scaling, FP16 cast and output offset. It shares the codec's unchanged value permutation with production. Another 15 untimed cases per order include partial token pairs, padded strides, signed zeros, infinities, denormals, NaNs, a nontrivial flag-clear loop and K=25344 and 25600 where shared memory cannot hold the rows. Edge values compare directly to stock. The kit checks input, scales, activation padding, all flags, four extra K steps and guards. Both final kits explicitly read back the inputs before running on a nonblocking stream. The production test extends `check_wide_widths` to verify positive zeros and untouched lookahead words after the consumer runs.

Full projections use nine actual GGUF banks from six revisions/quant combinations and deterministic synthetic BF16 activations. `fetch_public.py` in the archive only requests the specified public byte ranges, checks the response range and size and verifies whole bank and component hashes. Total weight bytes are 192,184,320. The nine matrices come from Qwen4 35B UD-IQ2_XXS and UD-IQ1_M, Inkling 2 Mini UD-IQ3_XXS, Nemotron 3.5 Lightning 30B IQ3_XXS, Qwen3.6 27B and Qwen3.5 9B Q4_K_M. See `manifest.json` in the archive for the exact layers, formats and revisions.

A graph runs preparation, the actual projection kernel and the collector if selected. Store, AddResidual and SwiGLU are represented. The buffer, scale, finite output bytes, flag guards and input are checked against stock per device at T=72,128,337,1024. For timing, successive projection calls rotate through copies at distinct addresses whose total exceeds twice the device L2. Activations and output addresses are reused. The graph replays at least six projections per timed sample. Residual buffers reset before warmup outside the timed interval. Standalone activation preparation uses 24 graph replays per timing. Arm order is shuffled each turn. No host routing, weight loading or allocation is timed.

Per-cell throughput gain is `100 × (median_turn(stock_us / arm_us) − 1)`. Absolute times use separate medians. A ratio of displayed median times need not equal the paired gain. Tables give one vote to each complete cell, retain ties and losses and use a 5% kernel threshold. Standalone short calls can quantize to the same event time.

## Exposure at 4096 tokens

`shapes.json` counts matching tensor names, types and dimensions in the pinned GGUF trunk layers, excluding declared prediction layers. Optional `python3 -B inventory.py --download` independently rechecks only the public GGUF headers and their digests. The census is a set of candidate calls. It does not show which calls were reached in a trace. The Qwen3.6 GDN mixer output uses the AddResidual operation in `src/models/qwen3_5/execution/text.cpp` and the dense Down in `execution/ffn.cpp` also adds to the residual. Nemotron's Mamba output uses `project_add` in `src/models/nemotron_h/pass.cu`.

`leverage.csv` multiplies the median paired time saved for one T=1024 complete projection by four passes and the count of matching layers. It also gives the baseline latency at which that conditional saving equals 0.3% of elapsed time. The estimate assumes one corresponding call per matching trunk layer per pass, the same dispatch, and additive savings. Segmentation, fusion, loop counts, overlap, cache behavior, loading choices and batch sizes can all change the result. A model-level measurement is required for a served claim.
