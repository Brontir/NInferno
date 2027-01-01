# Inkling 2 attention preparation

The main table is `Public clip tables / direct` in `results.md`. `cells.csv` keeps per-card measurements for the two controls and four experiments, including suppressed and out-of-scope lengths. Timed inputs have 24 query heads, 8 KV heads, D128 and Dr16. Generated activations, measured calls, no whole-model run.

## Offline audit

Use Python 3.10+ and the proposed checkout including git history. The tests do not need a GPU for this step.

```sh
sha256sum -c SHA256SUMS
python3 verify_source.py /path/to/checkout
python3 verify.py > replay.csv
cmp cells.csv replay.csv
python3 summary.py > replay.md
cmp results.md replay.md
```

`verify_source.py` compares the preserved kernel bodies to `0d77e540047a21c940d3b6f7c04d5eec3e916f86` and checks the final direct kernel, included headers, separate BF16 append and production branch. The timed runs use `0d77e5400`. The patch and Windows audit target `ed4406f4e65e5543b89f468d46144db6d899b633` after the short projection, sink and controller changes. The script compares the exact source spans in the base pass, preparation and reference test between both commits. The same 28 stock, fallback and candidate instruction checks were recompiled after porting and produced identical `windows.csv`, SHA-256 `900767683725b3707e1e216514fd8188907fa74d83090fdba9ee8ce716020d8a`. No GPU run is attributed to the newer commit. The linked operation test in the patch also checks both sides of 128 columns and both attention modes.

## Fresh CUDA runs

Use the architecture matching the GPU. Samples used Linux CUDA 12.8.93 with `-rdc=true` on SM86 and SM89 and 13.4.59 with `-rdc=false` on SM120a, C++20, `-O3 -lineinfo -DNDEBUG`. For 120a the optional `pinned` argument downloads the x86-64 Linux toolchain from `cuda134/pins.json` into the temporary build directory and checks SHA-256 before extraction.

```sh
bash reproduce.sh stripe 86 > first.csv 2> first.log
bash reproduce.sh direct 89 > pilot.csv 2> pilot.log
bash reproduce.sh gains 120a pinned > final.csv 2> final.log
```

Only `gains` fetches weight data. Four public byte ranges, totaling 27,648 bytes, from `unsloth/Inkling-2-Mini-GGUF`, `Inkling-2-Mini-UD-IQ3_XXS.gguf` at revision `8078d149286eec7193795413b9e0643da6d11fa1`. See the kit's `manifest.json` for offsets, names, dimensions and hashes. The fetcher verifies Content-Range and SHA-256. The timed runs staged the exact same four ranges alongside these sources before calling `run.sh`. The script rechecks `weights.sha256`. No tensors are redistributed. Sliding uses block 0, full uses block 17 with positions shifted by 8192. FP32 limits are 22.627417 and 8, alpha 0.1 and floor 8192.

The separate Windows audit compares pre-link ELF device text, with the same compiler versions and RDC settings. Across SM75, 86, 89 and 120a, compare two preparation kernels to stock, three to the proposed translation unit and both existing kernels before and after the edit. The separate append has a source check only. SM75 was compile-only. Use a configured compiler environment with nvcc and cuobjdump.

```sh
# CUDA 12.8.93
python3 words.py /path/to/checkout 75 86 89 > audit12.csv
# CUDA 13.4.59
python3 words.py /path/to/checkout 120a > audit13.csv
```

## What the controls mean

- `separate` prepares all four in-place projections then calls the BF16 column append through 128 columns, or regular BF16 append above it. This is the stock prompt path above 128.
- `append` is the existing in-place combined kernel, dispatched through 128 and forced above the cutoff. `forced` takes the faster of these two measured paths per pair.
- `paired` puts Q and its relative row together and keeps a separate append. `paired_cache` combines the append while retaining the two writes back to the frame. `solo` removes the frame writes but retains separate Q and relative warps. `direct` combines both changes. `alternate_pct` uses the fastest other experiment in each pair.
- The model invokes the direct operation only when the frame has no observer and the short static filter did not already prepare the heads. The direct operation leaves filtered K and V unchanged. The oracle compares every observable byte, including Q, relative and cache guards, to `separate`. Before comparing it checks both unused frame planes against the inputs. Non-timed cases include odd and ragged heads, all BF16 bit patterns, empty rows and untouched cache entries. Timed B4 rows have shorter valid tails. Ring buffers and shuffled page tables use reversed bindings.

Each round randomizes the arm order and runs the reverse order too. Average those two samples before selecting the fastest control. Report the median of per-pair speed ratios minus one, separately from each median time. Cells have equal weight. Short timings can be tied at event resolution. All packets include the original prediction and file hashes. `runs.json` carries the round counts, seeds and compiler versions.

The first `stripe` screen repeats 24, 8 or 3 calls per graph and uses generated clip tables. `direct` and `gains` reset the input and clear the cache before timing one graph call, with correctness checks both eager and captured. The direct screen uses generated clip tables. The final confirmation changes the seed and lengths and uses public tables. The tables headed `Bypass` time the direct experiment for comparison only. Existing dispatch stays active through 128 columns.
