# Query-only Gemma 4 preparation

Shared KV layers project Q alone. `src/models/gemma4/target.cu` routes them through `gemma4_q_prepare`. Decision 277 identifies the final 20 of 35 layers on E2B and the final 18 of 42 on E4B. For prompts these layers see only the retained output columns. Scoring can see the full width. T1 through T64 cover the common short calls and T4096 is a long scoring stress case. These are isolated kernel timings on generated inputs. They exclude projection, cache reads and model execution.

The round-cost fixture in `tests/fixtures/round_cost/models.json` gives the E2B and E4B query output widths 2048 and 4096. At head dimensions 256 and 512 these are both eight query heads. The two dimensions have different RoPE coverage. H16, H24 and H32 are separate extrapolation checks.

## Reproduce the tables

In this directory with Python 3.10+ and the proposed checkout including git history, run these checks.

```sh
sha256sum -c SHA256SUMS
python3 verify_source.py /path/to/checkout
python3 verify.py > replay.csv
cmp cells.csv replay.csv
python3 summary.py > replay.md
cmp results.md replay.md
```

`verify_source.py` compares each kernel and included header with the production source. It checks the preserved QKV code at `0d77e540047a21c940d3b6f7c04d5eec3e916f86` and the new host guards. Each CUDA kit directly issues the corresponding device launches. The linked Gemma 4 fused API test checks query-only output against the joint QKV reference including the INT8 basis. The new path excludes dependent launches, partial groups, nonaligned gains and all K/V producers. The original PDL wait and weights audit are unchanged.

## Fresh CUDA runs

Use the architecture matching the GPU. The optional `pinned` argument for 120a downloads the x86-64 Linux toolchain from the URLs in `cuda134/pins.json` into the per-run temporary directory and checks SHA-256 before extraction. No weights or account access are needed.

```sh
bash reproduce.sh qpilot 86 > pilot.csv 2> pilot.log
bash reproduce.sh qproof 89 > fresh.csv 2> fresh.log
bash reproduce.sh qrot 120a pinned > rotation.csv 2> rotation.log
```

Measured Linux builds used CUDA 12.8.93 with `-rdc=true` on SM86 and SM89 and 13.4.59 with `-rdc=false` on SM120a, C++20, `-O3 -lineinfo -DNDEBUG`. `runs.json` carries the exact per-kit seeds, cycle counts and compiler versions. `samples` holds all raw data. All kits include `prediction.md` and source hash lists. The pilot has an additional 3090 run marked repeat. Both pilot runs are excluded from the confirmation statistics.

The Windows device text audit in `windows.csv` checks all 68 pairs at SM75, 86, 89 and 120a with the same compiler versions and RDC settings. Per architecture compare four controls in the old translation unit with the isolated benchmark, four controls and four proposed entries from the new one with that benchmark, and all five original QKV entries including D128 before and after the patch. This is a pre-link ELF check. SM75 had no device timing. To recreate it, use a configured compiler environment with nvcc and cuobjdump.

```sh
# CUDA 12.8.93
python3 words.py /path/to/checkout 75 86 89 > audit12.csv
# CUDA 13.4.59
python3 words.py /path/to/checkout 120a > audit13.csv
```

## Controls and arithmetic

- `stock` uses the current query-only schedule, scalar gain loads at D256 and packed at aligned D512. `gain` forces the other gain load at the same grid. The D256 packed control is a legal template instantiation outside the currently emitted query-only dispatch. `short` forces the old four-warp QKV kernel at D256. It is normally gated on having KV rows and is launched here with enough CTAs for all Q rows. `forced` takes the minimum of these alternatives and stock separately in each forward/reverse pair.
- The pilot also probes regular shared sine and cosine arrays, row-transposed and XOR-permuted angles, loads above and below the CTA barrier, and a four-warp CTA. Its guarded specializations support partial head groups. Production only handles complete groups of eight heads when the current grid already supplies one warp per row. The proposed grid doubles the block count by using four warps when one CTA per SM can cover it, keeping eight otherwise. The other new CTA geometry is measured as a separate competitor. No per-card table is used.
- The arithmetic retains contiguous features per lane, the same warp sum of squares, gain multiplication, FP64 phase reduction, FP32 sincos and FMA order and optional Walsh-Hadamard basis. Untimed checks include both bases on every GPU with all 65,536 BF16 input patterns, long positions, padded source strides, incomplete rotary tiles and output guards. Every arm must match the complete stock output bytewise before timing. Timed turned rows appear only on builds using the INT8 row codec.
- CUDA events measure warmed graphs. Forward orders are randomized then exactly reversed. Average the two per-call times, divide the reference by the candidate, take the median over pairs and finally the median over distinct shape/device cells. The table times are independent medians. `alternate_pct` compares the selected geometry to the other new geometry or, in the exploratory screen, the best other experiment.
- `qproof` uses repeated addresses, with 32 calls through T64, eight through T512 and three above. `qrot` rotates 16 addresses at D256 through T64 and four on larger calls or D512. T4096 visits 128 or 256 MiB of queries and outputs. Rotating calls stage 32, eight or four launches at the same length boundaries, with different gains, inputs and outputs, a fresh seed and padded source stride.
