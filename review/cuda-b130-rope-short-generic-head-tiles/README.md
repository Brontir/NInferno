# Short generic R64 rotation

The primary result is `short`, seed 594827, eight GPUs. The second seed 594839 is reported separately. Both use the same candidate as the production header. Generated BF16 Q and K buffers follow the 24+2 geometry of Qwen3.8-Flash-Next, along with scaled, vision and single-tensor controls.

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

`verify_source.py` compares source, the host predicate and ELF checks to `a441c49ca436cce2f08ec9bf0f207c0695065222`. Both the original and the proposed full translation units were checked locally against the integration base. `windows.csv` stores the pre-link .text sizes and SHA-256 digests, with separate rows for the original controls, candidate and unchanged fallbacks.

## Fresh CUDA runs

Use the architecture matching the GPU. The optional `pinned` argument for 120a downloads the x86-64 Linux toolchain from the URLs in `cuda134/pins.json` into the per-run temporary directory and checks SHA-256 before extraction. No weights or account access are needed.

```sh
bash reproduce.sh turn 86 > first.csv 2> first.log
bash reproduce.sh short 89 > streams.csv 2> streams.log
bash reproduce.sh short 120a pinned > final.csv 2> final.log
```

Measured Linux builds used CUDA 12.8.93 with `-rdc=true` on SM75, SM86 and SM89 and 13.4.59 with `-rdc=false` on SM120a, C++20, `-O3 -lineinfo -DNDEBUG`. `runs.json` carries the exact per-kit seeds, cycle counts and compiler versions. `samples` holds all raw data. All kits include `prediction.md` and source hash lists. For each pre-link comparison use nvcc and cuobjdump in a configured compiler environment. Versions and RDC settings match Linux.

```sh
# CUDA 12.8.93
python3 words.py /path/to/checkout 75 86 89 > audit12.csv
# CUDA 13.4.59
python3 words.py /path/to/checkout 120a > audit13.csv
```

Use `bash reproduce.sh repeat 89` to select seed 594839. CUDA events bracket the captured rotations only. Each graph operates in place on the same buffers for 12 rotations up to T64, four through T576 and one thereafter. Device copies restore the same starting state before every replay, outside the interval. Each arm has a warmup. The production packet also compares every output byte after just one call. The candidate runs even outside its launch bounds for diagnostic timings. Only active rows represent the proposed change.

## Scope and failures

- `twist` is the original failed screen. The CTA-shared S8 arm differed on the scaled, odd-stride BF16 stress case in the second rotary half. The generated FFMA contracted the sine product. The first seed 594803 reproduces this failure before timing. Its reproducer is expected to return status 2. All five failures are archived.
- `turn` repeats the original inputs and six decompositions after explicitly retaining the scalar cosine contraction. The first three assign 1/2/4 heads per warp without sharing, the others share one CTA table among eight warps loading 1/2/4 heads each. Only `stock` and `packed` are existing 128-thread launches. `s8` won the small grids as a group but lost on large grids. A hypothetical fixed-frequency `lookup` for 24/2 changed BF16 results.
- `short` keeps the eight-head split subject to the launch guard. Its stress rows force the kernel on both scaled seeds, odd strides, extreme positions, guard zones and all BF16 bit patterns. Direct and repeated rotations are compared with the current generic scalar kernel. Logs use `equal` for the mandatory comparisons, and `alternative lookup errors` with a nonzero mask for the excluded static-table control. For `turn` bit 8 (256) denotes this mismatch. For `short` it is bit 9 (512). The verifier requires correct masks and exact outputs from every other candidate and control.
- On both packets with timings, the two halves of each shuffled forward/reverse pair are averaged per arm. The gain is the median paired ratio minus one. For each timing pair the faster control is the minimum over the deployed launch and the alternatives. In `short` these include scalar CTA sizes 128/256/512/1024 plus their packed equivalents. The fixed table uses a different frequency sequence and is timed separately. Its speed and mismatched element counts are included in `results.md`. Aggregate times and gains take separate medians over cells. All comparisons are against kernel times. No model or end-to-end speed is implied.

For the code audit, Windows nvcc compiled the complete launcher at both revisions and the `short` translation unit. At each architecture, both original generic entries are compared with the same kernel in the packet, both fallbacks in the patched build are compared with the original build, and the two fallbacks plus the candidate in the patched unit are compared with the packet. `windows.csv` records those 28 pre-link checks. The archived failed and discarded screens use the original header set and are checked separately by `verify_source.py`.
