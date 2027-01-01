# Short four-stream MTP normalization and packing

Use `final6 admitted` for production timings. The two measured widths match Qwen4 35B-A3B and Qwen3.8-Flash-Next MTP pack geometry. The test starts with BF16 embedding and hidden rows and FP32 norm gains. These are generated buffers. No projection or whole-model throughput was timed.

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

`verify_source.py` compares source, the host predicate and ELF checks to `a441c49ca436cce2f08ec9bf0f207c0695065222`. The third baseline comes from `68cdcdda2b3805d026ac5241f9a70832566673aa`. It retained each embedding and hidden value pair across a reduction. Its cached branch is forced even above its historical launch domain.

## Fresh CUDA runs

Use the architecture matching the GPU. The optional `pinned` argument for 120a downloads the x86-64 Linux toolchain from the URLs in `cuda134/pins.json` into the per-run temporary directory and checks SHA-256 before extraction. No weights or account access are needed.

```sh
bash reproduce.sh stems 86 > first.csv 2> first.log
bash reproduce.sh packet6 89 > streams.csv 2> streams.log
bash reproduce.sh final6 120a pinned > final.csv 2> final.log
```

Build all three with C++20 and `-DNDEBUG`. Timed GPUs use Linux CUDA 12.8.93 on SM75/86/89 and 13.4.59 on SM120a. The final model target uses whole-program compilation on every architecture, unlike the relocatable operator library. For `final6` use `-rdc=false -Xcompiler=-O2 -Xfatbin=-compress-all` with no line information, per the model target. The two earlier screens used `-O3 -lineinfo` and relocatable device code on SM75/86/89. On SM120a all three packets use `-rdc=false`. Every packet carries a pre-test prediction and checksums. The timing scripts are in `kits`. The sample inventory includes hardware, cycles, seed and compiler in `runs.json`. The displaced buffers use the recorded seed plus seven.

The Windows device text audit compiles `qwen4_kernels.cu` in full before and after the edit, plus the final benchmark, with non-relocatable device code. Compare the three original entries with the original code in the packet, five proposed entries with the corresponding packet entries and three original fallbacks with the new build. `windows.csv` stores the 44 pre-link comparisons and SHA-256 digests.

```sh
# CUDA 12.8.93
python3 words.py /path/to/checkout 75 86 89 > audit12.csv
# CUDA 13.4.59
python3 words.py /path/to/checkout 120a > audit13.csv
```

## Work and controls

- `stems` tests static widths alone (`fix`), a single barrier with two shared float4 loads (`tile`) or scalar partials (`scalar`), and the same tree with two or four copies of the embedding CTA (`twin` and `four`). It forces both current schedules, `stock` for the five-CTA code and `stream` for the older two-row implementation.
- `packet6` tried the six-block short grid and a five-block extension to T512. It exposed instruction differences on the ordinary five-block path in the first source revision. The final source makes the first stream index of the single embedding CTA a compile-time zero, restoring identical device code. The extension is rejected. The archive retains all tests through T513.
- `final6` compares `pair`, `single`, `stock`, `stream` and `cached`. The first is selected at six blocks per input token fitting one block per SM within the original shape domain. `single` is the same five-block fallback in the revised source. `cached` is the historical retained baseline. T257 still dispatches the streaming implementation. Each log records the SM count, independently checked against the predicate. `use` 0 means streaming, 2 means pairs, 3 means the five-block organization. Off-schedule rows in the tables report the forced kernels. The older schedules do not run the proposed split in production outside its guard.
- Every case checks raw output, input buffers and padding using the two-row streaming kernel as the reference. Untimed stress uses all BF16 encodings and arbitrary FP32 gain bits. Timed data are finite. A single aligned allocation is compared with a distinct shifted allocation rotating across six sets through 32 tokens and four for larger jobs. Those sets have different input and output addresses, with one common gain plane. The two runs are separate workload cases.
- Each arm runs a graph of 12 calls through T32 and four above that in the confirmation packets. In the screen there are only two calls above T128. CUDA events bracket the graph. Every timing cycle shuffles the arm order and repeats it in reverse. Average both samples per call. `forced` uses the faster of the two current controls inside each pair, `full_pct` also includes the retired kernel when present. Cell speedup is the median paired ratio minus one. Aggregate times and speedups are separate medians of cell statistics.
- The repository test `ninferno_qwen4_mtp_pack_test` uses the CPU FP64 oracle and tests H2048/2560 around the SM-derived bound and T257. A minimal linked Windows SM89 build of the model translation unit and repository test with the project's core libraries returned zero. These timings do not establish end-to-end gains.
