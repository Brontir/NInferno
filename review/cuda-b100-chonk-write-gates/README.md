# Warp-shared residual gates in NemoChonk

Baseline commit 1bf0bcb3b77d16a51881295dd3e3df34e5a9bb14. The proof uses the kernel body from the proposed source in src/models/nemotron_h/pass_nemochonk.cu with only its function name changed. Its two controls are the stock specialization and the original dynamic kernel. The test kit also tries independently replicating the last reduction. See results.md for the retained and discarded variants.

## Offline validation

Use Python 3.10 or later with its standard library.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py >replay.csv
cmp cells.csv replay.csv
python3 -B summary.py >replay.md
cmp results.md replay.md
```

The replay checks archives, case coverage, exact byte-check logs and shuffled sample order. The raw Linux event samples and stderr logs are in samples. Each runs.json row lists kit, GPU, cycle count, seed and compiler version.

## Reproduce on Linux

Run from this directory. The script creates an isolated temporary directory and prints its path. Select 86 or 89 for CUDA 12.8.93, or 120a for CUDA 13.4.59. The optional pinned argument on 120a downloads the exact CUDA tools for x86-64 Linux, verified with the wheel URLs, sizes and SHA-256 digests in cuda134/pins.json. All builds use C++20, -O3, -lineinfo, -DNDEBUG, and -rdc=false like the ninferno_nemotron_h static library. No fast math flags.

```sh
bash reproduce.sh test 86 >test.csv 2>test.log
bash reproduce.sh proof 89 >proof.csv 2>proof.log
bash reproduce.sh proof 120a pinned >blackwell.csv 2>blackwell.log
```

The proof downloads 36,996 bytes in ten public HTTP ranges from [NemoChonk UD-IQ3_XXS](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429). No weight bytes are included here. The proof manifest pins the URL, offsets, dimensions, raw type and checksums. The downloader rejects a full-file response and requires exact size, Content-Range, SHA-256 and finite values. A fresh fetch reconstructed all ten original data ranges byte for byte. check_weights.py also rebuilds the exact uncompressed benchmark tar with the kit and those data bytes and checks the digest. The compressed staging archive used on the GPU hosts had digest 1611752f9153df8bc5421dea6393d0e25e6316f468c1f3557771fd9810d3d369. The check omits the gzip header and timestamp.

## Inputs and coverage

The proof uses the three streams and 3072 channels of Mistral 5 Nano. The two-read case writes block 3 FFN and reads block 4 attention and shortcut MoE. The single-read case writes block 4 attention and reads its FFN. A read-only shortcut also exercises the existing prefetch route. A separate read-only dual port checks the inactive-write contract. The converter in src/convert/gguf_model.cpp maps gains back to FP32 logits using the diagonal entries, halves the write probabilities before inversion, maps endpoints to -200 and +40 and uses max_forget 1. Norm weights round-trip BF16 exactly. Streams and BF16 updates are deterministic generated inputs. All 40 mixer and 32 FFN writes use this shape. Of the 72 writes, 28 precede a dual read. The initial read and optional prefetch reads keep their original code.

Each comparison checks all FP32 streams and both BF16 outputs against stock after one launch and an entire replay. Read-only and missing-output cases check unchanged storage. The checks include destination guards, 2049, 2050, 2591, 2893, 3071 and 3072 channels, signed zero, subnormal and adjacent normal BF16 inputs, FP32 rounding boundaries and saturated logits. The specialized write kernels use all lanes for each shuffle. No coefficient load touches the fourth element of a port.

## Timing

Each arm has a CUDA graph with depth between 1 and 32 according to width. Every event interval times one replay and divides by depth. A replay starts at the same stream image, with one warmup graph and a separate reset before the interval. Within each mirrored cycle each arm appears once in a shuffled order and once in reverse. The two times per arm are averaged. The faster control for that cycle sets the denominator for elapsed-time comparisons. The reported gain is 100 times the median ratio of faster-control time to candidate time, minus 100. Individual before and after times are medians, so their ratio can differ slightly.

Absolute timings depend on the host. The 5070 Ti showed a low initial clock in its log. Keep its relative results paired to the same host. The proof measured isolated residual steps, excluding other kernels or any end-to-end text test. At T4096 the new arithmetic does not address memory traffic and is slightly slower on most devices. No board or length threshold was introduced.

## Compiled functions

Run in a shell with the named nvcc, cuobjdump and host C++ compiler, giving the source checkout with the production patch applied and its baseline commit available.

```sh
python3 -B words.py /path/to/checkout 86 89 >cuda12.csv
python3 -B words.py /path/to/checkout 120a >cuda13.csv
```

windows.csv records standalone compilation on Windows CUDA 12.8.93 and 13.4.59. The complete production source files and the isolated proof produced equal device text for all five controls and four tested arms. The full baseline and proposed objects matched for all seven fallback entry points. This verifies 48 comparisons on three targets. These local compiled-function checks complement the separate Linux byte and timing tests.
