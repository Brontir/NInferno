# NemoChonk expert prefetch prediction

Baseline 1bf0bcb3b77d16a51881295dd3e3df34e5a9bb14. The proof uses the proposed kernel body from src/models/nemotron_h/pass_nemochonk.cu and its shared ops/common/score_id_order.cuh helpers. Results cover the prediction made before an expert fetch. The regular MoE selector is independent. See results.md for retained and discarded variants.

## Offline validation

Python 3.10 or later with its standard library is sufficient.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B verify.py >replay.csv
cmp cells.csv replay.csv
python3 -B summary.py >replay.md
cmp results.md replay.md
```

The replay checks archives, case coverage, exact byte-check logs and shuffled sample order. The raw Linux event samples and stderr logs are in samples. Each runs.json row lists kit, GPU, cycle count, seed and compiler version.

## Reproduce on Linux

Run from this directory. The script creates an isolated temporary directory and prints its path. Select 75, 86 or 89 for CUDA 12.8.93, or 120a for CUDA 13.4.59. The optional pinned argument on 120a downloads the exact CUDA tools for x86-64 Linux, verified with the wheel URLs, sizes and SHA-256 digests in cuda134/pins.json. All builds use C++20, -O3, -lineinfo, -DNDEBUG, and -rdc=false like the ninferno_nemotron_h static library. No fast math flags.

```sh
bash reproduce.sh test 86 >test.csv 2>test.log
bash reproduce.sh proof 89 >proof.csv 2>proof.log
bash reproduce.sh proof 120a pinned >blackwell.csv 2>blackwell.log
```

Each kit downloads 6,144 bytes in three public HTTP ranges from [NemoChonk UD-IQ3_XXS](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429). No weight bytes are included here. The manifest pins the URL, offsets, dimensions, raw type and checksums. The downloader rejects a full-file response and requires exact size, Content-Range, SHA-256 and finite values. An independent fetch reproduced all three original data ranges byte for byte. check_weights.py also rebuilds the exact uncompressed benchmark tar with the kit and those data bytes and checks the digest. The compressed staging archives used on the GPU hosts had digests 1e2749d790350d4e462cfe96d0c9c97cc302735aa1fb83213fb854cd0afd6631 for test and 80e5f4af21348f11588396b74432927cf909715b8cf475443d0507f2fd014f06 for proof. The check omits the gzip header and timestamp.

## Inputs and coverage

The proof loads the 512 FP32 router biases from blocks 12 and 37. The screen only exercises block 4. Logits are generated BF16 data. Shorter expert counts use a prefix of a bank, and other K values are sensitivity checks. The production Mistral 5 Nano prefetch takes six ids per row, when a side branch is available, T is at most 64 and the expert cache still has missing bytes. It can occur at most 28 times in a forward. A fully resident model skips the call.

An independent host loop over GPU-produced FP32 scores checks the exact id order. Each GPU arm is checked independently. The larger score wins, a tie picks the smaller id, and a winner is replaced with negative infinity. When scores are exhausted or invalid, the legacy implementation chooses id zero repeatedly. All ranks are computed using the original sigmoid and FP32 bias addition. The checks include NaNs, signed zeros, infinities, exact ties and unaligned expert counts. The proof also covers every K from one through min(E,16) at fifteen expert counts, with guards on both sides of the output.

## Timing

The stock kernel launches one 1024-thread CTA per token. Tight is an extra 512-thread version that retains the original CTA reduction and pads the absent warps. The exploratory warp arm performs all sigmoid work in one warp. The three stage arms use 128, 256 or 512 threads to fill a 2 KiB shared row before warp zero selects. Proof retains the fastest one, rewritten as a single 512-thread entry. No extra global workspace.

Each arm has a CUDA graph with 32 launches. Each event interval times one replay, divided by depth, after a warmup replay. Within each mirrored cycle each arm appears once in a shuffled order and once in reverse. The two times per arm are averaged. The reported gain is 100 times the median ratio of faster-control time to candidate time, minus 100. Individual before and after times are medians, so their ratio can differ slightly. vs_stock_pct in cells.csv gives the result versus the original 1024-thread kernel.

Absolute timings depend on the host. The 5070 Ti showed a low initial clock in its log. Keep its relative results paired to the same host. An auxiliary stream can hide the entire selection cost. These isolated timings provide no evidence of throughput gains or support for running a full 95B model on a given board.

## Compiled functions

Run in a shell with the named nvcc, cuobjdump and host C++ compiler, giving the source checkout with the production patch applied and its baseline commit available.

```sh
python3 -B words.py /path/to/checkout 75 86 89 >cuda12.csv
python3 -B words.py /path/to/checkout 120a >cuda13.csv
```

windows.csv records standalone compilation on Windows CUDA 12.8.93 and 13.4.59. Full production and isolated proof matched for stock and candidate. The existing fallback was unchanged. These 12 device-text checks complement the separate Linux byte and timing tests.
