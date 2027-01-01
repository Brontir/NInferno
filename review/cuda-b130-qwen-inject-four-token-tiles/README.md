# Prompt HC injection on Qwen3.8-Flash-Next

This packet measures the separate four-row injection kernel and, in a second test, the immediately preceding low-rank SiLU plus injection. Activations and low-rank outputs are generated. Four complete banks come from public GGUF ranges. The times exclude both matrix projections, the rest of the model, setup and graph construction.

## Results and audit

`results.md` covers the forced controls, width fence, all GPU models and the sweep of alternatives. `cells.csv` has every timed cell. Raw ordered values and byte-check logs are under `samples`. The inventory in `runs.json` records packet, GPU, mirrored cycles, seed and CUDA compiler. A cell is one packet, GPU run, K, width and mode. Independent repeats, where available, have their own section.

From this directory with Python 3.10+ and a checkout containing the proposed code, both bases and the historical control, run the following.

```sh
sha256sum -c SHA256SUMS
python3 verify_source.py /path/to/checkout
python3 verify.py > replay.csv
cmp cells.csv replay.csv
python3 summary.py > replay.md
cmp results.md replay.md
```

`verify_source.py` checks the copied kernels against Git, including the original reduction, the launch predicate, the low-rank partner, and the 21 saved Windows device-code comparisons. The production files and conversion path at the measurement base `8a54a60bd12c6de3578a99a37ee88f5fdebd136c` are unchanged at `2727af5839946619ad7cd9c51e4bc0475e9b242f`. The paired-row alternative is from `a2adb5f45be6d38d7e8481efb09e1c6f79e1aa8c`. If a shallow checkout lacks it, its unmodified kernel is in both archives.

## Data and fresh measurements

`data/fetch_public.py` reads 77,728 header bytes and four 81,920-byte ranges of shard two of [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-Q2_0). The script checks exact partial response boundaries, GGUF type, shape, absolute offsets, finite BF16 values and SHA-256 against `data/manifest.json`. It rechecks cached files. The archive contains no weights. A fresh fetch requires 405,408 payload bytes in total. The runner fetches the data before launch and passes only the two banks for that stage.

- `cross` uses block 0 attention and block 31 FFN. Seven mirrored cycles, seed 595021.
- `hold` uses block 15 FFN and block 47 attention. Nine mirrored cycles, seed 595043. All three kernel arms use the proposal's launch helper, including programmatic serialization for SM120a. `chain=0` measures injection alone and `chain=1` adds the production `lo_contiguous_kernel<false>` with rank 320. The low-rank input and the normalized inputs are separate. `use` marks the production choice, while all three kernels are timed at every width, including outside that choice.

Use the GPU's native architecture. Linux runs used CUDA 12.8.93 on SM86 and SM89 with relocatable device code, and CUDA 13.4.59 on SM120a without it. Both use C++20, `-O3 -lineinfo -DNDEBUG`. The optional `pinned` argument installs the Linux x86-64 CUDA wheels from `cuda134/pins.json` into the temporary run directory after checking hashes.

```sh
bash reproduce.sh cross 86 > cross.csv 2> cross.log
bash reproduce.sh hold 89 > hold.csv 2> hold.log
bash reproduce.sh hold 120a pinned > hold120.csv 2> hold120.log
```

Rebuild the pre-link instruction comparison in a Windows developer shell with the indicated CUDA toolkit. The utility compiles the full translation unit before and after the edit, plus the standalone confirmation code, and compares raw ELF `.text` bytes including the prior SiLU and unchanged fallback.

```sh
# CUDA 12.8.93
python3 words.py /path/to/checkout 86 89 > words12.csv
# CUDA 13.4.59
python3 words.py /path/to/checkout 120a > words13.csv
```

The repository `tools/pdl_sass_audit.py --objects` check on the native SM120a HC object found 117 kernels with a dependency wait and zero disallowed pre-wait accesses (`hcSpecificAudit.log`). A separate SM120 audit including the control-down object gave the same counts (`audithcaudit1037.log`).

## Exposure and interpretation

All 48 trunk layers have both attention and FFN tensors stored as separate BF16 [10240,4] injection beside Q8_0 [10240,320] down in GGUF dimension order. `src/convert/gguf_model.cpp::kept_apart` retains the mixed encodings. `src/convert/qwen4.cpp` uses the direct FP32 vector path. The packet widens BF16 values before timing. The loader, mixer and execution bindings are in `src/models/qwen3_5/{load/qwen4.cpp,qwen4_weights.cpp,execution/prepare.h}`. The loop in `execution/text.cpp` calls `mix(block_q.hc_attention, false, mixed)` and `mix(block_q.hc_ffn, false, mixed)`, each calling `qwen4_hc_mix`. With an explicit injection or rank 320 the form selector takes the unfused route before examining activation policy. This is a static path check. It does not show how much service time a task spends in these calls.

- `stock` assigns a CTA to one row of one token. `pair` is forced for every case and reuses the normalized input between two rows. For each k, eight independent outputs request 48 operand bytes in stock and 40 in pair. The proposed CTA shares two FP32 weights across four tokens and four BF16 values across two rows for 16 operand bytes before caching and tails. A partial tile redirects spare loads to its first valid token. Only valid outputs store.
- `cross` compares six candidates by direct launches. `w2/w4/w8` cover one row with 2/4/8 tokens, `x2/x4` cover two rows with 2/4 tokens, and `r4` covers all rows of one token. `x4` led the long group. It lost on very small calls. `hold` therefore uses a minimum of 16 lane iterations and two columns per SM, enough blocks to fill a wave. K6144 is a forced diagnostic. Only K10240 has real weights. K8192 and K12288 test generalization.
- Both packets check every output and both inputs against stock, including padding. Additional displaced, untimed stress runs use all BF16 encodings and arbitrary FP32 gain bits. Timed outputs in `hold` must be finite. The linked Windows SM89 `ninferno_qwen4_hc_test` passed. It uses a rank-320 fixture at K8192 and compares all FP32 injection bits on a prompt ending with three tail columns against two smaller calls.
- Each graph contains six calls up to T128 and two above it. Real-weight runs alternate two complete input, weight and output buffers. Generated-width tests use a single buffer set. Graphs are warmed and event times divided by call count. Each cycle shuffles the arm order and repeats it in reverse. Average the two observations within each pair, then compare the tile with the faster of `stock` and `pair` in that pair. The cell percentage is 100 times the median ratio minus 100. Tables report separate medians for times and percentages. `better` counts mirrored cycles faster than both controls.
- The first complete RTX 5090 run shows a discontinuity at T4095 and T4096. Standalone stock rose from approximately 185 us at T2048 to over 2100 us. All arms slowed. We retained the two losses to the paired control in both modes. The pre-run GPU status line does not measure clocks during the events. There is no established cause.
