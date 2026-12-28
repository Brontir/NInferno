# NInferno

**Fast LLM inference on the NVIDIA GPU you already own.**

> **Public beta (0.1.0-beta.3, the newest release).** New in it: [Inkling-2-Mini](#inkling-2-mini)
> with measured speeds, and [Qwen4-35B-A3B](#qwen4-35b-a3b) from the official FP8 checkpoint.
> NInferno runs every day on the cards in our lab, but it is still a beta (the third, after
> 0.1.0-beta.1 and beta.2; 0.1.0 itself is not released yet): expect rough edges on other cards and
> setups. If something breaks or runs slower than the tables below say, please
> [open an issue](https://github.com/Brontir/NInferno/issues) with `ninferno-serve --version` and
> the startup log. [Release notes](https://github.com/Brontir/NInferno/releases/tag/v0.1.0-beta.3).

NInferno is an inference server for a single NVIDIA GPU, from a GeForce RTX 20 or a V100 up to an
RTX 5090. It ships with settings measured on real cards of each generation: which quantization fits,
which drafter to speculate with and how deep, which kernel runs each layer. You name a model on
Hugging Face and it starts with those settings; the GUI shows what changes if you trade context,
users or precision. On one stream, [speculative decoding](docs/README.md#words-used-here) usually runs a model 1.2 to 2.5 times as fast as plain
decoding of the same weights (about 1.4 times on a typical page; on a V100 it can be no faster),
depending on the model and the task ([measured](docs/performance/README.md)).

<!-- perf-summary:begin -->
**Out of the box**, NInferno decodes speculatively: a light drafter proposes tokens and the full model checks every one, so the output follows the full model's distribution. llama.cpp, ik_llama.cpp, Ollama, vLLM and SGLang do not draft unless set up to. NInferno drafting at a fixed MTP ×3 (DFlash ×7) over each engine as it starts by default, on the same weights, GPU and prompts, on the 7 models with a drafter measured: the median, and the pairs NInferno wins of all (above ×1.00 NInferno is faster, **bold** slower).

| Engine | One stream | 8 streams | Prefill 24K |
|---|---:|---:|---:|
| llama.cpp | ×2.22 · 86/86 | ×2.24 · 73/83 | ×1.08 · 72/86 |
| ik_llama.cpp | ×2.27 · 77/77 | ×4.42 · 70/70 | ×1.25 · 84/86 |
| Ollama | – | – | ×1.08 · 74/86 |
| vLLM | ×2.25 · 29/29 | ×1.37 · 25/28 | ×1.11 · 22/29 |
| SGLang | ×2.19 · 20/20 | ×1.42 · 23/23 | ×1.10 · 15/20 |
| ninfer-all | ×1.03 · 4/4 | **×0.93** · 0/4 | **×0.95** · 0/4 |

–: fewer than 3 pairs measured so far (Ollama one stream 1, Ollama 8 streams 1).

A pair counts only when both engines ran one GPU, one weights file (the same sha256, or the same pinned repository revision for vLLM and SGLang), the same prompts, 16-bit KV cache, 2048-token prefill batch and context, every answer 512 tokens; NInferno drafting with MTP ×3 (DFlash ×7 where NInferno has no MTP ×3 row). Its default `--spec auto` picks the drafter and depth per card and load; at 4 to 8 streams it runs about 8–12 % below MTP ×3 on RTX 30 cards and about 3 % below on an RTX 4090 (#1412, one model). The other engine without speculation (ninfer-all, whose docs start it drafting, with the same method and depth).

**Like for like**, no speculation on either side, the same weights, KV width and batch:

| Engine | One stream | 8 streams | Prefill 24K |
|---|---:|---:|---:|
| llama.cpp | ×1.13 · 149/149 | ×1.51 · 128/130 | ×1.09 · 126/149 |
| ik_llama.cpp | ×1.15 · 106/106 | ×3.03 · 91/91 | ×1.28 · 128/131 |
| Ollama | ×1.13 · 141/141 | ×2.45 · 123/123 | ×1.09 · 128/148 |
| vLLM | ×1.10 · 39/40 | **×0.98** · 16/44 | ×1.10 · 26/40 |
| SGLang | ×1.06 · 30/35 | ×1.00 · 20/40 | ×1.07 · 22/35 |
| ninfer-all | ×1.02 · 12/16 | ×1.09 · 8/10 | **×0.96** · 5/16 |

Exact mode (`--activations exact`), the same tokens whatever the load: the default runs prefill ×2.73 and one stream ×1.15 as fast as it.

[Every out-of-the-box pair](docs/performance/compare/out-of-the-box.md) · [all comparisons, MTP against MTP too](docs/performance/compare/README.md).
<!-- perf-summary:end -->

- **GPUs:** NVIDIA only: GeForce RTX 20 to 50, RTX PRO and workstation cards, V100, T4, A10, A100,
  L4, L40S. H100, H200, B200 and B300 have their own engines in the release, but nobody has run
  them on those cards yet.
- **Models:** Qwen4, Qwen3.5, 3.6 and 3.8, Gemma 4, gpt-oss, Nemotron 3.5, Muse Glimmer, Inkling 2
  and Mistral 5 Nano, and fine-tunes of those architectures with their weights merged, as published
  on Hugging Face: GGUF, NVFP4, MXFP4, FP8, AWQ, GPTQ. Llama, Mistral, Qwen2/3, Phi-3, Gemma 3 and similar decoders run on a generic path that is
  less tuned; other architectures are refused at start.
- **Speed:** speculative decoding (MTP, DFlash, DFlash2, the Gemma 4 assistant), every drafted token
  checked by the full model; kernels chosen per GPU; one to eight concurrent streams.
- **Long context:** YaRN and LongRoPE as the checkpoint defines them, KV cache in 8 bits or less where it
  leaves room for more context.
- **Prompt cache:** a repeated prefix (system prompt, chat history, a document) is not computed
  again: its KV state stays in GPU memory, then in pinned host RAM. Never on an SSD†.
- **API:** OpenAI (`/v1/chat/completions`, `/v1/responses`) and Anthropic (`/v1/messages`) on one
  server, with tool calls, structured output, vision and PDF documents.
- **Reproducible output:** `--activations exact` gives the same tokens whatever the load, the batch or
  the drafts.

<sub>† A KV cache rewrites its storage all the time, which is cheap for RAM and wears out an SSD.
NInferno keeps it in RAM.</sub>

### What it does not do

So you do not find out after the download:

- **One GPU per process.** No tensor or pipeline parallelism yet; pipeline parallelism across a few
  consumer cards is on the [roadmap](#roadmap).
- **The model must fit in GPU memory.** No offload of layers or experts to system RAM yet (also on the
  roadmap). The one exception is Qwen4's engram table, a lookup table read from pinned system RAM
  when the card has no room for it.
- **One to eight concurrent requests**, fixed at startup. It is built for a person or a small team,
  not for serving hundreds of users.
- **NVIDIA only**, on Linux and Windows (a native engine; WSL 2 works too, but Windows does not need it). No AMD, Apple, Intel or CPU-only
  backend. GTX 10 and GTX 16 cards are not supported: GTX 16 chips have no tensor cores, and the
  Linux installer asks before it installs for one.
- **No `/v1/completions`, `/v1/embeddings` or LoRA adapters.** Raw-text completion (used by
  fill-in-the-middle code completion) is planned; embedding models and adapters loaded at run time are
  not.

### Where it came from

NInferno grew out of [ninfer](https://github.com/Neroued/ninfer) by
[Neroued](https://github.com/Neroued), a very fast engine for Qwen on NVIDIA GPUs. At
[Brontir](https://brontir.com) we needed fast local inference for an MCP server we were building,
found ninfer, and started sending patches upstream. The more we used it, the more we wanted it to run
on the cards people actually have, from an RTX 2080 Ti to an RTX 5090, with more model families and
formats than the original set out to cover. That became this project. Thank you, Neroued: none of it
would exist without ninfer. The [acknowledgements](#acknowledgements) list every project NInferno
takes code or ideas from.

### How it is built

Almost all of the code in this repository was written by AI models, under the direction of one
maintainer ([Michael Dementii](https://github.com/MichaelDementii)), starting in mid-August 2026.
Claude Code writes the code and runs the experiments on our lab's GPUs; OpenAI's Codex reviews every
pull request, and a second Claude model reviews it independently.

So don't take our word for it: changes are checked against bit-exact reference outputs (selector goldens, exact-mode
tests) and against our exact mode by perplexity and KL divergence, and kernel or selection changes
are measured end to end on the GPUs they affect, on the cards of five generations (Volta to Blackwell) in our lab,
before they are merged. Measurements are published with the commands that
produced them, and the [measurement kit](docs/maintainer/user-measurement-kit.md) lets you check them
on your own card. If something does not hold up, please open an issue.

### Network access

There is no telemetry. Everything NInferno sends or downloads is on this list, and each item can be
turned off.

- **Update check.** A release build asks `ninferno.brontir.com` at start whether a newer release
  exists: two small requests (the manifest and its signature), at most once a day (the answer is
  kept). They carry only `ninferno/<version>` as the user agent. As with any website, the server
  sees your IP address; its access log records the address, the file asked for and the user agent.
  On Windows the tray launcher and the server check separately. The check installs nothing; an
  update is installed only when you ask (`ninferno-update`, or **Update** on Windows).
  `NINFERNO_UPDATE_CHECK=0` turns it off.
- **Hugging Face.** Only for a model you name by its hub id (`org/name`), and for the local page:
  - At start the hub's API is asked which commit and files a branch (`main`) or tag names, and
    for the model card (what the model is, its base model). A branch's answers are kept for a day
    and a commit's (`org/name@<sha>`, a pinned drafter) for good, so most starts ask nothing. An
    older branch answer is asked again; a hub that does not connect and start answering within
    3 s leaves the kept answer in use (one log line) and is not waited for again for an hour. A
    plain start therefore notices a moved branch within a day; `--refetch` and the local page's
    hourly check ask the hub directly. `NINFERNO_HUB_REVISION_TTL=0` keeps nothing.
  - Downloads are the model you named, plus, when its speculation rests on one, its separate
    drafter: the log names the drafter's repository, size and measured speed-up before it starts.
    `--drafter-download off` never downloads a drafter (a model's own MTP layers still draft). A
    GGUF model without tokenizer files also takes them from the base model it names.
  - [`ninferno-ui`](docs/ui.md) lists the catalog's repositories (file names and sizes, the GGUF
    headers) at start and asks at most hourly whether a model's branch moved; its Find page
    searches the hub when you use it. `ninferno-ui --offline` asks nothing.
  - `HF_HUB_OFFLINE=1` makes every tool use the local cache only.
- **Your Hugging Face token** is optional: only gated or private repositories need one. It is sent
  only to Hugging Face (and `HF_ENDPOINT` when you set one), never to a file host it redirects to or
  anywhere else, and never written to a log.
- **Image, video and PDF URLs in requests.** A client may name media by URL instead of sending it
  inline; the server then fetches it (never from private or loopback addresses, at most 256 MiB).
  `--remote-media auto` (the default) does so only while the server listens on loopback
  (`127.0.0.1`, the default); a server bound beyond it (`--host 0.0.0.0`) takes inline `data:` media
  only, unless you pass `--remote-media on`. `--remote-media off` never fetches. The start log says
  which (`remote media | ...`). `auto` sees only the server's own address: behind a reverse proxy
  or a tunnel to a server on `127.0.0.1`, pass `--remote-media off`. The local page passes it to
  the servers it starts when the page itself listens beyond loopback (`ninferno-ui --listen`).
- **`ninferno-connect`** (sharing your server through a router) is an
  [experimental](docs/connect.md) opt-in tool, built from source only and not in the release
  package.

The server and the local page listen on `127.0.0.1` only unless you pass `--host`; see
[beyond your machine](docs/serving.md#beyond-your-machine) to reach them from another one.

## Contents

- [Supported models](#supported-models)
- [Performance](#performance)
- [Quick start](#quick-start)
- [How it works](#how-it-works) · [Limits](#limits)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Documentation](#documentation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Supported models

| Family | Models | Speculative decoding | Input |
|---|---|---|---|
| Qwen4 | [Qwen4-35B-A3B](#qwen4-35b-a3b) (MoE) | MTP (DFlash2 loads, not chosen by `auto`) | text |
| Qwen3.5 | Qwen3.5-0.8B, Qwen3.5-2B, Qwen3.5-4B, Qwen3.5-9B | MTP (unsloth's 0.8B and 2B GGUFs carry no MTP layers: no speculation) | text, image, video |
| Qwen3.6 | Qwen3.6-27B, Qwen3.6-35B-A3B (MoE) | MTP, DFlash | text, image, video |
| Qwen3.8 | Qwen3.8-27B | MTP, DFlash2 | text, image, video |
| Gemma 4 | Gemma 4 E2B, E4B, 12B, 26B-A4B (MoE), 31B, and Google's QAT weights of each | Gemma 4 assistant | text, image (E2B, E4B: text) |
| gpt-oss | gpt-oss-20b (MoE) | DFlash | text |
| Nemotron 3.5 | Nemotron 3.5 Lightning 30B-A3B (MoE) | MTP | text |
| Muse Glimmer | Muse Glimmer 30B | DFlash | text |
| Inkling 2 | [Inkling-2-Mini](#inkling-2-mini) (MoE) | none yet ([#1421](https://github.com/Brontir/NInferno/issues/1421)) | text |
| Mistral 5 | Mistral 5 Nano (NemoChonk-Nano-95B-A7B, MoE; its GGUF files, on a card they do not fit with `--expert-offload auto`) | none yet ([#1608](https://github.com/Brontir/NInferno/issues/1608)) | text |

- **Weights:** each model runs as published on Hugging Face (GGUF, NVFP4, MXFP4, FP8, AWQ,
  GPTQ), and so do its fine-tunes. A quantization the engine cannot read is refused at start,
  with the reason. [Weight conversion](docs/weight-conversion.md) lists each family's formats.
- **Image and video:** start with `--vision`, for models whose vision tower the engine reads
  (Gemma 4 12B's `gemma4uv` tower is not supported yet); video is Qwen's. A GGUF needs its
  `mmproj` file beside it (converted with the model).
- **Speculative decoding:** the full model checks every drafted token. `--activations exact`
  makes the output identical whatever the load, batch or draft, at some speed
  ([quality checks](docs/perplexity.md)).
- **KV cache:** BF16 or FP8 for every family but Inkling 2 (BF16 only); Qwen also INT8, NVFP4 and K8V4 (8-bit keys, 4-bit
  values).

### By GPU generation

| | Blackwell<br>RTX 50, PRO 6000 | Ada<br>RTX 40, L4, L40S | Ampere<br>RTX 30, A10, A100 | Turing<br>RTX 20, T4 | Volta<br>V100 |
|---|---|---|---|---|---|
| GGUF, MXFP4, AWQ, GPTQ | ✓ | ✓ | ✓ | ✓ | ✓ |
| NVFP4 | ✓ native | slower path¹ | slower path¹ | slower path¹ | slower path¹ |
| FP8 weights | ✓ | ✓ | ✓ 16-bit math | ✓ 16-bit math | ✓ 16-bit math |
| BF16 weights | ✓ | ✓ | ✓ | ✓ via FP16² | ✓ via FP32 |
| FP8 KV cache | ✓ | ✓ | ✓ emulated | ✓ emulated | ✓ emulated |
| Driver | 580+ | 580+ | 580+ | 580+ | 570+ (CUDA 12.8 build) |

¹ Runs on generic kernels, not yet measured; the model's GGUF is the measured choice.
² FP16 range: values under 2⁻²⁴ round to zero.

### Which model for what

A place to start, by your card's memory. NInferno measures speed, not answer quality: each pick is
a model measured on cards of that size, with its speed for one request at the default settings
(tok/s, `--spec auto`; for Qwen4 its `mtp ×3` setting on the 2026-12-07 files; click for every
setting measured and its command).

| GPU memory | Chat: a MoE model, fast answers | Code: a dense model, all its weights at work on every token² |
|---|---|---|
| 11-12 GB | Qwen3.5-9B `Q4_K_M`: [167](docs/performance/runs/rtx2080ti/qwen3.5-9b.md) (RTX 2080 Ti), [117](docs/performance/runs/rtx3060/qwen3.5-9b.md) (RTX 3060), [173](docs/performance/runs/rtx4070ti/qwen3.5-9b.md) (RTX 4070 Ti)¹ | Qwen3.8-27B `UD-IQ2_XXS`: [61.1](docs/performance/runs/rtx2080ti/qwen3.8-27b.md) (RTX 2080 Ti), [115](docs/performance/runs/rtx4070ti/qwen3.8-27b.md) (RTX 4070 Ti) |
| 16 GB | Qwen4-35B-A3B `UD-IQ2_XXS`: [376](docs/performance/runs/rtx5070ti/qwen4-35b-a3b.md) (RTX 5070 Ti), [308](docs/performance/runs/rtx4070tisuper/qwen4-35b-a3b.md) (RTX 4070 Ti SUPER) | Qwen3.8-27B `UD-IQ3_XXS`: [130](docs/performance/runs/rtx5070ti/qwen3.8-27b.md) (RTX 5070 Ti), [57.5](docs/performance/runs/rtx4060ti/qwen3.8-27b.md) (RTX 4060 Ti) |
| 24 GB | Qwen4-35B-A3B `UD-IQ3_XXS`: [377](docs/performance/runs/rtx4090/qwen4-35b-a3b.md) (RTX 4090), [279](docs/performance/runs/rtx3090/qwen4-35b-a3b.md) (RTX 3090) | Qwen3.8-27B `UD-Q4_K_XL`: [119](docs/performance/runs/rtx4090/qwen3.8-27b.md) (RTX 4090), [91.7](docs/performance/runs/rtx3090/qwen3.8-27b.md) (RTX 3090) |
| 32 GB | Qwen4-35B-A3B `UD-IQ3_XXS`: [535](docs/performance/runs/rtx5090/qwen4-35b-a3b.md) (RTX 5090); `UD-Q4_K_M`: [113](docs/performance/runs/quadro-gv100/qwen4-35b-a3b.md) (Quadro GV100) | Qwen3.8-27B `UD-Q4_K_XL`: [216](docs/performance/runs/rtx5090/qwen3.8-27b.md) (RTX 5090), [61.7](docs/performance/runs/v100-32gb/qwen3.8-27b.md) (Tesla V100) |

¹ A dense 9B model: no MoE model was measured on an 11-12 GB card.

² Qwen3.8-27B is the one dense model measured at every size here, from 11 GB up. Gemma 4 31B
(24 GB and up) and Muse Glimmer 30B are larger dense models, measured too.

- **Both kinds chat and write code.** A dense model is slower; its drafters gain the most on code
  and math, where the guesses are right most often (Qwen3.8-27B with DFlash2 on the RTX 4090: ×4.6
  to ×5.5 on code and math against ×1.86 on prose,
  [measured](docs/maintainer/decisions.md#50-speculation-gains-are-weighted-by-our-benchmark-task-mix-2610-2710)).
- **Fewer bits fit a larger model on a small card** but cost some accuracy: on 11-16 GB the picks
  are 2- and 3-bit files. The other way is a smaller model at 4 bits, as the 11-12 GB chat pick.
- **`auto` is not always the fastest for your workload:** each linked page lists every setting
  measured (one request, several, decode after a long prompt), with the command for each.
- **Qwen4 also wants 32 GB of system RAM** for its engram table ([Qwen4](#qwen4-35b-a3b)).
- **More models:** Gemma 4, gpt-oss, Nemotron 3.5 and Muse Glimmer are measured too; your GPU's
  [page](docs/performance/README.md) lists every model measured on it.

### Qwen4-35B-A3B

New in 0.1.0-beta.2, text only. Pick the file by your card's memory, from
[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), and pass it with
`--quant`:

| GPU memory | `--quant` | Download |
|---|---|---|
| 16 GB | `UD-IQ2_XXS` (about 185K context measured at one request on an RTX 4070 Ti SUPER) | 11.88 + 11.52 GB |
| 24 GB | `UD-IQ3_XXS` for speed under load and a long context; `UD-Q4_K_M` for higher precision (the local page's ★, below) | 17.21 + 11.52 GB; 23.66 + 11.52 GB |
| 32 GB | `UD-IQ3_XXS` for speed (measured on the RTX 5090); `UD-Q4_K_M` for higher precision (measured on the RTX 5090 and 3090, below) | 17.21 + 11.52 GB; 23.66 + 11.52 GB |

- **Which files were measured:** unsloth re-uploaded every quant on 2026-12-07 (commit `400b9113`)
  with an updated MTP layer. Only the MTP block (`blk.40.*`, about 0.5 GB of the main file) changed.
  The header, the tokenizer, every other tensor and the engram file are byte-identical to the
  2026-12-04 files (commit `85a51187`)
  ([#1438](https://github.com/Brontir/NInferno/issues/1438)). So the precision numbers below hold for
  both. The new MTP layer is accepted more often, so speculation runs deeper and faster. The
  Qwen4 speed rows of the RTX 5090, 4090, 3090, 4070 Ti SUPER and 5070 Ti were measured on the new
  files; the other cards' Qwen4 rows and the explicit `--spec` settings dated 2026-12-04/05 were
  measured on the old ones. A download made before 2026-12-07 keeps
  serving its old files, with a notice. `--refetch` takes the new ones, or unsloth's
  `MTP/graft_mtp.py` patches only the MTP bytes in place (the result is the new file, byte for byte).
- **The local page's ★ and a start without `--quant` follow one rule**, not this table: the
  largest file that fits the context and requests you ask for on your kind of card, planned before
  the download. On a real 24 GB card the page and the start pick `UD-Q4_K_M`: an RTX 3090 with no
  display started it with 57,536 tokens of context. A plan for a named board
  (`--plan-device "RTX 3090"`) is conservative: it counts 0.3-0.9 GiB less free memory than the
  real card has, so it may name a smaller quant
  ([#1435](https://github.com/Brontir/NInferno/issues/1435)). Both quants work; choose by what you
  need, with `--quant` or the page's row:
  - `UD-Q4_K_M`: more bits, so closer to the original model, but a much shorter context (see yours
    with `--quant UD-Q4_K_M --plan --no-load`; the start decides and logs `plan | ...`). With
    several requests `auto` drafts nothing for it: on the RTX 3090 from 4 requests at a 32K context
    (the pool rule, [#1389](https://github.com/Brontir/NInferno/issues/1389); ³ below).
  - `UD-IQ3_XXS`: speculation at every load measured, and a far longer context (context per user,
    below).
- **Two files per quant.** The second is the engram table (a lookup table that layer 1 reads 16
  rows of per token): 11.52 GB, the same file for every quant up to `UD-Q4_K_XL`, 15.36 GB for the
  `UD-Q5_K` quants and 21.76 GB from `UD-Q6_K` on. `--quant` fetches both.
- **12 GB or less: it does not fit.** Even `UD-IQ2_XXS`'s main file is 11.88 GB. On those cards run
  Qwen3.8-27B (`UD-IQ2_XXS`) or Qwen3.5-9B (`Q4_K_M`), both measured on 11-12 GB cards
  ([how to launch each model](docs/performance/launch.md)).
- **Why one quant below Qwen3.6-35B-A3B on the same card:** at the same quant Qwen4's main file is
  larger (`UD-Q4_K_M`: 23.66 GB, too much for a 24 GB card driving a Windows desktop, by the plan),
  its residual is
  4 streams wide, which widens the activations and saved states, and its engram table would take
  another 11.5 GB of the card. So the table goes to system RAM, and the next smaller quant keeps a
  long context on the card.
- **First start** converts the download once (about 82 s for `UD-IQ3_XXS` on an RTX 3090 machine)
  into a ~28.7 GB `.ninferno` file, table included, and reuses it afterwards (`--with-drafters`
  would convert it a second time, to build the DFlash2 drafter in). `ninferno-serve` keeps
  the download in the Hugging Face cache, so the disk holds both (about 58 GB for `UD-IQ3_XXS`); the
  [local page](docs/ui.md) deletes the download once the converted model has started, unless it runs
  with `--keep-originals`. To free that space after a command-line start:
  [disk space](docs/serving.md#disk-space).
- **System RAM: 32 GB recommended.** The table lives in pinned system memory, which the GPU reads
  over PCIe (`--host-table auto`, the default; `host` or `device` forces it): GPU memory goes to
  the KV instead. That is 11.5 GB (up to
  `UD-Q4_K_XL`) that cannot be
  swapped out. The prompt cache's host tier (`--host-kv-mib`, 8 GiB by default) then takes at most
  half of what is left to pin, after a reserve of max(4 GiB, an eighth of the RAM) for the system,
  so it shrinks by itself on a smaller machine. By that arithmetic 24 GB can still start, with a
  small prompt cache; 16 GB is too little to pin it (the table alone, 11.52 GB = 10.7 GiB, would
  pin two thirds of 16 GiB): there `auto` reads it from the disk instead, keeping 3 % of its rows
  in RAM. Nothing checks the RAM for the table before the download: it is pinned when
  the model loads, after the download and the conversion. A start that cannot pin the table
  (available memory minus max(4 GiB, RAM/8), at most 3/5 of RAM) refuses with the numbers and what
  to do: a smaller quant, freeing memory, or `--host-table disk`, which reads the table's rows
  from the model's file a call at a time through a small RAM cache, a few percent slower
  ([#1373](https://github.com/Brontir/NInferno/issues/1373)).
  The GGUF quants from `UD-Q6_K` on and NInferno's own
  conversions of the FP8 checkpoint keep a 21.8 GB table: 48 GB of RAM or more
  ([weight conversion](docs/weight-conversion.md)).
  A start from the official `Qwen/Qwen4-35B-A3B-FP8` checkpoint converts it and answers since
  0.1.0-beta.3 ([#1391](https://github.com/Brontir/NInferno/issues/1391),
  [#1392](https://github.com/Brontir/NInferno/pull/1392)); its speed and quality are not measured
  yet, so the GGUF quants above remain the measured choice.
- **Speculation:** leave it at the default, `--spec auto`. It runs the model's own MTP block with the
  ranked draft head, from pairs measured for both file versions: `UD-IQ3_XXS` on the RTX 3090, 4090
  and 5090, and, for the new files, `UD-IQ2_XXS` on the RTX 4070 Ti SUPER and 5070 Ti. Other quants
  and GPUs take the nearest measured pair, priced for the card. On the new files it drafts 3 tokens
  a round; on the old files, 2. With several requests at once
  the start lowers the depth by the card's round costs. MTP is inside the model, so
  `--with-drafters` is not needed: it would only add the DFlash2 drafter (a 0.79 GB download), which
  `auto` does not choose for Qwen4 in this release (it loses on chat prompts,
  [#1367](https://github.com/Brontir/NInferno/issues/1367);
  [separate drafters](docs/serving.md#separate-drafters)).
- **Precision** (measured on the 2026-12-04 files; the re-upload did not change these bytes): against llama.cpp on the same `UD-IQ3_XXS` file the KL divergence is 0.012 with the
  default int8 KV cache and 0.0123 with `--kv-dtype bf16`, fast or exact activations alike. So
  `--kv-dtype bf16` and `--activations exact` buy no measurable accuracy here; `exact` is for
  output that does not change with the load. The quant you pick matters more.

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS                      # one user, 24 GB card
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --max-concurrency 8  # a server for several
```

**Context per user.** The 8 requests of the second line share one KV pool. On a 24 GB RTX 4090
under Linux with no display attached, the plan holds 480,768 tokens (int8 KV, the engram table in
system RAM): one request may grow to all of it, and 8 long ones get about 60K each. With 1 request
the plan holds 547,456 tokens; the model's own limit is 1,048,576. So 128K fits on a 24 GB card at
the default KV, and `--max-context` is not needed; give one only to cap every request. When the pool
runs short, the request admitted last pauses and resumes from its text later; its stream does not
break. On Windows with the card driving the display, the [desktop reserve](docs/serving.md#memory-context-and-concurrency)
brings the 8-request pool to 115,072 tokens (about 14K each when all 8 are long). A 16 GB RTX
5070 Ti driving a Windows desktop keeps 18,624 tokens with `UD-IQ2_XXS` at one request by the plan
(298,496 without the reserve). These are the plan's estimates; the start decides and logs the
context it got (`plan | ...`). Check your own
card without loading anything: add `--plan --no-load` (and `--plan-device "RTX 4090"` for another
card, [names](docs/serving.md#start-the-server)).

Measured on short chats, tok/s over all requests, at the `mtp ×3` setting `auto` runs on the
2026-12-07 files (plain decoding in brackets); `UD-IQ3_XXS` on the 24-32 GB cards, `UD-IQ2_XXS` on
the 16 GB cards, and `UD-Q4_K_M` (the 32 GB pick) on the RTX 5090 and 3090. Each number links its run
page, and the table is generated from the same data:

<!-- perf-qwen4:begin -->
| GPU | Quant | 1 request | 4 requests | 8 requests |
|---|---|---:|---:|---:|
| RTX 5090 | `UD-Q4_K_M` | [505](docs/performance/runs/rtx5090/qwen4-35b-a3b.md) (315) | [992](docs/performance/runs/rtx5090/qwen4-35b-a3b.md) (808) | [1,235](docs/performance/runs/rtx5090/qwen4-35b-a3b.md) (1,052) |
| RTX 5090 | `UD-IQ3_XXS` | [535](docs/performance/runs/rtx5090/qwen4-35b-a3b.md) (334) | [1,039](docs/performance/runs/rtx5090/qwen4-35b-a3b.md) (868) | [1,328](docs/performance/runs/rtx5090/qwen4-35b-a3b.md) (1,102) |
| RTX 4090 | `UD-IQ3_XXS` | [377](docs/performance/runs/rtx4090/qwen4-35b-a3b.md) (218) | [775](docs/performance/runs/rtx4090/qwen4-35b-a3b.md) (588) | [992](docs/performance/runs/rtx4090/qwen4-35b-a3b.md) (763) |
| RTX 3090 | `UD-IQ3_XXS` | [279](docs/performance/runs/rtx3090/qwen4-35b-a3b.md) (177) | [528](docs/performance/runs/rtx3090/qwen4-35b-a3b.md) (425) | [646](docs/performance/runs/rtx3090/qwen4-35b-a3b.md) (516) |
| RTX 3090 | `UD-Q4_K_M` | [273](docs/performance/runs/rtx3090/qwen4-35b-a3b.md) (167) | [503](docs/performance/runs/rtx3090/qwen4-35b-a3b.md) (417) | 511³ |
| RTX 5070 Ti (16 GB) | `UD-IQ2_XXS` | [376](docs/performance/runs/rtx5070ti/qwen4-35b-a3b.md) (243) | [614](docs/performance/runs/rtx5070ti/qwen4-35b-a3b.md) (578) | [782](docs/performance/runs/rtx5070ti/qwen4-35b-a3b.md) (698) |
| RTX 4070 Ti SUPER (16 GB) | `UD-IQ2_XXS` | [308](docs/performance/runs/rtx4070tisuper/qwen4-35b-a3b.md) (190) | [585](docs/performance/runs/rtx4070tisuper/qwen4-35b-a3b.md) (466) | [714](docs/performance/runs/rtx4070tisuper/qwen4-35b-a3b.md) (591) |
<!-- perf-qwen4:end -->

³ At 8 requests `auto` decodes plain on the RTX 3090 with `UD-Q4_K_M` (the pool rule,
[#1389](https://github.com/Brontir/NInferno/issues/1389)): no `mtp ×3` row was measured there, so
the number is plain decoding.

For comparison, llama.cpp on the RTX 3090 with the same `UD-IQ3_XXS` file: 129 tok/s plain, 92-172
with MTP.

### Inkling-2-Mini

Thinking Machines' looped MoE, text only: 26.4B parameters, 3.4B active, and the middle 12 of its
24 layers run three times, so a token takes 48 layer visits. Pick the file by your card's memory
from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) and pass it
with `--quant`. Each line was started for real on the card named (master 0f2804439, Linux, no display attached, no
`--max-context`). The context is what that start logged (`context | ...`):

| GPU memory | Command | Download | Context per request at the start |
|---|---|---|---|
| 11-12 GB | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ2_XXS` | 8.49 GB | 57,536 (RTX 2080 Ti 11 GB), 77,888 (RTX 4070 Ti 12 GB), 92,672 (RTX 3060 12 GB) |
| 16 GB | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-IQ3_XXS` | 11.66 GB | 105,536 (RTX 5070 Ti), 110,208 (RTX 4060 Ti and RTX 4070 Ti SUPER) |
| 24 GB | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M` | 16.61 GB | 177,472 (RTX 4090), 230,144 (RTX 3090) |
| 32 GB | `ninferno-serve unsloth/Inkling-2-Mini-GGUF --quant UD-Q4_K_M` | 16.61 GB | 460,352 (RTX 5090), 502,016 (Quadro GV100) |

- **Speculation: none yet, so it decodes plain.** `--spec auto` finds no drafter for Inkling 2 and
  runs every token through the full model; `--with-drafters` adds nothing. Two drafters are
  published but not read yet: the checkpoint's own block drafter (`mtp.safetensors`, which unsloth
  ships as `dspark-Inkling-2-Mini-*.gguf`) and `incoai/Inkling-2-Mini-DFlash2`
  ([#1421](https://github.com/Brontir/NInferno/issues/1421)).
- **KV cache: BF16 only.** The context per gigabyte is about half of what other families get with
  FP8 or int8 KV.
- **Quality:** the start's own estimates of the KL divergence against the full model are 0.023 for
  `UD-Q4_K_M`, 0.115 for `UD-IQ3_XXS` and 0.55 for `UD-IQ2_XXS`. These are estimates, not
  measurements, but `UD-IQ2_XXS` is a large step down: use it only where nothing larger fits.
- **Disk:** the first start converts the download once (seconds) into a `.ninferno` file of about
  its size; the cache keeps both, so about 17, 23 or 33 GB.
- **System RAM:** no weights live in system memory; the server takes about 4 GB, and the prompt
  cache pins up to 16.5 GiB more (saved states and KV, less on a smaller machine; `--host-kv-mib`
  sets the KV part).
- **Volta:** on the Quadro GV100 it is far slower than on the other cards (24 tok/s one stream,
  [#1440](https://github.com/Brontir/NInferno/issues/1440)).
- **Limits:** text only (the vision tower is not read), no speculation, BF16 KV.

Measured at master 0f2804439, `--max-context 32768`, `--spec auto` (plain for this model): short chats in
tok/s over all requests, and decode after a ~22K-token prompt:

| GPU | Quant | 1 request | 8 requests | Decode after 22K |
|---|---|---:|---:|---:|
| RTX 5090 | `UD-Q4_K_M` | 143 | 473 | 102 |
| RTX 4090 | `UD-Q4_K_M` | 110 | 336 | 86.9 |
| RTX 3090 | `UD-Q4_K_M` | 88.6 | 252 | 70.3 |
| RTX 5070 Ti (16 GB) | `UD-IQ3_XXS` | 108 | 321 | 83.3 |
| RTX 4070 Ti SUPER (16 GB) | `UD-IQ3_XXS` | 92.6 | 286 | 74.9 |
| RTX 4060 Ti (16 GB) | `UD-IQ3_XXS` | 56.2 | 157 | 45.1 |
| RTX 4070 Ti (12 GB) | `UD-IQ2_XXS` | 87.8 | 239 | 70.8 |
| RTX 3060 (12 GB) | `UD-IQ2_XXS` | 49.8 | 117 | 37.5 |
| RTX 2080 Ti (11 GB) | `UD-IQ2_XXS` | 55.5 | 116⁴ | 46.4 |
| Quadro GV100 | `UD-Q4_K_M` | 24.3 | 50.3 | 23.0 |

⁴ 4 requests: 8 do not fit 11 GB at 32K context.

## Performance

<!-- perf:begin -->
Tokens per second, best settings: **one stream / all streams**, superscript = concurrent streams. Click a GPU, model or number for details ([all GPUs and models](docs/performance/README.md)).

| GPU | [Qwen4<br>35B-A3B](docs/performance/models/qwen4-35b-a3b.md "Qwen4 MoE, 35B total, 3B active") | [Qwen3.8<br>27B](docs/performance/models/qwen3.8-27b.md "Qwen3.5 dense, 27B") | [Qwen3.6<br>35B-A3B](docs/performance/models/qwen3.6-35b-a3b.md "Qwen3.5 MoE, 35B total, 3B active") | [Gemma 4<br>31B](docs/performance/models/gemma-4-31b-it.md "Gemma 4 dense, 31B") | [Gemma 4<br>26B-A4B](docs/performance/models/gemma-4-26b-a4b-it.md "Gemma 4 MoE, 26B total, 4B active") | [gpt-oss<br>20b](docs/performance/models/gpt-oss-20b.md "MoE decoder, 21B total, 3.6B active") | [Muse Glimmer<br>30B](docs/performance/models/muse-glimmer-30b.md "dense decoder, 30B") | [Nemotron 3.5<br>30B-A3B](docs/performance/models/nemotron-3.5-lightning-30b-a3b.md "Nemotron-H hybrid MoE, 30B total, 3B active") | [Inkling 2<br>Mini](docs/performance/models/inkling-2-mini.md "Inkling 2 looped MoE, 26.4B total, 3.4B active") |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [**RTX&nbsp;5090**](docs/performance/gpus/rtx5090.md "RTX 5090 32 GB (GB202, sm_120)") | [535](docs/performance/runs/rtx5090/qwen4-35b-a3b.md "one stream: 535 tok/s, UD-IQ3_XXS, mtp ×3, measured 2026-12-08") / [1,328<sup>8</sup>](docs/performance/runs/rtx5090/qwen4-35b-a3b.md "all streams: 1,328 tok/s at 8 streams, UD-IQ3_XXS, mtp ×3, measured 2026-12-08") | [216](docs/performance/runs/rtx5090/qwen3.8-27b.md "one stream: 216 tok/s, UD-Q4_K_XL, dflash2 ×7, measured 2026-12-08") / [620<sup>8</sup>](docs/performance/runs/rtx5090/qwen3.8-27b.md "all streams: 620 tok/s at 8 streams, UD-Q4_K_XL, dflash2 ×7, measured 2026-12-08") | [685](docs/performance/runs/rtx5090/qwen3.6-35b-a3b.md "one stream: 685 tok/s, UD-Q4_K_M, dflash ×3, measured 2026-12-08") / [1,647<sup>8</sup>](docs/performance/runs/rtx5090/qwen3.6-35b-a3b.md "all streams: 1,647 tok/s at 8 streams, UD-Q4_K_M, dflash ×3, measured 2026-12-08") | [224](docs/performance/runs/rtx5090/gemma-4-31b-it.md "one stream: 224 tok/s, UD-Q4_K_XL, mtp ×5, measured 2026-12-08") / [683<sup>8</sup>](docs/performance/runs/rtx5090/gemma-4-31b-it.md "all streams: 683 tok/s at 8 streams, UD-Q4_K_XL, mtp ×5, measured 2026-12-08") | [608](docs/performance/runs/rtx5090/gemma-4-26b-a4b-it.md "one stream: 608 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-08") / [1,532<sup>8</sup>](docs/performance/runs/rtx5090/gemma-4-26b-a4b-it.md "all streams: 1,532 tok/s at 8 streams, UD-Q4_K_XL, mtp ×5, measured 2026-12-08") | [552](docs/performance/runs/rtx5090/gpt-oss-20b.md "one stream: 552 tok/s, gpt-oss-20b-GGUF, dflash ×5, measured 2026-12-08") / [1,587<sup>8</sup>](docs/performance/runs/rtx5090/gpt-oss-20b.md "all streams: 1,587 tok/s at 8 streams, gpt-oss-20b-GGUF, dflash ×5, measured 2026-12-08") | [215](docs/performance/runs/rtx5090/muse-glimmer-30b.md "one stream: 215 tok/s, UD-Q4_K_XL, dflash ×7, measured 2026-12-08") / [762<sup>8</sup>](docs/performance/runs/rtx5090/muse-glimmer-30b.md "all streams: 762 tok/s at 8 streams, UD-Q4_K_XL, dflash ×3, measured 2026-12-08") | [553](docs/performance/runs/rtx5090/nemotron-3.5-lightning-30b-a3b.md "one stream: 553 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-08") / [1,281<sup>8</sup>](docs/performance/runs/rtx5090/nemotron-3.5-lightning-30b-a3b.md "all streams: 1,281 tok/s at 8 streams, UD-Q4_K_XL, mtp ×3, measured 2026-12-08") | [143](docs/performance/runs/rtx5090/inkling-2-mini.md "one stream: 143 tok/s, UD-Q4_K_M, no speculation, measured 2026-12-08") / [468<sup>8</sup>](docs/performance/runs/rtx5090/inkling-2-mini.md "all streams: 468 tok/s at 8 streams, UD-Q4_K_M, no speculation, measured 2026-12-08") |
| [**RTX&nbsp;5070&nbsp;Ti**](docs/performance/gpus/rtx5070ti.md "RTX 5070 Ti 16 GB (GB203, sm_120)") | [376](docs/performance/runs/rtx5070ti/qwen4-35b-a3b.md "one stream: 376 tok/s, UD-IQ2_XXS, mtp ×3, measured 2026-12-08") / [782<sup>8</sup>](docs/performance/runs/rtx5070ti/qwen4-35b-a3b.md "all streams: 782 tok/s at 8 streams, UD-IQ2_XXS, mtp ×3, measured 2026-12-08") | [140](docs/performance/runs/rtx5070ti/qwen3.8-27b.md "one stream: 140 tok/s, UD-IQ3_XXS, mtp ×3, measured 2026-12-08") / [362<sup>8</sup>](docs/performance/runs/rtx5070ti/qwen3.8-27b.md "all streams: 362 tok/s at 8 streams, UD-IQ3_XXS, mtp ×3, measured 2026-12-08") | [450](docs/performance/runs/rtx5070ti/qwen3.6-35b-a3b.md "one stream: 450 tok/s, UD-IQ3_XXS, dflash ×3, measured 2026-12-08") / [942<sup>8</sup>](docs/performance/runs/rtx5070ti/qwen3.6-35b-a3b.md "all streams: 942 tok/s at 8 streams, UD-IQ3_XXS, dflash ×3, measured 2026-12-08") |  | [408](docs/performance/runs/rtx5070ti/gemma-4-26b-a4b-it.md "one stream: 408 tok/s, UD-IQ3_XXS, mtp ×3, measured 2026-12-08") / [935<sup>8</sup>](docs/performance/runs/rtx5070ti/gemma-4-26b-a4b-it.md "all streams: 935 tok/s at 8 streams, UD-IQ3_XXS, mtp ×3, measured 2026-12-08") | [288](docs/performance/runs/rtx5070ti/gpt-oss-20b.md "one stream: 288 tok/s, gpt-oss-20b-GGUF, dflash ×7, measured 2026-12-08") / [863<sup>8</sup>](docs/performance/runs/rtx5070ti/gpt-oss-20b.md "all streams: 863 tok/s at 8 streams, gpt-oss-20b-GGUF, dflash ×7, measured 2026-12-08") | [108](docs/performance/runs/rtx5070ti/muse-glimmer-30b.md "one stream: 108 tok/s, UD-IQ3_XXS, dflash ×3, measured 2026-12-08") / [270<sup>8</sup>](docs/performance/runs/rtx5070ti/muse-glimmer-30b.md "all streams: 270 tok/s at 8 streams, UD-IQ3_XXS, no speculation, measured 2026-12-08") |  | [108](docs/performance/runs/rtx5070ti/inkling-2-mini.md "one stream: 108 tok/s, UD-IQ3_XXS, no speculation, measured 2026-12-08") / [309<sup>8</sup>](docs/performance/runs/rtx5070ti/inkling-2-mini.md "all streams: 309 tok/s at 8 streams, UD-IQ3_XXS, no speculation, measured 2026-12-08") |
| [**RTX&nbsp;4090**](docs/performance/gpus/rtx4090.md "RTX 4090 24 GB (AD102, sm_89)") | [377](docs/performance/runs/rtx4090/qwen4-35b-a3b.md "one stream: 377 tok/s, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") / [992<sup>8</sup>](docs/performance/runs/rtx4090/qwen4-35b-a3b.md "all streams: 992 tok/s at 8 streams, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") | [121](docs/performance/runs/rtx4090/qwen3.8-27b.md "one stream: 121 tok/s, UD-Q4_K_XL, dflash2 ×7, --activations exact, measured 2026-12-07") / [413<sup>8</sup>](docs/performance/runs/rtx4090/qwen3.8-27b.md "all streams: 413 tok/s at 8 streams, UD-Q4_K_XL, mtp ×5, measured 2026-12-07") | [444](docs/performance/runs/rtx4090/qwen3.6-35b-a3b.md "one stream: 444 tok/s, UD-Q4_K_M, dflash ×7, measured 2026-12-07") / [1,154<sup>8</sup>](docs/performance/runs/rtx4090/qwen3.6-35b-a3b.md "all streams: 1,154 tok/s at 8 streams, UD-Q4_K_M, dflash ×3, measured 2026-12-07") | [132](docs/performance/runs/rtx4090/gemma-4-31b-it.md "one stream: 132 tok/s, UD-Q4_K_XL, mtp ×5, measured 2026-12-07") / [321<sup>4</sup>](docs/performance/runs/rtx4090/gemma-4-31b-it.md "all streams: 321 tok/s at 4 streams, UD-Q4_K_XL, mtp ×5, measured 2026-12-07") | [381](docs/performance/runs/rtx4090/gemma-4-26b-a4b-it.md "one stream: 381 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-07") / [1,050<sup>8</sup>](docs/performance/runs/rtx4090/gemma-4-26b-a4b-it.md "all streams: 1,050 tok/s at 8 streams, UD-Q4_K_XL, mtp ×5, measured 2026-12-07") | [277](docs/performance/runs/rtx4090/gpt-oss-20b.md "one stream: 277 tok/s, gpt-oss-20b, dflash ×7, measured 2026-12-07") / [838<sup>8</sup>](docs/performance/runs/rtx4090/gpt-oss-20b.md "all streams: 838 tok/s at 8 streams, gpt-oss-20b, dflash ×7, measured 2026-12-07") | [135](docs/performance/runs/rtx4090/muse-glimmer-30b.md "one stream: 135 tok/s, UD-Q4_K_XL, dflash ×7, measured 2026-12-07") / [490<sup>8</sup>](docs/performance/runs/rtx4090/muse-glimmer-30b.md "all streams: 490 tok/s at 8 streams, UD-Q4_K_XL, dflash ×3, measured 2026-12-07") | [395](docs/performance/runs/rtx4090/nemotron-3.5-lightning-30b-a3b.md "one stream: 395 tok/s, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") / [978<sup>8</sup>](docs/performance/runs/rtx4090/nemotron-3.5-lightning-30b-a3b.md "all streams: 978 tok/s at 8 streams, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") | [110](docs/performance/runs/rtx4090/inkling-2-mini.md "one stream: 110 tok/s, UD-Q4_K_M, no speculation, measured 2026-12-07") / [334<sup>8</sup>](docs/performance/runs/rtx4090/inkling-2-mini.md "all streams: 334 tok/s at 8 streams, UD-Q4_K_M, no speculation, measured 2026-12-07") |
| [**RTX&nbsp;4070&nbsp;Ti&nbsp;SUPER**](docs/performance/gpus/rtx4070tisuper.md "RTX 4070 Ti SUPER 16 GB (AD103, sm_89)") | [308](docs/performance/runs/rtx4070tisuper/qwen4-35b-a3b.md "one stream: 308 tok/s, UD-IQ2_XXS, mtp ×3, measured 2026-12-07") / [714<sup>8</sup>](docs/performance/runs/rtx4070tisuper/qwen4-35b-a3b.md "all streams: 714 tok/s at 8 streams, UD-IQ2_XXS, mtp ×3, measured 2026-12-07") | [109](docs/performance/runs/rtx4070tisuper/qwen3.8-27b.md "one stream: 109 tok/s, UD-IQ3_XXS, dflash2 ×7, measured 2026-12-07") / [304<sup>8</sup>](docs/performance/runs/rtx4070tisuper/qwen3.8-27b.md "all streams: 304 tok/s at 8 streams, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") | [343](docs/performance/runs/rtx4070tisuper/qwen3.6-35b-a3b.md "one stream: 343 tok/s, UD-IQ3_XXS, dflash ×3, measured 2026-12-07") / [840<sup>8</sup>](docs/performance/runs/rtx4070tisuper/qwen3.6-35b-a3b.md "all streams: 840 tok/s at 8 streams, UD-IQ3_XXS, dflash ×3, measured 2026-12-07") |  | [310](docs/performance/runs/rtx4070tisuper/gemma-4-26b-a4b-it.md "one stream: 310 tok/s, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") / [791<sup>8</sup>](docs/performance/runs/rtx4070tisuper/gemma-4-26b-a4b-it.md "all streams: 791 tok/s at 8 streams, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") | [226](docs/performance/runs/rtx4070tisuper/gpt-oss-20b.md "one stream: 226 tok/s, gpt-oss-20b-GGUF, dflash ×7, measured 2026-12-07") / [575<sup>8</sup>](docs/performance/runs/rtx4070tisuper/gpt-oss-20b.md "all streams: 575 tok/s at 8 streams, gpt-oss-20b-GGUF, dflash ×7, measured 2026-12-07") | [90.8](docs/performance/runs/rtx4070tisuper/muse-glimmer-30b.md "one stream: 90.8 tok/s, UD-IQ3_XXS, dflash ×3, measured 2026-12-07") / [225<sup>8</sup>](docs/performance/runs/rtx4070tisuper/muse-glimmer-30b.md "all streams: 225 tok/s at 8 streams, UD-IQ3_XXS, no speculation, measured 2026-12-07") |  | [92.7](docs/performance/runs/rtx4070tisuper/inkling-2-mini.md "one stream: 92.7 tok/s, UD-IQ3_XXS, no speculation, measured 2026-12-07") / [287<sup>8</sup>](docs/performance/runs/rtx4070tisuper/inkling-2-mini.md "all streams: 287 tok/s at 8 streams, UD-IQ3_XXS, no speculation, measured 2026-12-07") |
| [**RTX&nbsp;4070&nbsp;Ti**](docs/performance/gpus/rtx4070ti.md "RTX 4070 Ti 12 GB (AD104, sm_89)") |  | [114](docs/performance/runs/rtx4070ti/qwen3.8-27b.md "one stream: 114 tok/s, UD-IQ2_XXS, dflash2 ×7, measured 2026-12-07") / [246<sup>4</sup>](docs/performance/runs/rtx4070ti/qwen3.8-27b.md "all streams: 246 tok/s at 4 streams, UD-IQ2_XXS, dflash2 ×7, measured 2026-12-07") | [215](docs/performance/runs/rtx4070ti/qwen3.6-35b-a3b.md "one stream: 215 tok/s, UD-IQ2_XXS, no speculation, measured 2026-12-07") / [624<sup>8</sup>](docs/performance/runs/rtx4070ti/qwen3.6-35b-a3b.md "all streams: 624 tok/s at 8 streams, UD-IQ2_XXS, no speculation, measured 2026-12-07") |  | [287](docs/performance/runs/rtx4070ti/gemma-4-26b-a4b-it.md "one stream: 287 tok/s, UD-IQ2_XXS, mtp ×3, measured 2026-12-07") / [495<sup>8</sup>](docs/performance/runs/rtx4070ti/gemma-4-26b-a4b-it.md "all streams: 495 tok/s at 8 streams, UD-IQ2_XXS, no speculation, measured 2026-12-07") |  |  |  | [87.9](docs/performance/runs/rtx4070ti/inkling-2-mini.md "one stream: 87.9 tok/s, UD-IQ2_XXS, no speculation, measured 2026-12-07") / [250<sup>8</sup>](docs/performance/runs/rtx4070ti/inkling-2-mini.md "all streams: 250 tok/s at 8 streams, UD-IQ2_XXS, no speculation, measured 2026-12-07") |
| [**L4**](docs/performance/gpus/l4.md "L4 24 GB (AD104, sm_89)") |  | [35.0](docs/performance/runs/l4/qwen3.8-27b.md "one stream: 35.0 tok/s, UD-Q4_K_XL, dflash2 ×7, measured 2026-12-03") / [66.0<sup>8</sup>](docs/performance/runs/l4/qwen3.8-27b.md "all streams: 66.0 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-03") | [83.8](docs/performance/runs/l4/qwen3.6-35b-a3b.md "one stream: 83.8 tok/s, UD-Q4_K_M, no speculation, measured 2026-12-03") / [254<sup>8</sup>](docs/performance/runs/l4/qwen3.6-35b-a3b.md "all streams: 254 tok/s at 8 streams, UD-Q4_K_M, no speculation, measured 2026-12-03") | [35.2](docs/performance/runs/l4/gemma-4-31b-it.md "one stream: 35.2 tok/s, UD-Q4_K_XL, mtp ×5, measured 2026-12-03") / – | [109](docs/performance/runs/l4/gemma-4-26b-a4b-it.md "one stream: 109 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-03") / [215<sup>4</sup>](docs/performance/runs/l4/gemma-4-26b-a4b-it.md "all streams: 215 tok/s at 4 streams, UD-Q4_K_XL, mtp ×3, measured 2026-12-03") | [74.5](docs/performance/runs/l4/gpt-oss-20b.md "one stream: 74.5 tok/s, gpt-oss-20b, dflash ×7, measured 2026-12-03") / [168<sup>8</sup>](docs/performance/runs/l4/gpt-oss-20b.md "all streams: 168 tok/s at 8 streams, gpt-oss-20b, no speculation, measured 2026-12-03") | [26.8](docs/performance/runs/l4/muse-glimmer-30b.md "one stream: 26.8 tok/s, UD-Q4_K_XL, dflash ×7, measured 2026-12-03") / [83.0<sup>8</sup>](docs/performance/runs/l4/muse-glimmer-30b.md "all streams: 83.0 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-03") | [82.3](docs/performance/runs/l4/nemotron-3.5-lightning-30b-a3b.md "one stream: 82.3 tok/s, UD-IQ3_XXS, no speculation, measured 2026-12-03") / [202<sup>8</sup>](docs/performance/runs/l4/nemotron-3.5-lightning-30b-a3b.md "all streams: 202 tok/s at 8 streams, UD-IQ3_XXS, no speculation, measured 2026-12-03") |  |
| [**RTX&nbsp;4060&nbsp;Ti**](docs/performance/gpus/rtx4060ti.md "RTX 4060 Ti 16 GB (AD106, sm_89)") | [159](docs/performance/runs/rtx4060ti/qwen4-35b-a3b.md "one stream: 159 tok/s, UD-IQ2_XXS, mtp ×2, measured 2026-12-07") / [392<sup>8</sup>](docs/performance/runs/rtx4060ti/qwen4-35b-a3b.md "all streams: 392 tok/s at 8 streams, UD-IQ2_XXS, mtp ×2, measured 2026-12-07") | [57.5](docs/performance/runs/rtx4060ti/qwen3.8-27b.md "one stream: 57.5 tok/s, UD-IQ3_XXS, dflash2 ×7, measured 2026-12-03") / [117<sup>8</sup>](docs/performance/runs/rtx4060ti/qwen3.8-27b.md "all streams: 117 tok/s at 8 streams, UD-IQ3_XXS, no speculation, measured 2026-12-02") | [177](docs/performance/runs/rtx4060ti/qwen3.6-35b-a3b.md "one stream: 177 tok/s, UD-IQ3_XXS, dflash ×7, measured 2026-12-03") / [361<sup>8</sup>](docs/performance/runs/rtx4060ti/qwen3.6-35b-a3b.md "all streams: 361 tok/s at 8 streams, UD-IQ3_XXS, no speculation, measured 2026-12-02") |  | [139](docs/performance/runs/rtx4060ti/gemma-4-26b-a4b-it.md "one stream: 139 tok/s, UD-IQ3_XXS, mtp ×5, measured 2026-12-03") / [315<sup>4</sup>](docs/performance/runs/rtx4060ti/gemma-4-26b-a4b-it.md "all streams: 315 tok/s at 4 streams, UD-IQ3_XXS, mtp ×3, measured 2026-12-03") | [107](docs/performance/runs/rtx4060ti/gpt-oss-20b.md "one stream: 107 tok/s, gpt-oss-20b-GGUF, dflash ×7, measured 2026-12-03") / [264<sup>8</sup>](docs/performance/runs/rtx4060ti/gpt-oss-20b.md "all streams: 264 tok/s at 8 streams, gpt-oss-20b, dflash ×7, measured 2026-12-02") | [45.8](docs/performance/runs/rtx4060ti/muse-glimmer-30b.md "one stream: 45.8 tok/s, UD-IQ3_XXS, dflash ×7, measured 2026-12-02") / [117<sup>8</sup>](docs/performance/runs/rtx4060ti/muse-glimmer-30b.md "all streams: 117 tok/s at 8 streams, UD-IQ3_XXS, no speculation, measured 2026-12-07") |  | [56.2](docs/performance/runs/rtx4060ti/inkling-2-mini.md "one stream: 56.2 tok/s, UD-IQ3_XXS, no speculation, measured 2026-12-07") / [157<sup>8</sup>](docs/performance/runs/rtx4060ti/inkling-2-mini.md "all streams: 157 tok/s at 8 streams, UD-IQ3_XXS, no speculation, measured 2026-12-07") |
| [**RTX&nbsp;3090**](docs/performance/gpus/rtx3090.md "RTX 3090 24 GB (GA102, sm_86)") | [279](docs/performance/runs/rtx3090/qwen4-35b-a3b.md "one stream: 279 tok/s, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") / [646<sup>8</sup>](docs/performance/runs/rtx3090/qwen4-35b-a3b.md "all streams: 646 tok/s at 8 streams, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") | [105](docs/performance/runs/rtx3090/qwen3.8-27b.md "one stream: 105 tok/s, UD-Q4_K_XL, dflash2 ×7, measured 2026-12-07") / [307<sup>8</sup>](docs/performance/runs/rtx3090/qwen3.8-27b.md "all streams: 307 tok/s at 8 streams, UD-Q4_K_XL, mtp ×3, measured 2026-12-07") | [349](docs/performance/runs/rtx3090/qwen3.6-35b-a3b.md "one stream: 349 tok/s, UD-Q4_K_M, dflash ×3, measured 2026-12-07") / [767<sup>8</sup>](docs/performance/runs/rtx3090/qwen3.6-35b-a3b.md "all streams: 767 tok/s at 8 streams, UD-Q4_K_M, dflash ×3, measured 2026-12-07") | [106](docs/performance/runs/rtx3090/gemma-4-31b-it.md "one stream: 106 tok/s, UD-Q4_K_XL, mtp ×6, measured 2026-12-07") / – | [312](docs/performance/runs/rtx3090/gemma-4-26b-a4b-it.md "one stream: 312 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-07") / [675<sup>8</sup>](docs/performance/runs/rtx3090/gemma-4-26b-a4b-it.md "all streams: 675 tok/s at 8 streams, UD-Q4_K_XL, mtp ×3, measured 2026-12-07") | [238](docs/performance/runs/rtx3090/gpt-oss-20b.md "one stream: 238 tok/s, gpt-oss-20b-GGUF, no speculation, measured 2026-12-07") / [560<sup>8</sup>](docs/performance/runs/rtx3090/gpt-oss-20b.md "all streams: 560 tok/s at 8 streams, gpt-oss-20b-GGUF, dflash ×5, measured 2026-12-07") | [94.5](docs/performance/runs/rtx3090/muse-glimmer-30b.md "one stream: 94.5 tok/s, UD-Q4_K_XL, dflash ×7, measured 2026-12-07") / [335<sup>8</sup>](docs/performance/runs/rtx3090/muse-glimmer-30b.md "all streams: 335 tok/s at 8 streams, UD-Q4_K_XL, dflash ×3, measured 2026-12-07") | [310](docs/performance/runs/rtx3090/nemotron-3.5-lightning-30b-a3b.md "one stream: 310 tok/s, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") / [681<sup>8</sup>](docs/performance/runs/rtx3090/nemotron-3.5-lightning-30b-a3b.md "all streams: 681 tok/s at 8 streams, UD-IQ3_XXS, mtp ×3, measured 2026-12-07") | [88.4](docs/performance/runs/rtx3090/inkling-2-mini.md "one stream: 88.4 tok/s, UD-Q4_K_M, no speculation, measured 2026-12-07") / [249<sup>8</sup>](docs/performance/runs/rtx3090/inkling-2-mini.md "all streams: 249 tok/s at 8 streams, UD-Q4_K_M, no speculation, measured 2026-12-07") |
| [**RTX&nbsp;3060**](docs/performance/gpus/rtx3060.md "RTX 3060 12 GB (GA106, sm_86)") |  | [61.5](docs/performance/runs/rtx3060/qwen3.8-27b.md "one stream: 61.5 tok/s, UD-IQ2_XXS, dflash2 ×3, measured 2026-12-07") / [103<sup>8</sup>](docs/performance/runs/rtx3060/qwen3.8-27b.md "all streams: 103 tok/s at 8 streams, UD-IQ2_XXS, no speculation, measured 2026-12-07") | [160](docs/performance/runs/rtx3060/qwen3.6-35b-a3b.md "one stream: 160 tok/s, UD-IQ2_XXS, dflash ×3, measured 2026-12-07") / [280<sup>8</sup>](docs/performance/runs/rtx3060/qwen3.6-35b-a3b.md "all streams: 280 tok/s at 8 streams, UD-IQ2_XXS, no speculation, measured 2026-12-07") |  | [133](docs/performance/runs/rtx3060/gemma-4-26b-a4b-it.md "one stream: 133 tok/s, UD-IQ2_XXS, mtp ×5, measured 2026-12-07") / [231<sup>4</sup>](docs/performance/runs/rtx3060/gemma-4-26b-a4b-it.md "all streams: 231 tok/s at 4 streams, UD-IQ2_XXS, mtp ×5, measured 2026-12-07") |  |  |  | [49.7](docs/performance/runs/rtx3060/inkling-2-mini.md "one stream: 49.7 tok/s, UD-IQ2_XXS, no speculation, measured 2026-12-07") / [113<sup>8</sup>](docs/performance/runs/rtx3060/inkling-2-mini.md "all streams: 113 tok/s at 8 streams, UD-IQ2_XXS, no speculation, measured 2026-12-07") |
| [**A10**](docs/performance/gpus/a10.md "A10 24 GB (GA102, sm_86)") |  | [49.8](docs/performance/runs/a10/qwen3.8-27b.md "one stream: 49.8 tok/s, UD-Q4_K_XL, mtp ×7, measured 2026-12-03") / [107<sup>8</sup>](docs/performance/runs/a10/qwen3.8-27b.md "all streams: 107 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-03") | [134](docs/performance/runs/a10/qwen3.6-35b-a3b.md "one stream: 134 tok/s, UD-Q4_K_M, no speculation, measured 2026-12-03") / [382<sup>8</sup>](docs/performance/runs/a10/qwen3.6-35b-a3b.md "all streams: 382 tok/s at 8 streams, UD-Q4_K_M, no speculation, measured 2026-12-03") | [59.1](docs/performance/runs/a10/gemma-4-31b-it.md "one stream: 59.1 tok/s, UD-Q4_K_XL, mtp ×5, measured 2026-12-03") / – | [182](docs/performance/runs/a10/gemma-4-26b-a4b-it.md "one stream: 182 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-03") / [333<sup>4</sup>](docs/performance/runs/a10/gemma-4-26b-a4b-it.md "all streams: 333 tok/s at 4 streams, UD-Q4_K_XL, mtp ×3, measured 2026-12-03") | [120](docs/performance/runs/a10/gpt-oss-20b.md "one stream: 120 tok/s, gpt-oss-20b, dflash ×7, measured 2026-12-03") / [271<sup>8</sup>](docs/performance/runs/a10/gpt-oss-20b.md "all streams: 271 tok/s at 8 streams, gpt-oss-20b, no speculation, measured 2026-12-03") | [51.0](docs/performance/runs/a10/muse-glimmer-30b.md "one stream: 51.0 tok/s, UD-Q4_K_XL, dflash ×7, measured 2026-12-03") / [136<sup>8</sup>](docs/performance/runs/a10/muse-glimmer-30b.md "all streams: 136 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-03") | [139](docs/performance/runs/a10/nemotron-3.5-lightning-30b-a3b.md "one stream: 139 tok/s, UD-IQ3_XXS, no speculation, measured 2026-12-03") / [330<sup>8</sup>](docs/performance/runs/a10/nemotron-3.5-lightning-30b-a3b.md "all streams: 330 tok/s at 8 streams, UD-IQ3_XXS, no speculation, measured 2026-12-03") |  |
| [**A100**](docs/performance/gpus/a100-40gb.md "A100 40 GB (GA100, sm_80)") |  | [87.8](docs/performance/runs/a100-40gb/qwen3.8-27b.md "one stream: 87.8 tok/s, UD-Q4_K_XL, dflash2 ×7, measured 2026-10-19") / [211<sup>8</sup>](docs/performance/runs/a100-40gb/qwen3.8-27b.md "all streams: 211 tok/s at 8 streams, UD-Q4_K_XL, dflash2 ×7, measured 2026-10-19") | [298](docs/performance/runs/a100-40gb/qwen3.6-35b-a3b.md "one stream: 298 tok/s, UD-Q4_K_M, dflash ×7, measured 2026-10-20") / [773<sup>8</sup>](docs/performance/runs/a100-40gb/qwen3.6-35b-a3b.md "all streams: 773 tok/s at 8 streams, UD-Q4_K_M, dflash ×7, measured 2026-10-20") | [106](docs/performance/runs/a100-40gb/gemma-4-31b-it.md "one stream: 106 tok/s, UD-Q4_K_XL, mtp ×6, measured 2026-10-20") / [247<sup>8</sup>](docs/performance/runs/a100-40gb/gemma-4-31b-it.md "all streams: 247 tok/s at 8 streams, UD-Q4_K_XL, mtp ×6, measured 2026-10-20") | [268](docs/performance/runs/a100-40gb/gemma-4-26b-a4b-it.md "one stream: 268 tok/s, UD-Q4_K_XL, mtp ×6, measured 2026-10-20") / [683<sup>8</sup>](docs/performance/runs/a100-40gb/gemma-4-26b-a4b-it.md "all streams: 683 tok/s at 8 streams, UD-Q4_K_XL, mtp ×6, measured 2026-10-20") | [225](docs/performance/runs/a100-40gb/gpt-oss-20b.md "one stream: 225 tok/s, gpt-oss-20b, dflash ×7, measured 2026-10-20") / [627<sup>8</sup>](docs/performance/runs/a100-40gb/gpt-oss-20b.md "all streams: 627 tok/s at 8 streams, gpt-oss-20b, dflash ×7, measured 2026-10-20") | [93.0](docs/performance/runs/a100-40gb/muse-glimmer-30b.md "one stream: 93.0 tok/s, UD-Q4_K_XL, dflash ×7, measured 2026-10-20") / [244<sup>8</sup>](docs/performance/runs/a100-40gb/muse-glimmer-30b.md "all streams: 244 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-10-20") | [270](docs/performance/runs/a100-40gb/nemotron-3.5-lightning-30b-a3b.md "one stream: 270 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-10-21") / [612<sup>8</sup>](docs/performance/runs/a100-40gb/nemotron-3.5-lightning-30b-a3b.md "all streams: 612 tok/s at 8 streams, UD-Q4_K_XL, mtp ×3, measured 2026-10-21") |  |
| [**RTX&nbsp;2080&nbsp;Ti**](docs/performance/gpus/rtx2080ti.md "RTX 2080 Ti 11 GB (TU102, sm_75)") |  | [62.3](docs/performance/runs/rtx2080ti/qwen3.8-27b.md "one stream: 62.3 tok/s, UD-IQ2_XXS, dflash2 ×7, measured 2026-12-07") / [137<sup>8</sup>](docs/performance/runs/rtx2080ti/qwen3.8-27b.md "all streams: 137 tok/s at 8 streams, UD-IQ2_XXS, no speculation, measured 2026-12-07") | [158](docs/performance/runs/rtx2080ti/qwen3.6-35b-a3b.md "one stream: 158 tok/s, UD-IQ2_XXS, no speculation, measured 2026-12-07") / – |  | [127](docs/performance/runs/rtx2080ti/gemma-4-26b-a4b-it.md "one stream: 127 tok/s, UD-IQ2_XXS, no speculation, measured 2026-12-08") / – |  |  |  | [56.2](docs/performance/runs/rtx2080ti/inkling-2-mini.md "one stream: 56.2 tok/s, UD-IQ2_XXS, no speculation, measured 2026-12-07") / [116<sup>4</sup>](docs/performance/runs/rtx2080ti/inkling-2-mini.md "all streams: 116 tok/s at 4 streams, UD-IQ2_XXS, no speculation, measured 2026-12-07") |
| [**Tesla&nbsp;V100**](docs/performance/gpus/v100-32gb.md "Tesla V100 32 GB (GV100, sm_70)") |  | [61.7](docs/performance/runs/v100-32gb/qwen3.8-27b.md "one stream: 61.7 tok/s, UD-Q4_K_XL, mtp ×5, measured 2026-12-05") / [122<sup>8</sup>](docs/performance/runs/v100-32gb/qwen3.8-27b.md "all streams: 122 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-05") | [137](docs/performance/runs/v100-32gb/qwen3.6-35b-a3b.md "one stream: 137 tok/s, UD-Q4_K_M, dflash ×7, measured 2026-12-05") / [340<sup>8</sup>](docs/performance/runs/v100-32gb/qwen3.6-35b-a3b.md "all streams: 340 tok/s at 8 streams, UD-Q4_K_M, no speculation, measured 2026-12-05") | [73.2](docs/performance/runs/v100-32gb/gemma-4-31b-it.md "one stream: 73.2 tok/s, UD-Q4_K_XL, mtp ×5, measured 2026-12-05") / [118<sup>8</sup>](docs/performance/runs/v100-32gb/gemma-4-31b-it.md "all streams: 118 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-05") | [196](docs/performance/runs/v100-32gb/gemma-4-26b-a4b-it.md "one stream: 196 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-05") / [308<sup>4</sup>](docs/performance/runs/v100-32gb/gemma-4-26b-a4b-it.md "all streams: 308 tok/s at 4 streams, UD-Q4_K_XL, mtp ×3, measured 2026-12-05") | [145](docs/performance/runs/v100-32gb/gpt-oss-20b.md "one stream: 145 tok/s, gpt-oss-20b, no speculation, measured 2026-12-05") / [278<sup>8</sup>](docs/performance/runs/v100-32gb/gpt-oss-20b.md "all streams: 278 tok/s at 8 streams, gpt-oss-20b, dflash ×7, measured 2026-12-05") | [71.7](docs/performance/runs/v100-32gb/muse-glimmer-30b.md "one stream: 71.7 tok/s, UD-Q4_K_XL, dflash ×3, measured 2026-12-05") / [179<sup>8</sup>](docs/performance/runs/v100-32gb/muse-glimmer-30b.md "all streams: 179 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-05") | [168](docs/performance/runs/v100-32gb/nemotron-3.5-lightning-30b-a3b.md "one stream: 168 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-05") / [329<sup>8</sup>](docs/performance/runs/v100-32gb/nemotron-3.5-lightning-30b-a3b.md "all streams: 329 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-05") |  |
| [**Quadro&nbsp;GV100**](docs/performance/gpus/quadro-gv100.md "Quadro GV100 32 GB (GV100, sm_70)") | [113](docs/performance/runs/quadro-gv100/qwen4-35b-a3b.md "one stream: 113 tok/s, UD-Q4_K_M, mtp ×2, measured 2026-12-07") / [224<sup>8</sup>](docs/performance/runs/quadro-gv100/qwen4-35b-a3b.md "all streams: 224 tok/s at 8 streams, UD-Q4_K_M, mtp ×2, measured 2026-12-07") | [54.5](docs/performance/runs/quadro-gv100/qwen3.8-27b.md "one stream: 54.5 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-07") / [107<sup>8</sup>](docs/performance/runs/quadro-gv100/qwen3.8-27b.md "all streams: 107 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-07") | [135](docs/performance/runs/quadro-gv100/qwen3.6-35b-a3b.md "one stream: 135 tok/s, UD-Q4_K_M, dflash ×3, measured 2026-12-07") / [300<sup>8</sup>](docs/performance/runs/quadro-gv100/qwen3.6-35b-a3b.md "all streams: 300 tok/s at 8 streams, UD-Q4_K_M, dflash ×3, measured 2026-12-07") | [63.5](docs/performance/runs/quadro-gv100/gemma-4-31b-it.md "one stream: 63.5 tok/s, UD-Q4_K_XL, mtp ×5, measured 2026-12-07") / [123<sup>8</sup>](docs/performance/runs/quadro-gv100/gemma-4-31b-it.md "all streams: 123 tok/s at 8 streams, UD-Q4_K_XL, mtp ×5, measured 2026-12-08") | [169](docs/performance/runs/quadro-gv100/gemma-4-26b-a4b-it.md "one stream: 169 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-07") / [302<sup>8</sup>](docs/performance/runs/quadro-gv100/gemma-4-26b-a4b-it.md "all streams: 302 tok/s at 8 streams, UD-Q4_K_XL, mtp ×3, measured 2026-12-07") | [120](docs/performance/runs/quadro-gv100/gpt-oss-20b.md "one stream: 120 tok/s, gpt-oss-20b-GGUF, dflash ×5, measured 2026-12-07") / [275<sup>8</sup>](docs/performance/runs/quadro-gv100/gpt-oss-20b.md "all streams: 275 tok/s at 8 streams, gpt-oss-20b-GGUF, dflash ×5, measured 2026-12-07") | [57.7](docs/performance/runs/quadro-gv100/muse-glimmer-30b.md "one stream: 57.7 tok/s, UD-Q4_K_XL, dflash ×3, measured 2026-12-07") / [152<sup>8</sup>](docs/performance/runs/quadro-gv100/muse-glimmer-30b.md "all streams: 152 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-07") | [146](docs/performance/runs/quadro-gv100/nemotron-3.5-lightning-30b-a3b.md "one stream: 146 tok/s, UD-Q4_K_XL, mtp ×3, measured 2026-12-07") / [287<sup>8</sup>](docs/performance/runs/quadro-gv100/nemotron-3.5-lightning-30b-a3b.md "all streams: 287 tok/s at 8 streams, UD-Q4_K_XL, no speculation, measured 2026-12-07") | [24.3](docs/performance/runs/quadro-gv100/inkling-2-mini.md "one stream: 24.3 tok/s, UD-Q4_K_M, no speculation, measured 2026-12-07") / [50.1<sup>8</sup>](docs/performance/runs/quadro-gv100/inkling-2-mini.md "all streams: 50.1 tok/s at 8 streams, UD-Q4_K_M, no speculation, measured 2026-12-07") |

<sub>Measured 2026-10-19 – 2026-12-08 · NInferno 0.1.0, 0.1.0-beta.1, 0.1.0-beta.2, 0.1.0-beta.3, 0f2804439, d0846d74f · [methodology](docs/performance/methodology.md)</sub>
<!-- perf:end -->

## Quick start

### 1. Install

One release for every NVIDIA GPU from the RTX 20 series and V100 on, home, workstation and datacenter
cards alike, several of them in one machine too; no compiler needed. It wants NVIDIA driver 580 or
newer (570 for a V100).

**Windows:** download `NInferno-Setup.exe` from the newest
[release](https://github.com/Brontir/NInferno/releases) and run it. It needs no administrator rights, installs the native engine, and adds NInferno to the Start
menu. You need no WSL for it. A newer release shows a notification and an **Update** button on the page; one click
installs it. [Windows](docs/windows.md) has the details.

**Linux:** x86-64 with glibc 2.39 or newer (Ubuntu 24.04, Debian 13, Fedora 40 and
later); the installer refuses an older one. The same installer also runs inside a WSL 2
distribution of your own (Ubuntu 24.04 or newer), if you want the Linux commands on Windows; most
Windows users want `NInferno-Setup.exe` instead ([native engine or WSL 2](docs/windows.md#native-engine-or-wsl-2)).
It needs `openssl`, and `curl` for its downloads
(Ubuntu and Debian: `sudo apt install curl openssl`; an offline install with `NINFERNO_MANIFEST` and
`NINFERNO_ARCHIVE` downloads nothing).

```bash
curl -fsSL https://ninferno.brontir.com/releases/latest/download/install.sh | sh
```

The installer checks your GPUs, then installs only what the release manifest names, and only with a
valid signature of the release key it carries ([how releases are signed](tools/release/server/README.md#signing)).
The one-liner takes the newest release's own `install.sh` from the release server (the file its
signed manifest lists with its SHA-256), not the development branch's copy.
To read it before running it, download it from that address and run it with `sh`. It unpacks the release into
`~/.local/share/ninferno` and links the commands into `~/.local/bin`; `NINFERNO_HOME` and
`NINFERNO_BIN` change those (the commands directory is remembered: later updates, rollbacks and
the uninstall use it without `NINFERNO_BIN` set again), `NINFERNO_UPDATE_URL` names another
manifest (still checked),
`NINFERNO_MANIFEST=FILE` reads a manifest already downloaded (with `FILE.sig` beside it), and
`NINFERNO_ARCHIVE=FILE` installs an archive you already have instead of downloading it. The archive
is checked against the signed manifest all the same: it has to be the one the manifest names, so a
build of your own is not installed this way. The commands it links:

- `ninferno-ui`, the [local page](docs/ui.md), and `ninferno-serve`, the [server](docs/serving.md);
- `ninferno-convert`, the [converter](docs/weight-conversion.md) (rarely needed: `ninferno-serve`
  converts a model on its first start);
- `ninferno-start`: lists the models measured on your GPU and starts one at its measured settings.
  `ninferno-start` alone lists them and asks which to start, `--list` only lists them,
  `ninferno-start N` starts choice N, `--multi` takes the setting for several users, other
  arguments go to `ninferno-serve` (`ninferno-start 2 --multi --host 0.0.0.0`), and `NINFERNO_DEVICE`
  picks the GPU;
- `ninferno-update`: installs a newer release (`--yes` skips the question, `--rollback` returns to
  the newest kept version older than the installed one). `--check` only says whether there is one:
  it exits 0 when a newer release is out and 1 otherwise, also when the manifest cannot be read or
  is refused, so read its message (`NInferno X is the newest release.` or an error naming the
  manifest). Nothing needs stopping first: the update installs beside the running version and
  keeps it, so running models and `ninferno-ui` go on with the files they started with until you
  restart them (the update says so). The page's **Update** runs the same update while the models
  keep serving; its restart then stops them (10 s for each to finish) and starts the new page,
  where you start them again;
- `ninferno-kit`, the [measurement kit](docs/maintainer/user-measurement-kit.md).

`ninferno-serve --version` prints the installed version.

To remove it, run the installer with `--uninstall` (`curl -fsSL https://ninferno.brontir.com/releases/latest/download/install.sh | sh -s -- --uninstall`;
it asks first unless `--yes` is added). It removes the releases and the command links it made;
downloaded and converted models (the Hugging Face cache, `~/.cache/ninferno/converted`) and the
Hugging Face token stay. `--help` lists the options.

### 2. Run with the GUI

```bash
ninferno-ui
```

On Windows, start **NInferno** from the Start menu instead. The page opens in your default
browser at `http://localhost:8090`, and from there you can:

- see your GPUs and the models measured on them, with the speed to expect;
- search Hugging Face, compare quantizations by size, context and speed, and download one;
- start it with the measured settings, then chat with it or point any OpenAI-compatible app at it.

The page is reachable from your own machine only. On a server with no display, `ninferno-ui`
prints the address instead of opening a browser (`--no-browser` asks for that anywhere); over SSH,
forward port 8090.

### 3. Or run from the command line

Name a model on Hugging Face. The first start downloads it and converts it for your GPU; later
starts reuse the conversion:

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters
```

`UD-Q4_K_M` is the quant measured for this model on 24 and 32 GB cards. `--with-drafters` always
fetches its separate DFlash drafter (0.77 GB), which its measured settings use; without the flag the
drafter is fetched when the speculation on your GPU rests on it: the automatic choice drafts with it,
or the setting measured for your card was tuned with it attached (the log names the drafter, its
size and measured speed-up first). `--drafter-download off` never fetches one. Qwen's DFlash and
DFlash2 drafters are built into the converted model, so a first start that attaches one converts
the model a second time (`converting ... again with its companion drafters` in the log); later
starts reuse it. A model whose drafter
is inside its own weights (MTP: Qwen3.5 to Qwen4) never needs the flag
([separate drafters](docs/serving.md#separate-drafters)). [How to launch each model](docs/performance/launch.md)
gives the measured command for each model and GPU; for Qwen4, see [above](#qwen4-35b-a3b).

The server answers the OpenAI API (`/v1/chat/completions`, `/v1/responses`) and the Anthropic API
(`/v1/messages`) on `http://127.0.0.1:8080`; an Anthropic client takes that address as its base URL.

**One request at a time by default.** `--max-concurrency` is 1 unless you set it, so a second request
waits in a queue until the first one ends. For several users, or an app that sends requests in
parallel, start with `--max-concurrency N` (up to 8): the requests then share the card's memory
([serving several users](docs/serving.md#serving-several-users)).

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "unsloth/Qwen3.6-35B-A3B-GGUF",
       "messages": [{"role": "user", "content": "Reply with one short sentence."}],
       "max_tokens": 64}'
```

- A local checkpoint directory or `.gguf` file works too.
- `HF_TOKEN` authorizes gated models.
- [Serving](docs/serving.md), [CLI](docs/cli.md) and [weight conversion](docs/weight-conversion.md)
  list every option; the [performance pages](docs/performance/README.md) show what fits and how
  fast it runs.
- Several users on one card: [serving several users](docs/serving.md#serving-several-users) gives
  the command, the context each request gets and how to see whether speculation stays on.
- Something wrong? [Troubleshooting](docs/serving.md#troubleshooting).
- An app in Docker (Open WebUI) or on another machine: [connect a chat client](docs/serving.md#connect-a-chat-client).

### 4. Manual settings

`ninferno-serve` chooses every setting for the model and the GPU (`ninferno-start` starts the
settings measured for yours), and the startup log prints each choice. To fix one, pass its flag;
the others stay automatic, except speculation. Leave speculation at `--spec auto` unless you have
measured something better: an explicit `--spec` runs without the measured load table (how deep to
draft as more requests run at once), so give `--spec-load` too. Each `L:D` pair reads "from `L`
requests decoding at once, draft at most `D` tokens deep", and `D` = 0 turns drafting off. For
example, `--spec mtp --draft-tokens 2 --spec-load 3:1,6:0` drafts 2 tokens with one or two requests,
1 with three to five, none from six. The startup log prints the table `auto` chose
(`speculation | ...`); copy it rather than guess. Speculation does not change answer quality: the
model verifies every drafted token, so greedy output equals `--spec none`'s up to the rounding of a
batched call, and sampling keeps the model's own distribution
([how](docs/serving.md#speculative-decoding)). `--spec none` is only slower.

| Flag | Automatic | Set it to |
|---|---|---|
| `--max-context N` | the model's context if it fits, else the longest that fits; a GGUF repository fetched without `--quant` for several requests keeps at most the context each request was planned to hold of its own (`--max-context-cap`) | a shorter context leaves memory for more requests |
| `--max-concurrency N` | `1` | requests generated at once, `1..8` |
| `--spec auto\|none\|mtp\|dflash\|dflash2` | `auto`: measured for this model and GPU | `none` turns speculation off |
| `--draft-tokens N` | with `--spec`: the measured depth, else `3` (MTP) or `7` (DFlash) | draft depth, `1..15` |
| `--spec-load L:D,...\|none` | with `auto`: the measured table | from `L` requests at once, drafts at most `D` deep (`0`: none) |
| `--kv-dtype bf16\|fp8` | per model family and GPU | a smaller KV cache holds a longer context (`fp8` before RTX 40 is emulated, slower); Qwen also `int8\|nvfp4\|k8v4` |
| `--activations exact\|fast` | `fast` | `exact`: the same output whatever the load and the drafts |
| `--device N` | `0` | the GPU, counted in PCI bus order as nvidia-smi does (or `pci:BUSID`, `GPU-UUID`) |
| `--host H` `--port N` `--api-key-file F` | `127.0.0.1:8080`, no key (or `$NINFERNO_API_KEY`) | `--host 0.0.0.0` with a key opens it to the network |

> **Changed: which GPU runs on a host with several.** The default GPU and `--device N` used to
> follow CUDA's enumeration, `FASTEST_FIRST` unless `CUDA_DEVICE_ORDER` said otherwise: on a host
> with an RTX 3060 on PCI bus 01 and an RTX 4090 on bus 02, GPU 0 was the 4090. Now both count
> GPUs in PCI bus order, as `nvidia-smi` does, so GPU 0 there is the 3060. To pin a card whatever
> the order, name it: `--device GPU-<uuid>` (from `nvidia-smi -L`) or
> `--device pci:0000:02:00.0`. At startup, a host with more than one GPU logs which one runs
> (`device | 2 GPUs visible; using 0000:01:00.0 ...`). MIG instances are not named by `--device`:
> choose one with `CUDA_VISIBLE_DEVICES=MIG-<uuid>`, and the process runs on it by default.

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters \
  --max-context 32768 --max-concurrency 4 \
  --spec dflash --draft-tokens 5 --spec-load 3:3 \
  --host 0.0.0.0 --api-key-file ~/.ninferno-key
```

[Serving](docs/serving.md#important-options) lists every flag.

### 5. Precision: fast or exact

Left to itself, NInferno runs **fast**; on Ada cards (RTX 40, L4, L40S) it weighs what exact would
cost for the model and takes exact where that cost is small. Fast means: on wide calls (prompt processing, batched speculative verify) it
encodes activations to 8 bits, or 4 bits for NVFP4 weights, and takes an 8-bit or smaller KV cache where
that leaves room for more context. The output is close to the reference but not bit-identical, and it
can change slightly with the load. **Exact** keeps 16-bit activations: the same
prompt gives the same tokens whatever else is running, at some cost in speed and context.

- **GUI:** under Activations pick "16-bit" (it also takes a BF16 KV cache), "mixed (fast)", "8-bit
  everywhere" or Auto before Start; "What another value would change"
  shows the speed, context and accuracy (KLD) each choice gives on your GPU.
- **Command line:** `--activations exact` (with `--kv-dtype bf16` for the cache), or
  `--activations int8` (8 bits everywhere: between exact and fast for NVFP4 checkpoints, the same
  speed as fast on K-quants). [CLI: activation precision](docs/cli.md#activation-precision)
  has the details.
- **The quantization** matters more than either mode. On a small card the automatic choice may take
  a 2- or 3-bit quant (UD-IQ2_XXS, UD-IQ3_XXS) to fit the model at all; pass `--quant` for a larger one
  and a shorter context. [Perplexity evaluation](docs/perplexity.md) (a source build's `ninferno-perplexity`) shows how to measure the
  difference on your own prompts.

### Build it yourself

You need Linux, a CUDA toolkit (12.8, 13.2 or 13.4; 12.8 for a V100), CMake 3.28+, a C++20 compiler and Ninja,
plus a few development libraries ([building from source](docs/building.md) lists them).

```bash
git clone https://github.com/Brontir/NInferno.git && cd NInferno
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build -j
```

Set `CMAKE_CUDA_ARCHITECTURES` to your GPU:

| `120a` | `89` | `86` | `80` | `75` | `70` |
|---|---|---|---|---|---|
| RTX 50, PRO 6000 | RTX 40, L4, L40S | RTX 30, A10 | A100 | RTX 20, T4 | V100 |

Kernel choices are deterministic per binary. On sm_86 (RTX 30, A10) and sm_120 (RTX 50, PRO 6000) they
depend on the compiled kernels, so the toolkit version is pinned: the release archives are built with
one nvcc, and the selector goldens in `tests/ops/linear/selector_golden` are kept per toolkit.

The binaries land in `build/apps/`. [Building from source](docs/building.md) also covers Docker
images and release archives.

## How it works

- **One GPU, one resident model, fixed capacity.** GPU memory is planned once at startup: weights,
  KV pool, CUDA graphs and drafter state. Nothing is allocated while requests run.
- **Kernels chosen per GPU class.** Every linear, attention and MoE shape takes a route decided
  from the GPU's properties, refined by the tables measured on real cards where there is one for
  its class ([`routes/`](routes/)).
- **Speculation measured per GPU.** Draft depth and the drafter come from profiles measured on each
  GPU class, and the depth shrinks as more requests run at once
  ([drafter registry](src/spec/data/drafter_registry.json)).
- **Long contexts reuse their prefix.** A retained checkpoint of KV and model state resumes an
  exact prompt prefix on the GPU or from pinned host memory; the planner weighs restore cost
  against later reuse ([resource scheduling](docs/maintainer/resource-scheduling-and-context-cache.md)).

## Limits

The larger ones are [above](#what-it-does-not-do). In detail:

- One resident model per process.
- Requests beyond the concurrency wait in a bounded FIFO queue; a running request gives up its lane
  only when the KV pool runs short (`--kv-lease-window`), and resumes.
- Model architectures and weight formats run on explicitly implemented paths only.
- Tool calls are parsed and returned to the client; NInferno does not execute tools.

## Roadmap

1. **Proven on real consumer GPUs** *(now)*. Run every supported model on every GPU generation
   people actually own, fix what breaks, and keep the published numbers current.
2. **New models first** *(ongoing)*. Support new open models that fit in one GPU's memory soon after
   their release.
3. **Bigger models and longer contexts on one GPU** *(planned)*. Compute part of a
   MoE model's experts outside the GPU, so larger MoE models and contexts fit, while keeping the
   speed of one to four concurrent users.
4. **Several GPUs** *(planned)*. Pipeline parallelism across two to six cards for models that do not
   fit one. Consumer GPUs lack the interconnect tensor parallelism needs, so NInferno will not go
   that way.

## Contributing

NInferno is open source (Apache 2.0). There is a lot to do:

- **Run it on your GPU** and report what breaks or runs slower than the tables say, with
  `ninferno-serve --version` and the startup log.
- **Measure your GPU for us**, especially one we have no page for: run `ninferno-kit` from the
  release. It measures everything this card can run, for a few hours, downloading the models as it
  goes: speed against what the plan predicts, answer quality, speculation, and the speed of every
  kernel route the models' layers can take, which is how we fix a card's route table. It writes one
  file and the text of a pull request or issue for it, and sends nothing itself. What it measures
  and how we judge it: [the measurement kit](docs/maintainer/user-measurement-kit.md).
- **Add a model, a format or a kernel.** [Build from source](docs/building.md), read the
  [maintainer documentation](docs/maintainer/), and open an issue first: [CONTRIBUTING](CONTRIBUTING.md)
  explains how changes are agreed, tested and measured before they are merged.

## Documentation

- [Documentation index](docs/README.md)
- [Performance by GPU and model](docs/performance/README.md)
- [The local page (GUI)](docs/ui.md) · [Windows](docs/windows.md) · [HTTP serving](docs/serving.md) · [CLI](docs/cli.md) · [Weight conversion](docs/weight-conversion.md)
- [Troubleshooting](docs/serving.md#troubleshooting): where the log is, what its lines say, what to put in an issue
- [Building from source](docs/building.md)
- [Perplexity evaluation](docs/perplexity.md)
- [Maintainer documentation](docs/maintainer/) · [Contributing](CONTRIBUTING.md)

## Acknowledgements

NInferno started from [ninfer](https://github.com/Neroued/ninfer) by Neroued and grew from there.

It includes or builds with code from:

- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp): the GGUF block-quant formats and their
  integer matrix kernel, the Jinja template engine and the chat window of ninferno-ui;
- [ninfer-all](https://github.com/iamwavecut/ninfer-all): the small-T tensor-core kernels for
  verify widths, the integer-activation prefill GEMMs, the ggml matrix-kernel bridge and the int8
  prompt attention;
- [ninfer-v100-sm70](https://github.com/Flo5k5/ninfer-v100-sm70), through which
  [sm70-attn](https://github.com/fishlikeX/sm70-attn) (1Cat-vLLM's kernel on a FlashAttention base
  layer) came: Volta attention for head size 256;
- [CUTLASS](https://github.com/NVIDIA/cutlass): Volta tensor-core GEMM for prefill;
- [xgrammar](https://github.com/mlc-ai/xgrammar): constrained output for tool calls and JSON;
- [cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json),
  [spdlog](https://github.com/gabime/spdlog) and [utf8proc](https://github.com/JuliaStrings/utf8proc).

Ideas and techniques came from [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (linear attention),
[FlashAttention](https://github.com/Dao-AILab/flash-attention), [vLLM](https://github.com/vllm-project/vllm)
and [SGLang](https://github.com/sgl-project/sglang) (serving and API conventions),
[z-lab](https://huggingface.co/z-lab)'s DFlash (block-diffusion drafters), and the other forks of ninfer. [NOTICE](NOTICE) lists
every file taken from another project.

## License

NInferno is licensed under the [Apache License 2.0](LICENSE). It is derived from
[ninfer](https://github.com/Neroued/ninfer) by Neroued, under the same license; see [NOTICE](NOTICE).
Vendored dependencies keep their own licenses under `third_party/`. Model weights are subject to the
licenses of their original checkpoints.
