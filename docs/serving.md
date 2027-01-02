# HTTP serving

`ninferno-serve` loads one model and serves OpenAI- and Anthropic-compatible HTTP
endpoints from one resident NInferno Engine on one NVIDIA GPU.

The commands below are an installed release's: `ninferno-serve` is on the PATH after the Linux
installer; on Windows it is `ninferno-serve.exe` in
`%LOCALAPPDATA%\Programs\NInferno\engine\<release>\bin`, the folder of the installed version
([Windows: command line](windows.md#command-line); the Start-menu entry opens the local page
instead); in a source build it is `./build/apps/ninferno-serve`.

- GPUs: Volta `sm_70` through Blackwell `sm_120`. NVFP4 weights run natively on `sm_120` (RTX 50); older GPUs run them on slower generic kernels, where a GGUF or FP8 checkpoint is usually the faster choice.
- Models: only original Hugging Face checkpoints. NInferno publishes no prebuilt model files. The
  server converts the checkpoint into a `.ninferno` file on first start and reuses it afterwards.
- Speeds per GPU and model: [performance matrix](performance/README.md).

This page covers everyday use. Every detail (request fields, compatibility rules, state, logs, error
codes) is in the [serving reference](reference/serving.md).

## Contents

- [Start the server](#start-the-server)
- [Important options](#important-options)
- [Endpoints](#endpoints)
- [Examples](#examples)
- [Speculative decoding](#speculative-decoding)
- [Memory, context and concurrency](#memory-context-and-concurrency)
- [Authentication](#authentication)
- [Health, shutdown and logs](#health-shutdown-and-logs)
- [Troubleshooting](#troubleshooting)
- [More](#more)

## Start the server

One command starts a model from the Hub:

```bash
ninferno-serve Qwen/Qwen3-1.7B            # or org/name@revision
```

The model argument can be:

| Argument | What happens |
|---|---|
| hub id `org/name[@revision]` | downloaded into the Hugging Face cache, converted, and reused on later starts |
| checkpoint directory or GGUF file | converted once into `<dir>/.ninferno-cache/` (where `<dir>` cannot be written, such as a read-only disk: into `$XDG_CACHE_HOME/ninferno/converted/<key>/`, else `~/.cache/ninferno/converted/<key>/`, `%LOCALAPPDATA%\NInferno\converted\<key>\` on Windows, one `<key>` per model directory), again when its files change |
| `.ninferno` file | served as is |

For a hub id:

- The cache is `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`. The converted
  model goes to `<cache>/models--org--name/ninferno/<commit>/`, with the drafters the model
  declares. Nothing else on the machine is searched.
- `$HF_TOKEN` authorizes gated and private models; it is sent only to Hugging Face. `HF_HUB_OFFLINE=1`
  uses the cache only.
- A branch or tag (`main`, `@v2`) is looked up through the Hugging Face API to learn its commit and
  files, and its model card is read. Both answers are kept beside the cache
  (`<cache>/.ninferno-revisions/`, no token in them) for a day: a start within the day asks nothing. An older answer is asked again with 3 s to answer; a
  hub that is slow or unreachable leaves the kept answer in use, said in one log line
  (`hub | ...: no answer in 3 s ...`; 3 s to connect and to start answering, then no wait for an
  hour). A first lookup, with nothing kept, waits as before. A commit's answer (`org/name@<sha>`,
  a drafter the registry pins) never changes and is kept for good. A plain start notices a moved
  branch within a day; `--refetch` and the local page's check ask the hub directly. Name the
  commit to take it at once, or set `NINFERNO_HUB_REVISION_TTL` (seconds; `0` keeps nothing and
  asks every time).
- The served model id is the hub id, without an `@revision`.
- `--prepare-only` downloads and converts what a start with the same options takes on this
  machine's GPU, then exits. Without a GPU, name the quantization (`--quant`).
- `--plan` prints the memory plan these options give on this GPU now (the plan ladder, every rung's
  bytes, the rung that fits and what would get more), then exits; `--plan --json` prints it as
  JSON for a UI's fit bar ([reference](reference/serving.md#automatic-context-selection)).
- `--plan --no-load` plans without loading or downloading the weights and without a GPU. It reads
  only the model's header or config: for a hub id, the file listing and one GGUF header. For a GGUF
  repository it lists every quantization, says whether each fits the asked `--max-context` x
  `--max-concurrency`, and names the largest that fits. `--plan-device "RTX 4090"` plans for another
  card. It is an estimate; the start decides
  ([reference](reference/serving.md#the-plan-without-the-weights)).
- `--plan-device NAME` takes a board of the GPU table (`src/core/data/gpu_facts.json`): its exact
  name, case and spaces aside and without "NVIDIA " or "GeForce ", else the shortest name that
  contains it (`"RTX 3060"`, `"4090"` finds the RTX 4090, not the 4090 D), or its PCI device id
  (`0x2684`). After a comma, `headless` or `display` and `linux` or `wddm` say how the card runs
  (`"RTX 4090,display,wddm"` plans a Windows desktop's card with its
  [desktop reserve](#memory-context-and-concurrency)); omitted, they follow this host (Windows and
  WSL 2: a display). An unknown name stops with `no board named '...'` and lists close names.
  A named board's free memory is 40 to 180 MiB below what a headless Linux start finds on the lab's
  ten cards (370 on a Quadro GV100), so a real start holds what the plan says or a little more.
- `--recipe NAME` picks another conversion recipe. `--quant LABEL` picks a GGUF quantization.
  Without `--quant`, a GGUF repository is fetched at the largest quantization that fits the asked
  context and streams on this GPU's card type, and the log says which (`quant | ...`):
  - "fits" means each stream holds the asked context of its own; with an automatic context, at
    least 32K each (or the model's own length), then 16K, then 8K, before the streams share one
    pool, and that is logged in plain words; of the files that only leave room for a shared pool it
    takes the largest that still holds 32K for one request, then 16K, then 8K;
  - with several streams and no `--max-context`, a start that gives each 32K or more keeps that
    promise with a ceiling on every request (`--max-context-cap`); with less for each, one request
    may take the whole pool;
  - below 3.5 bits per weight only when nothing larger fits, or fits only with a rougher KV cache or
    slower prompts;
  - a file that fits only without the model's drafter gives way to a smaller one that keeps it, at
    most one bit down;
  - a quantization already downloaded that fits is kept, so other flags do not download another
    file;
  - when none fits, nothing is downloaded and the refusal says what fits instead;
  - a repository may hold more than one model's quantizations: a LoRA, patches, an older version in a
    folder, the same file with MTP layers and without. The choice is among the whole models whose
    names end with a quantization label. Of two with one label it takes the one at the top of the
    repository, then the one with MTP layers (a start drafts with them), then the one whose name is
    nearer the repository's. `--plan` names the others (`others | ...`), and `--quant NAME` takes
    any of them;
  - when the hub cannot be reached, it takes the largest cached file that fits; with none it can
    plan, the fetch's own default applies;
  - the fetch's own default order (when no plan applies) now puts BF16 and F16 files last: the
    engine serves 8 bits or fewer, so a repository without Q8_0 gets a K-quant, not BF16.
- A model already here, whether its download was converted and removed (ninferno-ui removes it
  once the model loads) or is still in the cache, is served from the commit it came from. The hub
  is asked (through the day-long answer above) whether its branch still names that commit. If the
  branch moved, the start says so and
  serves the weights here anyway, after a 10-second count-down on a terminal (a new download is
  many gigabytes); with the download still in the cache the start runs pinned to its commit.
  - `--accept-converted` keeps them from now on without the notice, until the branch moves again.
  - `--refetch` downloads the new commit, converts it and removes the old conversion
    (`--keep-replaced` leaves it, for ninferno-ui to remove once the new one serves).
  - A hub that cannot be reached leaves the converted weights in use, with a warning.
- `--round-tiny-scales` passes the converter's flag (docs/weight-conversion.md): a published integer
  matrix whose only inexact binary16 scales lie below binary16's normal range is kept with them
  rounded, the report counting them. Off by default: such a model is refused, naming the flag.
  It changes the weights, so such a start converts into an `options-<hash>/` directory beside the
  default conversion of that commit and reuses it on later starts with the same flag; a start
  without the flag serves the default conversion and never the other.
- `--chat-template FILE` is applied when the model runs, by every model family, and is not
  converted in: the cached default conversion (or the one a deleted download left) serves it, and
  a start without the flag never sees it. A base model that ships no template is the exception: it
  is converted with this one (into an `options-<hash>/` directory, as a template given to
  `ninferno-convert --resource`).

The server checks before downloading any weight and refuses with a reason if the architecture is not
supported, the repository is gated or missing, the weights do not fit the GPU memory, or the disk is
too small. Whether the weights fit is the plan without the weights at the asked context and
streams on this GPU's free memory (the same plan the start makes), with `--quant` named too.

A fuller example for a converted file:

```bash
ninferno-serve models/qwen3_8_27b_nvfp4.ninferno \
  --host 127.0.0.1 --port 8080 \
  --max-context 240000 --kv-capacity 240000 \
  --max-concurrency 2 --kv-dtype fp8 \
  --device-state-slots 2 --host-state-slots 8 --host-kv-mib 8192 \
  --spec mtp --draft-tokens 3 --lm-head-draft \
  --preserve-thinking
```

You need none of these flags to start. Context, KV capacity and the Host cache are chosen
automatically, and the startup log states each choice (`context | ...`, `capacity | ...`,
`context cache | ...`). Run `ninferno-serve --help` for the exact option list.

### Disk space

After a hub model's first start the disk holds two copies: the download in the Hugging Face cache,
and the converted model beside it in `<cache>/models--org--name/ninferno/`. For Qwen4 `UD-IQ3_XXS`
that is about 58 GB together. `ninferno-serve` keeps both; only the [local page](ui.md) removes the
download, once the converted model has started (unless it runs with `--keep-originals`).

To free the space yourself, once the model has started from its conversion and nothing is
downloading it:

- in the local page, the model list's **Delete originals** (or the model's own delete link beside
  "original") removes it, also for a model you started from the command line;
- or remove the download's folders by hand, as the page does, and keep `ninferno/`:

  ```bash
  rm -rf ~/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/{blobs,snapshots,.no_exist}
  ```

  (the cache is `$HF_HUB_CACHE` when set; on Windows `%USERPROFILE%\.cache\huggingface\hub`).
  This removes every downloaded file of that repository, other quants too.

Later starts serve the converted model, as [above](#start-the-server) says for a converted model
whose download is gone. Do not delete the whole `models--org--name` folder (some cache cleaners
remove a repository that way): the converted model is inside it.

## Important options

| Option | Default | What it does |
|---|---|---|
| `--version` | | print the version, the GPU architecture of this build and whether the driver and GPUs here run it, then exit |
| `--build-manifest` | | print, as JSON, what this binary holds of the generic GEMM kernels and the compilers that built it, then exit; no GPU needed ([reference](reference/serving.md#build-manifest)) |
| `--host H` | `127.0.0.1` | listen address; any address but loopback without an API key logs a warning at startup |
| `--port N` | `8080` | listen port |
| `--api-key KEY`, `--api-key-file PATH` | unset | require a bearer / `x-api-key` value |
| `--model-id ID` | `metadata.name`, else the file name | public model alias; it does not change execution |
| `--max-context N` | auto: the first rung of the plan ladder that fits (the model's own context at the top) | per-request context ceiling |
| `--max-context-cap N` | none; a GGUF repository fetched without `--quant` for several requests: the context each was planned to keep of its own | keeps the context automatic (the free memory picks the rung, a busy card steps down) but at most N; not with `--max-context` |
| `--kv-capacity N\|auto` | `auto`; with `--max-context` and one request, that context | shared KV pool size |
| `--max-concurrency N` | `1` | requests generated at once, `1..8` |
| `--max-pending-requests N` | `16` | requests allowed to wait for admission |
| `--pending-timeout-ms N` | `600000` (10 min) | longest wait before admission |
| `--prefill-chunk N` | `1024` | text prefill chunk, a multiple of 128 (lowered automatically if memory is short); omitted, an MoE may take a wider one from the configuration choice |
| `--kv-dtype auto\|bf16\|int8\|fp8\|nvfp4\|k8v4` | `auto` | KV-cache storage; `auto` is chosen for the model on your GPU ([configuration choice](maintainer/configuration-choice.md); the start logs it on a `choice \|` line) |
| `--activations exact\|fast\|int8` | chosen (`fast`) | `exact` makes answers independent of load, but is slower; `int8` is for Qwen models (other families refuse it). Omitted, the configuration choice picks it (`fast` unless `exact` costs little) |
| `--spec mtp\|dflash\|dflash2\|auto\|none` | `auto` | speculative decoding backend; keep `auto` unless you measured better ([below](#speculative-decoding)) |
| `--with-drafters` | off: a GGUF hub model's separate drafter is fetched when the speculation on this GPU rests on it (the automatic choice drafts with it, or the setting measured for this card was tuned with it attached) | always fetch and convert a GGUF model's separate drafters (DFlash, DFlash2, the Gemma 4 assistant, Nemotron's MTP file), and fail the start if one cannot be attached; MTP layers inside the model (Qwen3.5 to Qwen4) need no flag ([separate drafters](#separate-drafters)) |
| `--drafter-download auto\|off` | `auto` | `off` never downloads a separate drafter, a checkpoint's included; the model's own MTP layers still draft, a drafter whose files are here already still attaches, and the start serves what runs without the others. The plan (`--plan`, the quantization a start picks, the fit check before a download) counts no such drafter either, only one already in a conversion here or given with `--drafter`. Not with `--with-drafters`, nor with `--spec dflash`/`dflash2` without `--drafter` |
| `--host-table auto\|device\|host\|disk` | `auto` | where a model's host table lives (today Qwen4's 11.5 GB engram table): `auto` keeps it in pinned system RAM the GPU reads over PCIe (a lookup of 16 rows a token: the GPU memory goes to the KV instead); when the RAM this machine can pin now is short of the table, `auto` reads it from the model's file on the disk a call at a time, through a RAM cache of its most used rows (`--host-table-cache`, 3 % of them by default), a few percent slower, and drafts with MTP alone: a DFlash2 drafter cannot run with the table there; `device` forces GPU memory |
| `--host-table-cache PERCENT` | `3` | the share of the engram table's rows kept in RAM when it is read from the disk |
| `--expert-offload off\|auto\|MIB` | the engine decides | runs a MoE model whose experts do not fit the GPU: the experts stay in system RAM and the most used ones are cached on the GPU (`auto`: as much as fits beside the KV; or a size in MiB); with too little RAM for all of them, the rest are read from the model file as calls need them (slower, but the model runs); without the flag a start takes `auto` by itself where the whole model does not fit, leaves the requests too little context or is priced clearly slower, and logs why, with the system RAM it pins (`off`: never); every MoE family: Qwen4, Qwen3.5 and 3.6, Gemma 4, gpt-oss, Nemotron, Inkling 2 and Mistral 5 Nano |
| `--expert-cpu on\|off` | `off` | with `--expert-offload`, lets the CPU compute part of the experts the GPU cache misses (K-quant models such as Q4_K_M: 9-17 % faster on 12-24 GB cards); the answers then change slightly (KLD about 0.01 against the GPU) and depend on what earlier requests left in the cache |
| `--draft-tokens N` | profile's depth, else 3 (MTP) or 7 (DFlash) | draft depth, `1..15` |
| `--vision` | off | accept image input (Qwen3.5, 3.6, 3.8, Gemma 4 12B, 26B-A4B and 31B) and video input (Qwen); a GGUF needs its `mmproj` file beside it |
| `--remote-media auto\|on\|off` | `auto` | whether the server fetches the http(s) URLs a request names for images, videos and PDF documents (never private or loopback addresses): `auto` only while it listens on loopback, so a server bound beyond it takes inline `data:` media only; the start logs which (`remote media \| ...`), and a refused URL is a 400 `remote_media_disabled`. `auto` judges only this server's own `--host`: behind a reverse proxy or tunnel to a loopback server, pass `off` (the local page does when it listens beyond loopback) |
| `--default-max-tokens N` | `8192` | output limit when the request gives none |
| `--no-thinking` | the template's default | disable thinking by default |
| `--default-thinking-budget N` | unset | cap on thinking tokens, where the chat template can end thinking (Qwen, Gemma 4, Mistral, DeepSeek R1; not gpt-oss) |
| `--no-answer-room` | room kept | without a budget, thinking may take the whole output limit (by default it closes at three quarters, leaving the rest for the answer) |
| `--no-prefix-reuse` | reuse on | disable prefix caching |
| `--trust-cache-hints` | off | read a router's `x-ninferno-cache-hint` header (below); only behind a router you trust |
| `--cache-keep-tokens N` | 0 (no keep) | grant such a router's `retain=keep`: its threads keep the live-session weight, N context tokens at most together (below) |
| `--cors` | off | permissive browser CORS headers |
| `--request-log-jsonl FILE` | off | machine-readable request log |
| `--log-level LEVEL` | `info` | stderr verbosity (`trace` ... `off`) |
| `--device N\|pci:BUSID\|GPU-UUID` | `0` | the GPU: N counts GPUs in PCI bus order, as nvidia-smi does (0 first); `pci:0000:01:00.0` or `GPU-<uuid>` (`nvidia-smi -L`) names one board. |
| `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--seed`, `--greedy` | unset | process-level sampling overrides ([presets](cli.md#sampling-presets)); `--greedy` forces argmax |

All other options (media, Host cache, response store, penalties, limits, decode pacing with
`--decode-steps`, `--decode-wait` and `--cuda-sync`) are in the
[option tables](reference/serving.md#11-server-options). The maintainer options (`--route-table`,
`--route-dir`, `--drafter-registry`, `--debug-*`) are in
[maintainer options](maintainer/environment.md); no environment variable changes what the server
decides. The server refuses the lab tuners (`--dense-tune`, `--moe-tune`, `--tune-cache`): they
time kernels on the machine, and run only in the maintainer tools.

## Endpoints

| Path | API | Notes |
|---|---|---|
| `GET /health` | server | `200 {"status":"ok"}` with the load gauges; `503` when unavailable, draining or stalled; no authentication |
| `GET /v1/models`, `GET /v1/models/{id}` | OpenAI | model alias, `max_model_len`, llama.cpp-style `meta`; `meta.published_activations`: the activation widths (16, 8, 4, unknown) the checkpoint's publisher validated, as kept-matrix counts, when it says; `meta.decision_fingerprint` and `meta.decision_manifest`: the engine's [decision fingerprint](maintainer/deterministic-decisions.md#fingerprint), with the board it runs on beside it (`meta.device_pci_bus_id`, `meta.device_uuid`); `meta.speculation`: the speculation it runs since startup and the fallback startup took |
| `GET /props` | llama.cpp | the model alias, context, vocabulary and slots llama.cpp's web UI reads |
| `GET /metrics` | Prometheus | llama.cpp's `llamacpp:*` token and request series, plus prompt tokens served from the cache and requests in prefill, and `ninferno_decision_fingerprint_info{fingerprint,manifest,schema} 1`; `ninferno_server_info{server_instance_id} 1` and `process_start_time_seconds` change on a restart |
| `POST /v1/chat/completions` | OpenAI Chat | streaming, tools, images, `timings` extension |
| `POST /v1/completions` | OpenAI Completions | a raw prompt, for code completion; streaming |
| `POST /v1/responses` | OpenAI Responses | typed Items, SSE events, local state |
| `POST /v1/responses/input_tokens` | OpenAI Responses | prompt token count, no generation |
| `POST /v1/responses/{id}/cancel`, `POST /v1/responses/compact` | OpenAI Responses | answered with an error: no background execution, no compaction |
| `GET`, `DELETE /v1/responses/{id}` | OpenAI Responses | read or delete a locally stored Response |
| `GET /v1/responses/{id}/input_items` | OpenAI Responses | list that Response's input Items |
| `POST /v1/messages` | Anthropic Messages | streaming, tools, thinking |
| `POST /v1/messages/count_tokens` | Anthropic Messages | prompt token count, no generation |

Base URLs:

- OpenAI SDKs: `http://127.0.0.1:8080/v1`.
- Anthropic SDKs: `http://127.0.0.1:8080` (they append `/v1/messages`).

The `model` field must be present in OpenAI requests, but any value is accepted: one server runs
one model, and the response names the served id.

### Connect a chat client

An app that speaks the OpenAI or Anthropic API connects with these values, in its settings for a
custom or "OpenAI-compatible" provider:

| Setting | Value |
|---|---|
| Base URL (OpenAI) | `http://127.0.0.1:8080/v1` |
| Base URL (Anthropic) | `http://127.0.0.1:8080` |
| API key | the server's key (`--api-key-file`, `NINFERNO_API_KEY`); without one, any non-empty text (some apps insist on a key) |
| Model | the served id: the hub id you started (`unsloth/Qwen4-35B-A3B-GGUF`), or `--model-id`'s alias; `GET /v1/models` lists it |

A model started from the [local page](ui.md) has its own address, which the page shows. From another
machine, start the server with `--host 0.0.0.0` and a key ([authentication](#authentication)), and
use the machine's address in place of `127.0.0.1` ([beyond your machine](#beyond-your-machine) has
safer ways). [Serving a router from behind NAT](connect.md) (experimental, not in the release) is
a different thing: it connects a worker to a router, not a client to a server.

**An app in Docker** (Open WebUI, for one): inside a container `127.0.0.1` is the container
itself, not your machine. Start the server listening beyond loopback, with a key, and give the
app the host's address:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS --max-concurrency 4   --host 0.0.0.0 --api-key-file ~/.ninferno-key
```

`--max-concurrency 4` lets 4 requests run at once; without it (the default, 1) every request
waits for the one before it, and an app such as Open WebUI also sends side requests (a chat
title, say) beside the answer.

- Base URL: `http://host.docker.internal:8080/v1` (Docker Desktop on Windows and macOS; on Linux
  start the container with `--add-host=host.docker.internal:host-gateway`), or
  `http://<the host's LAN address>:8080/v1`.
- Open WebUI: *Settings → Connections → OpenAI API*, add a connection with that base URL and the
  key from the file (any non-empty text when the server has no key); the model appears as
  `unsloth/Qwen4-35B-A3B-GGUF` (or the `--model-id` alias).

### Beyond your machine

`--host 0.0.0.0` opens the port to the network:

- On Windows, Windows Defender Firewall asks whether to allow `ninferno-serve.exe` the first time
  it listens there; allow it on private networks only.
- The server speaks plain HTTP, with no TLS option: on a network you do not trust, put a TLS
  reverse proxy (Caddy, nginx) in front and keep the server on `127.0.0.1`.
- `GET /health` answers without the key (so do CORS preflights with `--cors`); every other path,
  `/v1/models`, `/props` and `/metrics` included, needs it ([authentication](#authentication)).
- Bound beyond loopback, the server no longer fetches image, video or PDF URLs that requests name
  (`--remote-media auto`, the default): clients send media inline (`data:` URIs), as Open WebUI
  does. `--remote-media on` fetches them again (never from private or loopback addresses). `auto`
  judges only the server's own `--host`: a server on `127.0.0.1` behind a proxy or tunnel still
  fetches, so pass `--remote-media off` there (the recipes below do).

#### How to reach it from other machines

Three ways, safest first. Each keeps a key on the server ([authentication](#authentication)).

**1. A private network: Tailscale or WireGuard (recommended).** Nothing is exposed to the
internet; only your own devices reach the server. With [Tailscale](https://tailscale.com) on both
machines, keep the server on `127.0.0.1` and let Tailscale publish it to your tailnet, with HTTPS:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --api-key-file ~/.ninferno-key --remote-media off
tailscale serve --bg 8080
```

Clients use `https://<machine>.<tailnet>.ts.net/v1` (`tailscale serve status` prints it). The
requests reach the server from loopback, so `--remote-media off` keeps it from fetching URLs your
clients name. With WireGuard, bind the server to the tunnel's address instead
(`--host 10.8.0.1`); only peers of the tunnel reach it.

**2. A public name with automatic HTTPS: Caddy plus the key.** For a server reachable from the
internet, keep it on `127.0.0.1` with a key and let [Caddy](https://caddyserver.com) terminate TLS;
Caddy fetches and renews the certificate itself (the name's DNS record must point at the machine,
and ports 80 and 443 must reach it). A `Caddyfile`:

```
llm.example.com {
    reverse_proxy 127.0.0.1:8080
}
```

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --api-key-file ~/.ninferno-key --remote-media off
caddy run --config Caddyfile
```

Clients use `https://llm.example.com/v1` with the key. Streaming answers pass through Caddy as they
are written. Behind a proxy the server sees every request as coming from loopback, so pass
`--remote-media off` (or anyone with the key can have it fetch URLs).

**3. Open WebUI on another machine.** Start the server on the LAN with a key and room for the
side requests Open WebUI sends:

```bash
ninferno-serve unsloth/Qwen4-35B-A3B-GGUF --host 0.0.0.0 --api-key-file ~/.ninferno-key --max-concurrency 4
```

In Open WebUI: *Settings → Connections → OpenAI API*, base URL `http://<the server's LAN
address>:8080/v1` (or the Tailscale or Caddy address above), the key from the file. Images reach
the server inline, so `--remote-media auto` (off beyond loopback) does not get in the way.

The model id: for Anthropic Messages it is only a label and is
echoed back. The examples below assume a server started with
`--model-id qwen3.8-27b`.

## Examples

OpenAI Chat Completions:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "What is speculative decoding?"}
    ],
    "max_tokens": 128
  }'
```

Streaming: add `"stream": true` to any request. Chat Completions sends server-sent events ending with
`[DONE]`. Add `"stream_options": {"include_usage": true}` for a final usage chunk.

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Say hello."}],
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

OpenAI Responses:

```bash
curl http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "instructions": "Answer concisely.",
    "input": "What is speculative decoding?",
    "max_output_tokens": 128,
    "store": true
  }'
```

Anthropic Messages:

```bash
curl http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "max_tokens": 128,
    "messages": [
      {"role": "user", "content": "Explain prefix reuse in one sentence."}
    ]
  }'
```

Image input needs a server started with `--vision`. See the
[multimodal example](reference/serving.md#multimodal-request).

Using the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-secret")
response = client.responses.create(
    model="qwen3.8-27b",
    instructions="Answer concisely.",
    input="What is speculative decoding?",
    max_output_tokens=128,
)
print(response.output_text)
```

Notes that often matter:

- Reasoning arrives separately: `reasoning_content` in Chat, `reasoning` Items in Responses,
  `thinking` blocks in Messages.
- Unknown top-level fields in Chat and Messages are ignored, and the response carries an
  `X-NInferno-Warning: unknown fields ignored: ...` header. Responses rejects them with
  `unknown_parameter`.
- NInferno never runs tools. It renders your tool definitions into the prompt and returns parsed
  calls. Your client runs them and sends the results back.
- Unsupported features (audio, logprobs outside Chat Completions, hosted tools, stored Chat
  Completions, and similar) are rejected with an error that names the field. See the
  [compatibility details](reference/serving.md#6-openai-chat-completions).

## Speculative decoding

- `--spec auto` is the default, and the setting to keep. It runs the speculation tuned for your
  model and GPU, which `ninferno-convert` attached to the model file. A GPU nobody tuned uses the
  portable `*` profile. Qwen4-35B-A3B: MTP with the ranked draft head, at depth 3 on unsloth's
  files of 2026-12-07 (depth 2 on the earlier ones), from pairs measured on the RTX 3090, 4090,
  5090, 4070 Ti SUPER and 5070 Ti, priced for other cards (#1438); its DFlash2 drafter
  (`--with-drafters`) is not chosen in this release ([Qwen4](../README.md#qwen4-35b-a3b)).
- **Speculation does not change answer quality.** The model verifies every drafted token, and
  drafts only make that faster. Greedy decoding keeps the longest draft prefix that matches the
  model's own argmax and then emits the model's token, so the output equals `--spec none` token for
  token; under the default `--activations fast` the verify is a wider call with encoded activations
  ([precision](cli.md#activation-precision)), so a near-tie between two tokens may round the other way (`--activations exact` makes it the
  same whatever the speculation). With sampling, a token is a pure function of the model's
  distribution, the request's seed and the token's place, so a round draws the tokens that
  `--spec none` draws for the same seed, with the same condition on near-ties, and a draft holds
  where it names the drawn token. `--spec none` is no more accurate; it is only slower.
- Where a model has two drafters and no `--max-context` is given, the start compares what each gains
  with the context it leaves your requests. The `choice | ...` line in the log names the one it did
  not take: `weighed against mtp:3+head over KV k8v4, 149248 tokens in all, x0.89 as fast`. An
  explicit `--spec` or `--max-context` is held as asked.
- The start chooses for chats that think as much as the model's do. If all your clients switch
  thinking off in their requests, start with `--no-thinking`: the best drafter for answers alone is
  sometimes another one ([details](reference/serving.md#--spec-auto-the-default)).
- Force a backend with `--spec mtp`, `--spec dflash` or `--spec dflash2`, and a depth with
  `--draft-tokens N`. Add `--lm-head-draft` for the optimized proposal head. An explicit `--spec`
  drafts at that depth at every load unless `--spec-load` bounds it (below).
- Disable it with `--spec none`.
- Every round drafts a fixed depth. There is no adaptive depth (one that moves with the drafts
  accepted): it was measured and removed, as it gained only on synthetic text.
- Under concurrency the profile lowers the draft depth per decode step, because deep drafts stop
  paying off on a busy server. `--spec-load LANES:DEPTH,...` replaces those bounds (`none` removes
  them). Each pair reads "from `LANES` requests decoding at once, at most `DEPTH` tokens"; below
  the first pair the depth is `--draft-tokens`'s, and `DEPTH` 0 turns drafting off. To keep depth 3
  up to 4 requests and stop drafting from 5:
  `--spec mtp --draft-tokens 3 --spec-load 5:0`. Depth 3 up to 4 requests, then 1:
  `--spec-load 5:1`. Depth 5 alone, 3 from 2 requests, off from 6:
  `--draft-tokens 5 --spec-load 2:3,6:0`.
- Best settings per model and task: [CLI guide](cli.md#choosing-the-backend-and-draft-count).
- Internals, bounds, graphs and measured throughput under load:
  [reference](reference/serving.md#3-speculative-decoding).

### Separate drafters

A drafter is either part of the model's own weights or a separate download. `--with-drafters` is
about the separate ones only, and only for a GGUF repository on the Hub: a Hub checkpoint
(safetensors) gets its drafters without the flag, and a local file or folder gets none from the
server (`ninferno-convert --with-drafters` adds them, [drafters](weight-conversion.md#drafters)).

| Model | Drafter | Where it is | Download |
|---|---|---|---|
| Qwen3.5, Qwen3.6, Qwen3.8, Qwen4 | MTP | inside the model, when the file carries its MTP layers | none |
| Qwen3.5-4B, Qwen3.5-9B | DFlash | separate | 1.27 GB, 2.58 GB |
| Qwen3.6-27B, Qwen3.6-35B-A3B | DFlash | separate | 3.46 GB, 0.77 GB |
| Qwen3.8-27B | DFlash2 | separate | 3.85 GB |
| Qwen4-35B-A3B | DFlash2 | separate; `auto` drafts with MTP on every card (every Qwen4 profile is MTP), so a start does not fetch it; `--spec dflash2` or `--with-drafters` does | 0.79 GB |
| Gemma 4 E2B, E4B, 12B, 26B-A4B, 31B | the Gemma 4 assistant; Google's QAT weights have assistants of their own | separate | 0.16 GB, 0.16 GB, 0.85 GB, 0.84 GB, 0.94 GB |
| gpt-oss-20b | DFlash | separate | 1.57 GB |
| Muse Glimmer 30B | DFlash | a separate file of the model's GGUF repository | 1.63 GB |
| Nemotron 3.5 Lightning 30B-A3B | MTP, as its own `mtp-*.gguf` file | separate | 1.16 GB |

The sizes are the Hugging Face files at the revision the
[drafter registry](../src/spec/data/drafter_registry.json) pins. Google's QAT weights of Gemma 4
(`...-qat-...`), and fine-tunes of them, draft with the assistants trained for them, of the same
sizes. Qwen's DFlash and DFlash2 drafters
are built into the converted model: a GGUF model is converted text first, then a second time with
the drafter (`converting ... again with its companion drafters`), once. The others are converted
into their own file beside the model.

- **Without the flag** (the default, and what the [local page](ui.md) does): the start fetches a
  separate drafter only when the speculation rests on it on this GPU, at the asked context and
  requests: the automatic choice drafts with it, or the profile measured for this card was tuned
  with it attached, so a start without it would serve another (#1462). `--plan --no-load --json`
  says which as `start_drafters`. The log then names the speculation that rests on it and its
  measured speed-up, then the drafter's repository and size before any byte moves:
  `drafters | the speculation rests on a separate drafter (...: dflash2:7, 1.31x plain decode as measured): it will be attached (...)`
  and `drafter dflash2: downloading <repository> (3.85 GB)`. `--drafter-download off` skips it
  (the start serves what runs without it).
  `--spec dflash` and `--spec dflash2` fetch their drafter too.
- **With the flag:** every separate drafter of the model is fetched and converted, also one that
  `auto` will not run, and the start fails if one cannot be attached.
- **When you need it:** rarely. Use it to have every drafter on disk before you go offline
  (`--prepare-only --with-drafters`: `--prepare-only` fetches a separate drafter where a start
  would, so on a machine without a GPU only with the flag), or to make a missing drafter stop the
  start rather than run without it.
  MTP inside the model never needs it. Qwen4 does not need it: it would only add the DFlash2
  drafter, which `auto` does not run.

**Another drafter.** `--drafter REPO[@REV]` names a drafter the registry does not pin for the model:
a Hub repository, `REPO:FILE` for one published only as a GGUF file (e.g. a NemotronH
`mtp-*.gguf`), or a local drafter checkpoint folder or GGUF file. A path that exists is taken
before a Hub id of the same spelling, so write a local folder as `./org/name` or as an absolute
path. Its kind (DFlash, DFlash2, Gemma 4 assistant, or a NemotronH MTP file) is read from its
`config.json` or GGUF header. It is checked against the model before its weights are downloaded:
the same tokenizer, the hidden size and layers it reads from the model, an engine that runs that
kind. One that does not fit is refused with the reason, e.g.
`--drafter z-lab/gpt-oss-20b-DFlash does not fit unsloth/Qwen3.5-9B-GGUF: its tokenizer differs from the model's: speculation would never accept`.
One that fits is converted as the registry's drafters are and takes the place of the registry's of
its kind, in a conversion of its own: the model's default conversion is not touched.
`--spec auto` prices it by its kind's measured group at a fine-tune's acceptance, since nobody
measured it on this model: the log says so, and a calibration with `ninferno-kit` measures it.
Naming the registry's own drafter is the default case: the default conversion and the
registry's measurements. That holds for its repository at the pinned commit, and for a copy with
byte-identical weights and the same `config.json`. `ninferno-convert --fetch` cannot tell this
before its download, so it always makes a conversion of its own.
Only the named drafter is required: a start fails without it. The model's other separate drafters
are attached as they would be without the flag. `--plan --no-load --json` shows the check as
`named_drafter`. On the [local page](ui.md): Generation speed-up, Manual…, another drafter (Hub
ids only).

**Fine-tunes.** A fine-tune whose card (or GGUF metadata, or the card of the model a GGUF names)
gives a registered model as its `base_model`, or that has its shape and vocabulary, gets that
model's drafters. The plan and the log say
`drafter of the base model Qwen/Qwen3.5-9B; acceptance on this fine-tune not measured`, and `auto`
prices them at a fine-tune's acceptance. A GGUF quantization of the registered model itself (its
GGUF names that model) is the same model, not a fine-tune. A fine-tune's GGUF whose metadata names
the registered model itself as its base cannot be told from such a quantization: it gets no note,
though `auto` still prices its unmeasured weights at the fine-tune's acceptance.

## Memory, context and concurrency

- **Plan.** Without `--max-context`, the free GPU memory picks the first rung that fits of a
  declared plan ladder: the model's own context for every request at the top, then the second
  cached state of each request, the KV pool, the cached Device states (with the Host tier, a second level of the context cache in pinned system RAM, on by
  default on Linux, WSL 2 and Windows; without it one per request stays down to 8,192 tokens), the
  context (steps of about 4.2 % down to 8,192 tokens at chunk 1024), then survival rungs with a
  warning and without the desktop reserve (8,192 tokens at chunk 1024, then narrower chunks, fewer
  cached states, shorter contexts). More free memory never selects less. The same model, options and card
  type always give the same ladder, so the same free memory gives the same plan. The startup log
  names the rung (`plan | rung k of N: ...`) and how much more free memory the rung above would
  need; `/v1/models` reports it as `meta.plan_level` and `meta.plan`, and `--plan` prints the whole
  ladder without starting. A prompt longer than the context returns HTTP 400
  `context_length_exceeded`.
- **Desktop reserve.** On Windows (WDDM) and WSL 2 the plan keeps a reserve for what Windows adds
  while the server runs: an 8th of the card, at most 4 GiB, when the card drives the display (a
  32nd, at most 1 GiB, headless: a card with no monitor attached, such as a second GPU or a
  server's); on a GPU sharing the host's memory (GB10, Jetson) an 8th, at
  least 4 GiB. It is given up only by a survival rung or a plan that fits nothing else, both with
  a warning, and by the options that keep none: the reserve belongs to an automatic KV pool, so an
  explicit `--kv-capacity` keeps none, and so does an explicit `--max-context` with
  `--max-concurrency 1` (the pool is then that one context). When the reserve
  alone limits the plan, the startup warns and names the option that gives it up, for example
  `--max-context 50,816 (or --kv-capacity 50,816) gives it up, and the desktop may stall`.
- **KV pool.** `--kv-capacity auto` takes the plan rung's pool, after weights, workspace and
  graphs. One shared pool serves all admitted requests. With an explicit `--max-context` and
  `--max-concurrency 1` the pool is that one context.
- **Concurrency.** `--max-concurrency` (1..8) sets how many requests decode together. Up to
  `--max-concurrency + --max-pending-requests` requests are accepted. Beyond that the server
  answers HTTP 429 `server_overloaded`. A request that waits longer than `--pending-timeout-ms`
  gets HTTP 503 `request_queue_timeout` (on `/v1/messages`: 529 and 504, as Anthropic does). Both
  carry `Retry-After`. A streamed request has its HTTP 200 and event-stream headers sent when it
  leaves the queue to run, so a queue timeout (or a drain) before that is answered with its real
  status and `Retry-After`, as an unstreamed request's is (a proxy can still fail over). A
  failure after that arrives as the dialect's error event (the same code and message) and the
  stream ends.
- **Speculation without a profile.** `--spec auto` speculates with the profile measured for the
  model and GPU (the lab's measured pair for these weights, that of the repository's nearest
  measured quantization, its group's, or a published profile).
  A model without one for this GPU drafts with the drafter it carries at its default (MTP 3, with
  the proposal head when it has one; else DFlash2 or DFlash 7), its watchdog floors raised so a
  configuration that does not pay stops, and the startup log says so; a model without a drafter
  decodes plainly. `--spec mtp` or `--spec dflash` speculates at the default depth. (Qwen4-35B-A3B
  always has a profile: the `*` fallback covers every GPU, so it never takes this path.)
- **Speculation needs room.** With `--spec auto`, an explicit `--max-context`, more than one
  request and the automatic KV pool, the drafter's weights and state come out of the pool. When
  the pool then holds fewer full contexts than `--max-concurrency` and plain decode holds more, the server
  drafts with the model's own MTP head instead when it has one and its pool is priced at least as
  fast as plain decode's over the benchmark's requests, or, where the facts do not price it (today
  Ampere, Turing and Volta cards, which have no round-cost row, and the RTX 5070 Ti, the lab card
  whose own measured record has no step prices), when it holds at least four fifths as many
  contexts (`speculation | fit fallback`), else it
  decodes without speculation and says so in
  the startup log (`speculation | ... decodes plainly`). Single-stream speed can then
  be less than half. Size the server for its load: a lower `--max-concurrency` or `--max-context`
  keeps the drafter, and an explicit `--spec` always keeps it.
- **Prefix cache.** Compatible prompt prefixes are reused automatically, for text and images. Reuse
  state lives in Device memory and in pinned Host memory (`--host-state-slots`, `--host-kv-mib`).
- **System RAM.** Pinned memory cannot be swapped out. The automatic Host tier (8 GiB of KV by
  default) takes at most half of what the host can still pin: the available memory minus
  max(4 GiB, an eighth of the RAM), at most three fifths of the RAM, divided among the host's GPUs.
  It shrinks by itself on a smaller machine; `--host-kv-mib` and `--host-state-slots` set it
  (an explicit size the host cannot pin refuses the start). A host table comes first: Qwen4's
  engram table, 11.5 GB in the GGUF (21.8 GB in NInferno's own FP8 conversions), is pinned whole
  when it lives in RAM (`--host-table`), at load, after the download and conversion. The plan
  checks it against the RAM this machine can pin now: short, `auto` keeps the table on the GPU at
  whatever context fits there, and a start that can only place it in RAM is refused before the
  download with the numbers (`--plan`: `host_ram_short`); the start checks again before it pins
  ([#1373](https://github.com/Brontir/NInferno/issues/1373)). For Qwen4
  from the GGUF, 32 GB of RAM is the recommended minimum
  ([Qwen4](../README.md#qwen4-35b-a3b)).
- **Does not fit?** Try a smaller quantization, a lower `--max-concurrency`, a shorter
  `--max-context`, or a smaller `--prefill-chunk`. The refusal message names options that fit.
- **Requests with images or video** need `--vision`. Without it they fail with HTTP 400
  `vision_disabled`.

Details and worked examples: [reference](reference/serving.md#13-execution-behavior).

### Serving several users

An example: 8 people use one RTX 5090 through the OpenAI API, from a Linux machine whose card drives
no display.

```bash
ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --with-drafters \
  --max-concurrency 8 --max-context 32768 \
  --host 0.0.0.0 --api-key-file ~/.ninferno-key
```

This is the measured busy-server setting: 1,624 tok/s over 8 short chats, against 1,356 with
`--spec none` ([measured](performance/runs/rtx5090/qwen3.6-35b-a3b.md)).

- **Context per request.** With `--max-context 32768` each of the 8 requests has 32,768 tokens of
  its own (prompt, history and answer together): the plan holds 32,768 tokens x 8 contexts.
  Without `--max-context`, each request may grow to the model's own 262,144 tokens, but all 8 share
  one pool of 596,992 tokens: about 74K each when all 8 are long. When the pool runs short, the
  request admitted last pauses and resumes later; its stream does not break. (Plan estimates for an
  RTX 5090 under Linux with no display; the start decides and logs `plan | ...`.)
- **How to choose it.** Take the longest conversation one user needs, and check that 8 of them fit
  before you download anything:
  `ninferno-serve unsloth/Qwen3.6-35B-A3B-GGUF --quant UD-Q4_K_M --max-concurrency 8 --max-context 32768 --plan --no-load`
  (add `--plan-device "RTX 5090"` to plan for a card you do not have here). The `plan |` line says
  `x 8 contexts` when every request has its own; a smaller number (`x 4.7 contexts`) means they
  share.
- **On a Windows desktop** (the card drives the display) the [desktop reserve](#memory-context-and-concurrency)
  leaves less: the same command plans 32,768 tokens x 4.7 contexts, fewer than the 8 requests, so
  the pool rule (below) may turn speculation off there. Use `--max-context 16384` on a Windows
  desktop: it plans 8 contexts of 16,384 tokens.
- **Speculation at 8 requests.** `--spec auto` keeps drafting under load, less deep: the load table
  sets the depth by how many requests decode at once (`L:D`: from `L` requests, at most `D` tokens;
  `D` = 0 is off). Two things can turn it off: a load table with a 0 at your load, and the pool rule
  above (with an explicit `--max-context`, when the pool beside the drafter holds fewer full
  contexts than `--max-concurrency` and plain decode holds more). `--plan --no-load` prints the
  table for this example as `load 2:3,9:0, at 8 streams depth 3`: 7 tokens deep for one request,
  3 from two; the table itself never turns it off within 8 requests (headless Linux; on a Windows
  desktop at 32K the pool rule still can, as above). Read what the start decided in its log:
  - `speculation | ... | load L:D,...`: the table in force;
  - `speculation | serves <config> (<selection>) | fallback <fallback> | <reason>`: what runs
    (`plain` when nothing drafts);
  - a warning `speculation | --spec auto (<drafter>) leaves the KV pool N of 8 full contexts ...; plain decode holds M ...`:
    the pool rule turned it off. A shorter `--max-context` (or a lower `--max-concurrency`) keeps
    the drafter.

  `GET /v1/models` shows the same as `meta.speculation`.

## Authentication

Pass `--api-key VALUE`. Clients then send `Authorization: Bearer VALUE` (OpenAI) or
`x-api-key: VALUE` (Anthropic). Other users of the host can see command lines, so prefer
`--api-key-file PATH` (a file holding the key alone, on one line) or the `NINFERNO_API_KEY` environment variable.

```bash
curl http://127.0.0.1:8080/v1/models -H 'Authorization: Bearer local-secret'
```

- `GET /health` needs no key, and with `--cors` neither do CORS preflight requests; `/props` and
  `/metrics` do.
- An empty key is refused at startup.
- Browsers: without `--cors`, requests that carry an `Origin` header are refused with HTTP 403.
  curl and the official SDKs send none.

## Health, shutdown and logs

- `GET /health` returns `{"status":"ok"}` while the Engine accepts work, and 503 after an
  Engine-wide failure.
- SIGTERM or SIGINT starts a drain: new generation requests (every POST and DELETE) and `/health`
  get 503 while running requests finish; other GET requests are still answered, for at most `--drain-timeout-ms` (default 60000). A second signal stops at once.
- After an Engine-wide failure (for example a lost GPU) the server drains and exits with status 1.
  Run it under a supervisor that restarts on failure (systemd `Restart=on-failure`, a Docker
  restart policy).
- At the drain timeout, a request still running without streaming is answered 503
  `server_draining`; a stream stops.
- At start the server checks the release manifest once in the background and logs a newer release;
  `NINFERNO_UPDATE_CHECK=0` turns that off, `NINFERNO_UPDATE_URL` names another manifest.
- Every OpenAI response has an `x-request-id` header. Anthropic responses use `request-id`. Both take
  the client's own `X-Request-Id` when it is a plain token.
- Logs go to stderr, one line per event, with a throughput summary every 5 s
  (`--log-stats-interval-ms`). They never contain prompts or generated text.
- `--request-log-jsonl FILE` writes one JSON record per event for measurement. The format is in the
  [logging reference](reference/serving.md#12-logging-and-metrics).

## Troubleshooting

**Where the log is.**

- `ninferno-serve` writes its log to stderr only, no file (`--request-log-jsonl FILE` adds a
  request log you name). Keep it with `2> serve.log`, or `journalctl` under systemd.
- A model started from the [local page](ui.md) has no log file either, on Linux or Windows: the
  page keeps the last 2,000 lines of each model's output and shows them with the model.
- Windows: the installer, the tray launcher and the updates write
  `%LOCALAPPDATA%\NInferno\setup.log`.

**What the startup lines say.** Each decision is one line:

- `quant | ...`: the GGUF quantization fetched without `--quant`, and why;
- `choice | KV ..., activations ..., state ...: <why>`: the KV cache and the activations chosen;
- `plan | rung k of N: ...`: the context, KV pool and cached states that fit, and what the rung
  above would need;
- `speculation | ...`: the drafter, its depth and the load table (`L:D`) it runs.

**Narrow it down.** Restart with one thing changed, and see whether the problem goes:
`--spec none` (no speculation), `--activations exact` (no encoded activations), a shorter
`--max-context` or `--max-concurrency 1` (memory). `--plan --no-load` shows the plan without
loading anything.

**Open an issue** at [GitHub](https://github.com/Brontir/NInferno/issues/new/choose) with:
`ninferno-serve --version`, `nvidia-smi`, the exact command (or what you clicked on the page), the
model id and quant, the startup log from the first line through the failure (`--log-level debug`
adds detail), and, for wrong output, the request. Logs hold no prompts or generated text.

## More

[Serving reference](reference/serving.md):

- [Model sources and first start](reference/serving.md#1-model-sources-and-first-start)
- [Startup configuration](reference/serving.md#2-startup-configuration)
- [Speculative decoding](reference/serving.md#3-speculative-decoding)
- [Endpoints and transport](reference/serving.md#4-endpoints-and-transport)
- [Chat Completions](reference/serving.md#6-openai-chat-completions)
- [Prompt caching](reference/serving.md#7-openai-prompt-caching)
- [Responses](reference/serving.md#8-openai-responses-core)
- [Anthropic Messages](reference/serving.md#9-anthropic-messages)
- [All options](reference/serving.md#11-server-options)
- [Logs and metrics](reference/serving.md#12-logging-and-metrics)
- [Execution behavior](reference/serving.md#13-execution-behavior)
- [Error codes](reference/serving.md#error-codes-summary)

Related: [CLI guide](cli.md), [performance](performance/README.md),
[weight conversion](weight-conversion.md).

## Cache hints from a router

With `--trust-cache-hints`, a router in front of the engine may say what it expects of a thread in
a request header (#338):

```text
x-ninferno-cache-hint: session=<hex>; retain=drop; ttl-ms=120000; next=0.93; turns=12.4; gap-ms=8000; gap-p90-ms=32000
```

`retain=drop` makes the request's cached state the first to go; `retain=normal` changes nothing.
`retain=keep` with a `session` and a `ttl-ms`, under `--cache-keep-tokens N`, gives the thread's
cached state the live-session weight, however long the thread is silent (any other loses weight once
it has been silent for longer than its usual pause): the kept threads together hold at most N
context tokens (at their last turn's end), and past that the oldest kept falls to the private weight
first. A kept thread that sends no new turn within its `ttl-ms` (at most an hour) of its last turn's
end falls to the private weight too, its session still found by a later turn; while a turn of the
thread is prepared, queued or running, its deadline does not pass. The server keeps that
clock; the cache's own decisions read none. Without the budget, a session or a ttl, `keep` is
granted as `normal`, and so on a request with a session of its own (a stored Response already
has the live-session weight) or one that does not advance its thread (`store: false`). The other fields are read and
not yet weighed; unknown fields are ignored. A malformed hint is none, never an error. The response
says what was granted in `x-ninferno-hint-applied` (`keep`, `normal`, `drop`, or `none` when hints
are off or the hint is malformed: a bad value of a known field, a field without a name, a field
named twice), for a request that carried the header and reached the engine (a request refused while
parsing has nothing granted). Without the flag the
header is ignored: on an engine any client reaches directly, it would let a client pin its own state.

Under the same flag every finished answer reports what its turn found, for the router to learn
whether a hint helped: the server's instance (the request log's `server_instance_id`; a restart
empties every cache), how the prompt was reused, the prompt tokens reused and computed, the queue
wait and the prefill time. A rendered answer carries them in headers (`x-ninfer-instance`,
`x-ninfer-reuse-path`, `x-ninfer-reused-tokens`, `x-ninfer-computed-tokens`,
`x-ninfer-queue-wait-ms`, `x-ninfer-prefill-ms`); a stream ends with an SSE comment frame, which
clients ignore:

```text
: ninfer {"placement":{"instance":"serve-4242-1762190000000000","reuse_path":"private_endpoint","reused_prompt_tokens":35279,"computed_prompt_tokens":17,"queue_wait_seconds":0.011,"prefill_seconds":0.066}}
```
