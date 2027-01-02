# HTTP serving reference

Full reference for `build/apps/ninferno-serve`. The short guide is [serving.md](../serving.md).
For the exact option contract, run `./build/apps/ninferno-serve --help`. Per-GPU and per-model speeds
are in the [performance matrix](../performance/README.md).

`ninferno-serve` loads one model, a `.ninferno` file produced by conversion from the original
Hugging Face checkpoint. It exposes OpenAI- and Anthropic-compatible HTTP endpoints over one
resident NInferno Engine on one NVIDIA GPU (Volta `sm_70` through Blackwell `sm_120`; NVFP4 weights
run natively on `sm_120` and on slower generic kernels elsewhere). NInferno publishes no prebuilt model files: every model is converted
from its original checkpoint, which the server does on first start.

Contents:

1. [Model sources and first start](#1-model-sources-and-first-start)
2. [Startup configuration](#2-startup-configuration)
3. [Speculative decoding](#3-speculative-decoding)
4. [Endpoints and transport](#4-endpoints-and-transport)
5. [Models endpoint](#5-models-endpoint)
6. [OpenAI Chat Completions](#6-openai-chat-completions)
7. [OpenAI prompt caching](#7-openai-prompt-caching)
8. [OpenAI Responses Core](#8-openai-responses-core)
9. [Anthropic Messages](#9-anthropic-messages)
10. [Authentication, CORS and exposure](#10-authentication-cors-and-exposure)
11. [Server options](#11-server-options)
12. [Logging and metrics](#12-logging-and-metrics)
13. [Execution behavior](#13-execution-behavior)

## 1. Model sources and first start

```bash
./build/apps/ninferno-serve Qwen/Qwen3-1.7B            # or org/name@revision
```

The model argument is one of:

| Argument | What happens |
|---|---|
| a `.ninferno` file | served as is |
| a Hugging Face checkpoint directory or a GGUF file | converted once into `<dir>/.ninferno-cache/` (where `<dir>` cannot be written, such as a read-only disk: into `$XDG_CACHE_HOME/ninferno/converted/<key>/`, else `~/.cache/ninferno/converted/<key>/`, `%LOCALAPPDATA%\NInferno\converted\<key>\` on Windows, one `<key>` per model directory), again when its files change |
| a hub id (`org/name[@revision]`) | fetched, converted, cached (below) |

A hub id is fetched into the Hugging Face cache (`$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
`$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`). It is converted with the official recipe (dense and MoE decoders as
published; `--recipe NAME`, or `--quant LABEL` for a GGUF, names another) into
`<cache>/models--org--name/ninferno/<commit>/`. The drafters that the model or the official registry
declares are converted with it. Later starts reuse the result. Nothing else on the machine is
searched.

- `$HF_TOKEN` authorizes gated and private models; it is sent only to the hub.
- `HF_HUB_OFFLINE=1` uses the cache only.
- A branch or tag's commit and files and its model card (the hub's API) are kept in
  `<cache>/.ninferno-revisions/`
  for a day (`NINFERNO_HUB_REVISION_TTL` seconds; `0` keeps none): a start within it asks nothing.
  An older answer is asked again with 3 s to connect and start answering, and stays in use (one
  `hub | ...` line, then no wait for an hour) when the hub is slow or unreachable; a refusal
  (401, 404) is never covered by it. A commit's answer is kept for good. `--refetch` and
  ninferno-ui's moved-branch check ask the hub past a kept answer.
- The served model id is the hub id.
- `--prepare-only` fetches and converts what a start with the same options takes on this machine's
  GPU (for a GGUF repository without `--quant` the same quantization, with the same drafters), then
  exits. It holds nothing on the card while it does. On a machine without a GPU it takes the fetch's
  default file, and drafters only with `--with-drafters`: name the quantization there.
- A GGUF hub model's separate drafters (a separate download: Gemma 4's assistant, a Qwen DFlash
  drafter) are an axis of the configuration choice: a start attaches them when the speculation on
  this GPU rests on one (the plan before the download): the choice drafts with it, or the profile
  measured for this card was tuned with it attached (#1462); not otherwise. The `drafters | ...`
  line names that speculation and its measured speed-up, and the attach logs the drafter's
  repository and size before the download. `--drafter-download off` downloads none (a checkpoint's
  included; one whose files are in the cache already is converted all the same), recorded in the
  manifest so that a later start that may download fetches it. `--with-drafters` always
  attaches them, and so does `--spec dflash` or `dflash2`; both require every drafter: one that
  cannot be fetched, converted or attached (offline with no copy in the cache, say) stops the
  start. When only the choice drafts, such a drafter is a `WARN` line instead. It names the
  drafter and the reason; for a failed fetch it says how to get the drafter (unset
  `HF_HUB_OFFLINE` or go online, or `hf download` its repository ahead); and the model is served
  without it, with speculative decoding off, so replies are slower. The next online start tries
  the drafter again. Where an earlier start had attached one (an update names another drafter, or
  another format of it), that one keeps serving until the new one can be had, `--with-drafters` or
  not; a `WARN` line names both and the reason. A checkpoint's drafters are attached either way. A quantization once
  converted with them keeps them: a later start reuses that conversion and serves them.

Refusals come before any weight is downloaded. Each says what to do instead:

- an architecture no recipe converts (with the supported list);
- a gated repository without an accepted license and token;
- a repository that does not exist or is private;
- a model whose weights as published exceed the GPU's free memory (with the quantizing recipes that fit);
- too little disk for the download.

### Automatic choices and the startup log

- **Context.** Without `--max-context` the free GPU memory picks the first rung that fits of a
  declared [plan ladder](#automatic-context-selection): the model's own context
  (`max_position_embeddings`) for every slot at the top, then steps of about 4.2 % each. The KV
  capacity is the rung's (`auto`). A Qwen3.5 checkpoint whose `config.json` carries YaRN (`rope_type` `yarn`, as Qwen
  documents it for long contexts) keeps it through conversion: the model's context is then
  `original_max_position_embeddings` times `factor` (at most 1,048,576), and `--rope-yarn-factor`
  overrides the factor. Attention reads at most 1,048,576 keys, so a longer `--max-context` is
  refused at startup.
- **Host tier.** Without `--host-state-slots` and `--host-kv-mib`, the Host tier defaults are scaled
  down to half of what the host can pin, divided by the host's NVIDIA GPUs (NVML's count, a MIG
  board's instances counted; `CUDA_VISIBLE_DEVICES` does not change it), so one server per GPU
  started together leaves room for each. A host table placed in RAM (`--host-table`: Qwen4's
  engram, 11.5 GB from the GGUF, 21.8 GB from NInferno's FP8 conversions) is pinned whole while the
  weights load, before the tier is sized, so the tier shares only what is left; a table the host
  cannot pin fails the start. On a 32 GB host with Qwen4's GGUF the tier stays automatic and comes
  out smaller than its 8 GiB default. Servers on one host pin their tiers one at a time (a lock
  in `/run/lock`, `/dev/shm` or the temporary directory) and each sees what the earlier ones pinned.
  The startup line names the share. A pin is served from free pages plus what
  the kernel reclaims of the page cache that `MemAvailable` counts; how much it reclaims depends on
  the kernel and the NUMA layout (recent kernels reclaim it for the pin; some older hosts refuse a
  pin far below `MemAvailable` when the cache is full). An automatic tier that the driver refuses
  is halved until it pins. An explicit `--host-kv-mib` / `--host-state-slots` is never cut: past
  what the host can pin now (what is available less 4 GiB or an eighth of the total, whichever is
  more, and at most three fifths of the total) the start is refused before anything is pinned, and
  the error names the most that fits. If the driver refuses a smaller one, the error names MemFree,
  Cached and the free pages above the kernel's watermarks at that moment, and how to free the cache
  (evict the files' pages with `posix_fadvise(DONTNEED)` or `vmtouch -e`, or as root
  `sync; echo 1 > /proc/sys/vm/drop_caches`).
  The weights themselves are read with `O_DIRECT` on local disks and leave no page cache. The
  state count is `max(8, 2 * private continuations)` (an endpoint
  and an edit point for each conversation).
  Beyond the tier the server pins one state's size more for each request it serves at once
  (`--max-concurrency`), two at least, 0.5 GiB for eight requests of Qwen3.5 9B with its DFlash drafter: room for
  copies of the states that move there next, so that no request waits for them. They come after the
  tier and never make it smaller. Where the host cannot spare them under the same limit, the server
  makes do with fewer, or none, and starts all the same.
- **Pages of the page-locked memory.** The GPU reads the experts of `--expert-offload`, a host
  table and the Host tier out of page-locked host memory. On Linux the server makes that memory
  itself and has the driver lock it, in pages of 2 MiB while the host has such pieces free. The GPU
  reads those as fast as the driver's own pages of 4 KiB or faster, up to twice as fast: Gemma 4
  26B UD-Q4_K_XL with an expert cache of 3 GiB writes 80 tokens a second on an RTX 4090 where it
  wrote 44, on PCIe 3.0 it stays as it was. The startup log says how much there is of both
  (`host memory | 22.6 GiB page-locked for the GPU, 22.5 GiB of it in pages of 2 MiB`). Making a
  large page takes the kernel long where the free memory lies in small pieces, so past a limit the
  server makes the rest small and the start does not wait. More of them come after a restart of the
  machine, or as root after
  `sync; echo 1 > /proc/sys/vm/drop_caches; echo 1 > /proc/sys/vm/compact_memory`. There are none
  where `/sys/kernel/mm/transparent_hugepage/enabled` says `never`, and none on Windows.
  The experts and the table come straight from the disk at every start, and the page cache gives up
  what it held of them. On a slow disk (15 GB at 0.5 GB/s take 30 seconds) `--artifact-io buffered`
  reads them through the cache instead, where a second start finds them.
- **Log lines.** The startup log states each choice (`context | ...`, `plan | rung k of N: ...`,
  `capacity | ...`, `context cache | ...`).
- **Sampling source.** Every generation response names where its default sampling comes from in
  `x-ninferno-sampling-defaults`: `generation_config.json`, `transformers defaults`, or the family's
  presets, plus server flags such as `--greedy`.

### Kernel warm-up

Before an automatic choice measures the free GPU memory, the server loads the kernels its plan can
choose for this model (`kernel warm-up | ...`). CUDA loads a kernel's code into GPU memory at its
first launch, and a kernel with a larger stack frame grows the local memory the driver keeps for
every resident thread. Neither is given back.

- A probe engine with the plan rung's concurrency, speculation, KV formats and prefill chunk runs
  one request of one token with its decode round. Then it takes a prompt of every width class up to
  the chunk, without running it: the stream records the prefill as CUDA records a graph, the server
  reads the kernels from the recording and drops it, loads their code and raises the stack limit
  to their largest frame. The probe captures every decode graph class at the rung's context. The
  rung is then chosen again on the free memory left, with all of that measured: the first rung of
  the same prefill chunk that fits, higher than the selected one where the allowances kept too
  much. A higher rung's graphs are captured once more, and from there the plan only moves down.
- The warm-up starts the CUDA stack limit from zero. It ends at the largest stack frame among the
  kernels of the plan, instead of the driver's 1 KiB default for every resident thread.
- The log line names the memory this keeps: kernel code, the stack, and the memory of the probe's
  CUDA graphs. The driver keeps the graphs and the served graphs take them again, so the check after
  it reserves no separate graph allowance (the selection before it kept the planner's bound, and
  for the warm-up 64 MiB of code and the card's stack). The line also gives the limit, the frame
  the plan kept memory for, the driver's default, and the warm-up step that raised the limit last.
- Pinning the context cache's Host tier takes GPU memory too (the driver's page tables for the
  pinned bytes, about 2 MiB per GiB). The warm-up pins buffers of the Host tier's sizes once,
  measures the cost, and the check reserves it (`Host tier pinning takes ...`).
- Every start does this anew, so no start depends on an earlier one. Recording the widths takes
  half a second (Qwen3.8 27B on an RTX 4070 Ti SUPER); running them took 32 s. The first requests
  find the code of their kernels loaded.
- With `--dense-tune` the prompts run, as the tuner times them.
- Only an automatic choice needs the warm-up: with `--max-context`, `--kv-capacity`,
  `--prefill-chunk` and `--device-state-slots` all given, the ladder has one rung, which fits or
  is refused.

## 2. Startup configuration

See [CUDA synchronization](../cli.md#cuda-synchronization) for the shared `--cuda-sync` option
and [decode round pacing](../cli.md#decode-round-pacing) for `--decode-steps` and `--decode-wait`.

```bash
./build/apps/ninferno-serve models/qwen3_8_27b_nvfp4.ninferno \
  --host 127.0.0.1 \
  --port 8080 \
  --max-context 240000 \
  --kv-capacity 240000 \
  --max-concurrency 2 \
  --kv-dtype fp8 \
  --device-state-slots 2 \
  --host-state-slots 8 \
  --host-kv-mib 8192 \
  --spec mtp --draft-tokens 3 \
  --lm-head-draft \
  --preserve-thinking
```

This example uses Qwen3.8-27B NVFP4 with a long-context FP8/MTP3 profile.

- Each request has a 240,000-token logical ceiling. A shared 240,000-token Main Text KV pool serves
  admitted requests. Either request may use the full capacity when running alone. Two requests run
  concurrently when their complete reservations fit.
- With `C=2` and two extra Device checkpoint slots, the process owns two active StateImage
  guarantees plus a global pool of two Device-resident checkpoints. Eight pinned Host State slots
  and 8 GiB of pinned Host KV retain inactive continuations under Device pressure. Active request
  capacity is two.
- Other converted models use the same command shape with their own path. For 35B-A3B DFlash,
  replace the MTP selection with `--spec dflash --draft-tokens 5 --lm-head-draft`.
- Qwen3.8-27B artifacts with DFlash2 companion weights also support
  `--spec dflash2 --draft-tokens N`, with `--lm-head-draft` optional. DFlash2 accepts draft counts
  1..15 and supports the same sampling, concurrency, prefix reuse, and image/video request
  surfaces. It may stay combined with `--vision`.

The MTP3 profile above is a conservative example, not the fastest setting. A greedy
single-request sweep over a mixed corpus found these fastest:

| Model | Fastest |
|---|---|
| 35B-A3B | DFlash K=5 |
| Qwen3.8-27B with DFlash2 | DFlash2 K=11-15 |
| Qwen3.8-27B without DFlash2 | MTP K=5 |

The optimum per task and its limits are in the
[CLI guide](../cli.md#choosing-the-backend-and-draft-count). Under concurrency `--spec auto` bounds
these depths per decode step ([section 3](#3-speculative-decoding)).

### Build manifest

`ninferno-serve --build-manifest` (the first argument; any other argument is ignored, except that
`--help` or `-h` anywhere prints the usage instead, as for every command) prints what this binary
holds of the generic GEMM kernels, as JSON, and exits. It needs no GPU and reads no model. The
document:

- `build`: the decision fingerprint's build section as strings (`version`, `git_commit`, `arch`,
  `arch_specific`, `cuda_architectures`, `embed_ptx`, `nvfp4`, `cudart`).
- `arch`, `arch_specific`, `native_nvfp4`: the architecture the tree compiles for, whether its
  target is architecture- or family-specific, whether the NVFP4 kernels are in it.
- `volta_cutlass`: whether Volta's CUTLASS prefill is in it; on a build without tensor `mma.sync`
  it is what the tiled route's first schedule runs for the formats without a tile of their own
  (the later schedules omit those formats), so without it they are among the first schedule's
  `omitted_formats` too.
- `cuda_compiler`, `cxx_compiler`, `cuda_architectures`: the compilers that built it ("NVIDIA
  13.4.92", "GNU 15.2.0") and the CMake architecture list.
- `families`: each kernel family (`rmma`, `w4a4`, `tiled`, `w4a8`, `staged`, `nvfp4t`, `r8`,
  `ggml_mmq`, `ggml_vec`, `ring`, `i8`, `scalar`), its declared schedules in order, each with `route` (the
  route-table name), `compiled` (whether the binary holds its kernel), `only_formats` (when the
  kernel is compiled for these formats alone) and `omitted_formats` (formats this build has no
  kernel of it for: a decoder without that tile, or a tile past the build's shared memory;
  `"<format>@k128"`: at K a multiple of 128 only).
- `r8_verify_formats`: the formats with R8's verify-width form.

Formats are named as in the route tables (`q4k`, `nvfp4`, ...). What a GPU can run of it (its
instructions and shared memory) is the start's to decide; the manifest says what the build has.

### Model id

When `--model-id` is omitted, the server advertises and accepts the artifact's `metadata.name`,
falling back to its file name when no name is stored (a model served from Hugging Face goes by its
hub id). An explicit `--model-id` is a public
HTTP alias override. It does not select or alter model execution.

### Vision

Vision is disabled by default. Its weights and Vision-specific unified-workspace extent are not
allocated, and media requests and token-count requests that carry media fail with HTTP 400
`vision_disabled`. Add `--vision` when the server must accept image or video input. A later request
cannot enable a capability omitted at startup. The artifact need only contain the Text backbone and
the optional components selected for this process.

DFlash and DFlash2 on a Qwen model can be combined with `--vision`. Each accelerates
generated-text decode after multimodal prefill. Vision encode and prefill stay outside speculative
acceleration.

### Explicit speculation flags

Speculative residency is frozen by `--spec mtp|dflash|dflash2` and its depth. Omitting `--spec`
runs the model's profile, as `--spec auto` ([section 3](#3-speculative-decoding)). `--spec none`
loads no speculative backend.

Without `--draft-tokens`, an explicit `--spec` drafts at the depth the model's profile runs that
backend with on this GPU, else at 3 for MTP and 7 for DFlash and DFlash2. The startup log names the
depth and where it came from. `--lm-head-draft` additionally loads the optimized proposal head.
`--drafter DRAFTER.ninferno` names a drafter artifact.

### Sampling defaults

The Engine selects sampling defaults from the loaded architecture and the request's resolved
thinking mode.

| Model | Mode | temperature / top-p / top-k / min-p / presence penalty |
|---|---|---|
| Qwen3.6-27B, Qwen3.8-27B | thinking | `1.0 / 0.95 / 20 / 0 / 0` |
| Qwen3.6-27B, Qwen3.8-27B | non-thinking | `0.7 / 0.80 / 20 / 0 / 1.5` |
| Qwen3.6-35B-A3B | thinking | as above, but presence penalty `1.5` |
| Qwen3.6-35B-A3B | non-thinking | as the 27B models |

Frequency penalty is `0` for all registered presets. Precedence, lowest to highest: registered
values, process flags, request fields. `--greedy` finally forces temperature `0`.

### Context cache capacity

For `C=--max-concurrency` and `H=--device-state-slots`, total Device StateImage capacity is `C+H`.
`C` slots guarantee active requests. `H` is a global checkpoint pool.

- Omitted, `H` is automatic, at most `2C` (three states a request, so an agent's tool loop keeps its
  turn closure and its endpoint while other requests run).
- The plan ladder steps it: the second state of each slot gives way before any KV, the first after
  the pool is down to one context and before the context shortens (down to one, or none when the
  Host tier keeps states).
- Host State and Host KV are independent startup-fixed pinned-memory capacities. Host KV is shared
  by Main and the selected Backend pool and is consumed in physical page extents.
- `--no-prefix-reuse` selects root-only Engine mode. It cannot be combined with any of the six
  explicit context-cache capacity flags (`--device-state-slots`, `--host-state-slots`,
  `--host-kv-mib`, `--max-private-continuations`, `--max-shared-prefixes`,
  `--max-long-anchors-per-continuation`), including zero-valued ones.

### Context-cost presets

Context-cost coefficients resolve once at startup from generic defaults, the compiled machine of
the device's GPU class, and optional transfer or prefill entries from `--context-cost-presets FILE`.
A machine is keyed by a GPU class key (`gb202:170sm`, `gb202`, `sm120` or `*`) and found along the
device's class chain, never by the name the driver gives the card. The compiled machines are keyed
by the boards they were measured on (RTX 5090 `gb202:170sm`, RTX 4090 `ad102:128sm`, RTX 3090
`ga102:82sm`, RTX 2080 Ti `tu102:68sm`); a board whose chain names none takes the machine of the
nearest measured board within the carry distance of measured data, as measured (an RTX 4090 D the
RTX 4090's), and a farther board, or one of another instruction set, the generic defaults. Prefill
entries match the machine and a signature derived from the actual Text/Vision configuration,
bindings and Uses; a new representation without a matching measurement uses the machine's class
prefill, else the generic one. A malformed file, or one of an older schema (`schema_version` 4
keys a machine by `gpu_class`), aborts startup. The operational context-cost record and JSONL
`server_start` (`engine.context_cost`: `transfer_source`, `prefill_source`, `gpu_class`, `machine`,
`prefill_signature`, `preset_path`) identify the selected source (a carried machine's `machine`
adds the board distance: `carried from ad102:128sm at 0.17`). The decision fingerprint records the
machine as `sources.context_cost.machine` (`own <key>`, `carried from <key>` or `generic`) and the
two sources as `sources.context_cost.transfer` and `sources.context_cost.prefill`; a carried
machine that still prices the transfer or the prefill is the taint `carried_context_cost` (one an
external entry replaced entirely is not).

## 3. Speculative decoding

### `--spec auto` (the default)

`--spec auto` runs the speculation the model came with for this GPU: the tuned profile that
`ninferno-convert` attached (see the [CLI guide](../cli.md)).

- A GPU class nobody tuned runs the `*` profile, taken from one tuned class. Its portable choices
  are the shallowest configuration within 2% of the best over the tuning corpus (a deep draft's win
  depends most on the GPU's cost of verifying it).
- Every choice is judged over the whole corpus mix, never per prompt type: code, mathematics and
  prose keep their proportions, and thinking counts for as much of the tokens as it takes in the
  model's chats, 37 % for gpt-oss and 62 to 78 % for the other models that think by default
  (DECISIONS 346). It counts for nothing where the model's template does not think by default
  (Gemma 4) or the server runs with `--no-thinking`. The startup log and `--plan` name the share:
  `chats taken to be 65 % thinking (measured on ...)`.
- The server cannot know at its start that every client will switch thinking off in its requests.
  If yours do, start it with `--no-thinking`: the drafter and its depth are then chosen for answers
  alone. A request may still ask for thinking.
- The server loads the drafter of the profile's default for its thinking default, with that
  choice's proposal head. It captures CUDA graphs for every depth the profile's choices use with
  that drafter.
- `--spec-select fixed` runs that configuration for every request. `--spec-select thinking` runs
  per request the profile's thinking or non-thinking default, by the request's own thinking flag.
- Without `--spec-select` the profile's measurements decide (`product::per_request_pays`): per
  request where the requests of the other thinking flag would gain at least 3 % at their own
  configuration (above the 1.8–2.3 % the measurements spread), else fixed. On the lab's pairs only
  Ada's 9B DFlash differs (15 drafts with thinking, 7 without): with thinking on by default the
  requests without it lose 2 % at 15 (fixed serves), with it off those with it lose 16 % at 7 (per
  request serves).
- Requests of different depths share batches. A step verifies at the deepest request's depth, each
  request drafting at that launch's width (a request that names its depth drafts at most that
  depth, below).
- A choice that needs another drafter runs the default configuration, and the startup log says so.
- A request may name its own draft depth in the `"ninferno"` extension object (Chat Completions,
  Responses and Messages alike), under `--spec auto` and an explicit `--spec` alike:
  `"ninferno": {"draft_tokens": K}`.
  - `0` decodes that request plainly. `1` up to the deepest depth the server captured at startup
    drafts K tokens a round and verifies no copies (`--ngram-draft-tokens`). A deeper K, or
    any K above 0 on a plain server, is HTTP 400 (`draft_depth_out_of_range`) before any work; K
    outside 0..15 or another member is HTTP 400 (`invalid_draft_tokens`, `unknown_parameter`).
  - Its watchdog floor is the one measured at depth K (the highest among the profile's entries at
    K, else interpolated between the measured depths around it); a tripped request steps down
    through the profile's shallower depths. Without a profile it takes the engine's floor and the
    explicit `--spec`'s step-down depths below K.
  - The request drafts at most K tokens a round, in a mixed batch too, so the K it reports is the K
    that ran (`timings.draft_n` is at most K times `rounds`). A K the server did not capture verifies
    in the next captured window above it, and so does a K that shares a step with a deeper request:
    `wide_rounds` counts those rounds, in which the request still drafted only K. Its speed is not
    that of a server started at K. `--spec-load` bounds still cap the depth of a busy step, and a
    prompt past the profile's `context_limit` still decodes plainly.
  - Under greedy `exact` decoding the output is the same as without it (the target verifies every
    token); only the speed changes. The request record and `timings.speculation` show
    `selection: request`.

### Break-even floor

A request whose acceptance falls below its configuration's break-even floor stops drafting while
the others keep speculating. It verifies without drafts in their launches (one launch per step
instead of a second, plain one beside it), while the stopped requests' verify columns (their count
times the launch's width) stay within 16. It decodes plainly beyond that, or once no request of a
step drafts.

The floor is a break-even against plain decode of one request. While another request of its step
keeps drafting, the step's speculative launch runs anyway, and a request that stopped would get one
token from each round without making it shorter. A request below its floor therefore keeps drafting
while another one does (`shared_trip_deferrals` counts such verdicts). It stops when it drafts alone,
and the requests of a step stop together once each of them is below its floor. `--spec-shared-floor F`
stops a request earlier, below `F` tokens per round; `0` stops it at its own floor.

### Bounds under load

The C=1 choices are too deep for a busy server. A step's verify cost grows with its rows times the
depth plus one, while plain decode of several rows already reads the weights once for all of them.
The profile therefore bounds speculation under load, in its `load` table.

- **Pricing.** The server prices the table at startup, for every profile: the joint verify of C
  requests on this card's rates (its bandwidth, int8 rate and launch cost) from the artifact's own
  round facts (the bytes and parameters of the target, the drafter and the head it reads), then
  at each count the depth that gains most there, each count on its own: a deeper depth may serve
  a higher count again (a verify that fills its tiles there: `2:2,4:3,...`), and from the first
  count where no depth gains the rows decode plainly. A startup note gives the table and its
  numbers ("load bounds 2:3,5:2,9:0 from the joint verify's price on this card ..."). Where the
  facts price nothing at two requests for any choice the server runs (a DFlash drafter's block), the table measured for this GPU
  class bounds it, and the note says so. A GPU
  without rates in the facts table, or an artifact whose facts cannot be read, runs its class's
  measured table where there is one, else speculates for one request only, and a note says why.
  Volta is such a GPU for good: every discrete Volta board is the GV100 chip, so no second card
  ever fits it a rate. Its class tables were measured on the lab's Quadro GV100 (DECISIONS 111: Qwen3.8-27B,
  Qwen3.5-9B, Gemma 4 26B and 31B, Nemotron 3.5 Lightning, Qwen4-35B-A3B), and a Tesla V100 runs
  them too; a model with no gv100 table speculates for one request only. `ninferno-serve spec-load-exam` prints the lab's measured
  tables beside the priced ones.
- **The drafter under load.** A model with more than one drafter priced on the card (an MTP head
  beside a DFlash drafter) serves, with `--max-concurrency` of 2 or more, the one that gains most
  over the loads the server runs (1, 2, 4, ... requests and `--max-concurrency`), each at its own
  table: the configuration choice's default drafter (`choice.drafter_default`, with each option's
  `drafter_load_price` in the `--plan --json` output). One request at a time keeps the profile's
  choice. The Engine runs one drafter for the whole server, so the load table bounds depths only.
- **Measuring.** `ninferno spec-tune <artifact> --load 2,4,8` measures a table, loading the model
  once per candidate bound. `--kv-dtype` and `--sliding-kv-dtype` set the storages the cells run,
  as the server's flags do: a tune for loads the server serves at FP8 KV and FP8 rings names both
  (#1604: Gemma 4 31B at C=8 on an RTX 3090 and an RTX 4090 fits only so). A concurrency it cannot
  decide leaves the table marked `load_partial`. It decodes greedy with thinking off unless
  `--temperature` and `--thinking` say otherwise, times each cell over two corpus passes, takes the
  fastest bound per load and reports a load whose lead is inside the passes' spread. Its depth never rises with load: per-load
  choices that do are noise, and the table takes the non-increasing bounds with the least summed
  loss instead. At an unclear load a bound inside the passes' spread costs nothing, so the table
  keeps the depth of the load before rather than step down on noise, and among equal losses the
  table with the fewest depth changes wins (DECISIONS 115, revised for #1521).
- **Local tunes.** A maintainer's own tune runs only when named: `--spec-profile TUNE.json` (one
  left beside the artifact is not read, and a startup note says so). A tune that measured its own
  table with `--load` runs under it; one without is priced as above.
- **Floors of a profile from another GPU.** A profile measured on a similar chip, the `"*"` one or
  a built-in default carries no break-even of this GPU. Each of its watchdog floors is raised to
  the largest the same model measured for exactly that configuration on any GPU (for a model
  measured nowhere, the registry's median for it); a startup note names each one, and nothing is
  timed at startup.
- **Rule.** A decode step of at least `lanes` rows verifies at most `depth` drafts per row. At depth
  0 its rows finish their requests with plain decode. A row cannot resume speculating: its drafter
  state stops with its last round, so a later request reuses its checkpoints from before the
  switch (the turn closure at the prompt's end and long anchors), not its endpoint.
- **Joiners.** A request that joins such a row decodes plainly beside it rather than drafting in a
  second launch. On the RTX 5080 with Muse Glimmer 30B + DFlash and `3:0` at C=3, the last plain
  request beside a newcomer that drafted ran at 35 tok/s, against 50 alone. A joiner does not pass
  this on: once the rows the bound itself turned plain have finished, new requests speculate again
  even beside a joiner that still decodes plainly.
- **Limits.** A step of one row is never bounded, so a lone request runs exactly as the choices
  say. Table entries start at 2 lanes, and no speculating entry follows a 0. Load-capped rounds do
  not count towards a request's watchdog.
- **Fallback tables.** A profile measured without a table takes one whose default drafts with the
  same kind: another artifact's on the same GPU class first, else the `*` profile's for the same
  drafters.
- **Override.** `--spec-load LANES:DEPTH,...` replaces the table (`none`: no bound). It also bounds
  an explicit `--spec`, and needs one.
- **Draft width in a bound.** A speculating bound may also name a DFlash draft width,
  `LANES:DEPTH:block` or `LANES:DEPTH:drafts` (a table entry's `draft_width`). The width resolves
  from a launch's rows: a launch of at least that bound's lanes (and fewer than the next bound's)
  drafts at it, unless `--draft-width` forces one width for every launch. A launch no bound names
  drafts at the Engine's default: `block` for one row and `drafts` from two. `block` computes every
  column the drafter was trained on; `drafts` only the anchor and the round's drafts. Qwen 3.5's
  DFlash drafters run only `drafts`. Under `--spec auto`, a width the served speculation does not
  run (an MTP pick or fit fallback, `block` on Qwen 3.5) is dropped with a note in the startup log
  rather than refused.

### Graphs and workspace

The startup log's `load` field shows the bounds in force. `speculation | graphs` lists each captured
depth with the speculative batch sizes its CUDA graphs cover. For an explicit plan it also gives the
memory reserved for them (an automatic plan's kernel warm-up measures it instead).

- From a bound of 0's lanes on, no speculative graph or round workspace is planned.
- A depth only a bound asks is captured from that bound's lanes. A smaller speculative batch runs
  the next wider depth.
- A depth deeper than every bound a batch of that many rows can meet is not captured for it. With
  `2:3` at C=8, depths 5, 7 and 11 are captured for one row only, and the plan keeps no memory for
  the others.
- One graph serves every stretch of the context whose rounds launch the same kernels. The plan
  counts these shapes for each depth and batch and keeps what the driver takes for one: 2 to 6 MiB
  on cards up to the RTX 40, 1 to 4 on an RTX 50, by its number of kernels. The debug log's
  `memory ledger` names the shapes planned and captured, and a shape the plan does not have is a
  warning at the start.
- A round's workspace and the memory of its columns follow the same batches. A DFlash row that ran
  a wider round alone appends what that round brought in a launch of its own before its first round
  beside others.
- When such a bound's graphs do not fit, each moves to the deepest captured depth within it, and the
  startup log says so.

### When `--spec auto` does not fit

When the choice does not fit on the device at all, nor its fit fallback, the server proceeds in
this order:

1. It narrows an automatic prefill chunk (1024 halved down to 128). Whenever speculation is served
   on a narrowed automatic chunk, a note says which chunk it kept.
2. It tries shallower drafts with the same drafter: one draft shallower, then depth 1, then halving
   between them (a few Engine builds from any depth). It runs the deepest that fits (for a user's
   `--max-context` longer than the tune's, or a card nobody tuned).
3. It tries the model's own MTP head (when the choice drafts with another drafter and the model
   has one), the built-in MTP default with the registry's floors for its depth (nothing is
   timed: [deterministic decisions](../maintainer/deterministic-decisions.md)).
4. Only then it decodes plainly and warns, rather than failing to start.

An explicit `--prefill-chunk` stays as given: the shallower drafts are tried beside it, and the
warning says that an automatic chunk would also have been narrowed. When plain decode does not
fit either, the refusal is plain decode's and says `--spec auto` was refused first.

### Per-request record

The configuration each request ran is in its request-log record (`speculative.config`, `family`,
`selection`, `reason`, `note`, `floor`, `fallback`, `context_plain`, `plain_steps`, `wide_rounds`,
`capped_rounds`, `load_plain`, `watchdog_tripped`, `shared_trip_deferrals`,
`constraint_fallback_steps`)
and in the OpenAI Chat `timings.speculation` object, which also counts the request's `rounds` (each
verified a draft) and `fallback_steps` (target-only steps beside drafting rows after its watchdog
tripped): a request that ran to its limit generated 1 + `rounds` + `draft_n_accepted` +
`fallback_steps` + `plain_steps` tokens. Anthropic messages and OpenAI Responses carry
`config`, `selection`, `reason`, `fallback` and `note` as `usage.ninferno.speculation`, an
extension key strict clients ignore. Every request carries them, also under an explicit `--spec`
and on a server plain since startup:

| Field | Meaning |
|---|---|
| `config` | what the request ran: `dflash:7`, `mtp K=3` (explicit `--spec`), `plain` |
| `selection` | how: `fixed` or `thinking` (`--spec-select`), `explicit` (`--spec`), `startup` (`--spec auto` runs nothing), `request` (the request's own `ninferno.draft_tokens`: `reason` `ninferno.draft_tokens`, `fallback` `none`) |
| `reason` | why that choice, or why the server is plain |
| `note` | what the profile would have run, and the fit fallback's refusal, when there is one |
| `fallback` | the first that applies: `context_plain` (the prompt passed the profile's `context_limit`: plain from the first token), `load_plain` (a load bound of 0), `watchdog_plain` (the acceptance watchdog stopped drafting), `step_down` (the watchdog went shallower), `fit_fallback` (the profile's choice did not fit at startup; a fallback runs), `startup_plain` (nothing that drafts fit at startup), `none` |

`GET /v1/models` shows the startup part before any request (`meta.speculation`), and the startup
log has one line with it: `speculation | serves <config> (<selection>) | fallback <fallback> |
<reason>`. The UI keeps the last speculation warning of a server's log beside it.

### Measured throughput under load

Aggregate decode throughput (tok/s) for 20 requests of 512 tokens at temperature 1.0 with thinking
on. Each cell is plain decode / `--spec auto` without load bounds / `--spec auto` with the profile's
table (in parentheses in the Artifact column).

| GPU | Artifact (table) | C=1 | C=2 | C=4 | C=8 |
|---|---|---|---|---|---|
| RTX 5090 | Qwen3.6-35B-A3B NVFP4 (2:3) | 384 / 508 / 523 | 622 / 622 / 853 | 958 / 807 / 1129 | 1190 / 1069 / 1363 |
| RTX 5090 | Qwen3.8-27B NVFP4 with DFlash2 (2:7,5:5) | 75 / 174 / 178 | 140 / 280 / 309 | 231 / 427 / 451 | 357 / 565 / 633 |
| RTX 5090 | Gemma 4 26B-A4B NVFP4 (2:2,5:3) | 419 / 435 / 435 | 578 / 626 / 728 | 784 / 892 / 1023 | 953 / 1104 / 1297 |
| RTX 5090 | Gemma 4 31B NVFP4 (2:7,3:3,5:5; C=8 ran 5:7) | 79 / 182 / 178 | 147 / 228 / 350 | 220 / 317 / 469 | 378 / 345 / 590 |
| RTX 5090 | Nemotron 3.5 Lightning UD-Q4_K_XL, MTP Q4_0 (3:1,5:2) | 312 / 401 / 402 | 437 / 596 / 582 | 640 / 737 / 758 | 785 / 913 / 918 |
| RTX 5080 | Qwen3.6-35B-A3B UD-IQ3_XXS, DFlash (2:3) | 192 / 289 / 304 | 314 / 400 / 442 | 486 / 442 / 587 | 606 / 494 / 627 |
| RTX 5080 | Gemma 4 26B-A4B QAT UD-Q4_K_XL (2:3) | 246 / 397 / 400 | 375 / 538 / 590 | 517 / 596 / 772 | does not start |
| RTX 4090 | Nemotron 3.5 Lightning Q4_0, MTP Q4_0 (none) | 239 / 330 / 326 | 363 / 491 / 481 | 537 / 644 / 637 | 659 / 777 / 772 |

Notes:

- Without bounds, every step verifies at its deepest row's depth. This loses to plain decode from
  C=4 on Qwen3.6 and at C=8 on Gemma 4 31B.
- On the RTX 5080 at C=8 the Qwen3.6 bound's own graphs do not fit, so the server runs the captured
  depth 2 (measured with `--spec-load 2:2`).
- Gemma 4 26B does not start at C=8 on the RTX 5080, with or without a drafter.
- The Qwen3.6 RTX 5090 row without bounds at C=8 is `--spec-load none` on the current server.
- Gemma 4 31B's C=8 cell ran the earlier table 2:7,3:3,5:7. `spec-tune --load` measures depth 5 and
  7 at C=8 within 0.4 % of each other (737.6 and 734.7 tok/s, plain 467.1, at 1024 tokens of
  context).
- Nemotron 3.5 Lightning drafts with its published MTP head (a GGUF file of its own, attached as the
  drafter `mtp`) two deep on both GPUs. Its RTX 4090 table has no bound: depth 2 wins at every
  concurrency measured. Its second and third columns therefore run the same configuration and
  differ by run-to-run noise (up to 2.4 %), as do the RTX 5090 row's at C=1 and C=2, below its
  table's first bound (3 lanes).

### Constrained output

A constrained request (a JSON Schema or `json_object` response, a forced or strict tool call, a
choice, a regex, a structural tag) speculates like any other: the server computes its token masks
while the round runs, and a DFlash row's masks follow its drafts. Where the grammar leaves no choice,
as in the names a schema gives its properties, the drafts are the grammar's own text, and where it
would take any whitespace they repeat what the answer wrote there before; the drafter's drafts go on
around them. The model draws every token all the same, so the answer is the one it gives without
them. A client's EBNF grammar
(`grammar`, `guided_grammar`, `structured_outputs.grammar`, or a `{"type": "grammar"}` format
anywhere in `structured_outputs.structural_tag`) may be nested and ambiguous without bound, so its
mask time is declared at the samplers' whole wait bound: a decode step that holds one computes its
masks before the round, and its constrained DFlash rows verify without drafts
(`constraint_fallback_steps` in the request log; MTP rows still draft). Inside a reasoning section
the grammar is not consulted yet, so such a request keeps its drafts until its reasoning ends. The
tool-call markup the server renders counts as shaped, Gemma 4's argument grammar included. The
choice follows from the step's constraints, the tokens they committed and the draft depth; nothing
is timed ([deterministic decisions](../maintainer/deterministic-decisions.md)).

### Stop and usage with speculation

Speculative backends preserve protocol output shapes, stop behavior, and usage accounting. If a stop
truncates a multi-token MTP, DFlash or DFlash2 round, the Engine commits the exact accepted target
prefix so that a following compatible turn can reuse it.

## 4. Endpoints and transport

| Method and path | Behavior |
|---|---|
| `GET /health` | Engine readiness |
| `GET /v1/models` | configured OpenAI model alias, effective `max_model_len`, and a llama.cpp-compatible `meta` object |
| `GET /props` | llama.cpp-style server properties (model alias, context, training context, vocabulary size, slots) |
| `GET /metrics` | Prometheus text exposition: llama.cpp's `llamacpp:*` series (prompt and generated tokens, decode rounds, busy slots, running and deferred requests) and `ninferno_reused_prompt_tokens_total`, `ninferno_requests_prefilling`, `ninferno_requests_materializing`, `ninferno_http_active_requests`, `ninferno_engine_resets_total` and `ninferno_engine_seconds_without_progress` (as `/health` reports them), `ninferno_weight_walk_gave_up_total` (decoding rounds that took 70 ms or waited for their companion kernel, see `--weight-walk` in [the environment](../maintainer/environment.md)); under `--expert-offload` the cache's `ninferno_expert_cache_slots` and the counters `ninferno_expert_cache_staged_calls_total`, `ninferno_expert_cache_call_experts_total` (distinct experts the staged MoE calls routed), `ninferno_expert_cache_pcie_experts_total` and `ninferno_expert_cache_cpu_experts_total`, each with `phase="decode"` (calls whose misses the cache admits: every round of a decode, and a prompt's call of at most 256 routed rows) and `phase="prefill"` (a prompt's wider calls, whose misses it does not admit) (held share = 1 - (PCIe + CPU) / call experts, per phase; a snapshot every 64 decode rounds), and `ninferno_expert_cache_drafter_calls_total`, `ninferno_expert_cache_drafter_call_experts_total` and `ninferno_expert_cache_drafter_pcie_experts_total`: of the decode counts, the part of a drafter's own MoE layer (an MTP block's); plus the info gauges `ninferno_decision_fingerprint_info{fingerprint,manifest,schema}` and `ninferno_server_info{server_instance_id}` (value 1; the instance id is the request log's `server_instance_id`, `serve-<pid>-<start µs>`) and `process_start_time_seconds`: both change on a restart, which empties the context cache |
| `GET /v1/models/{id}` | lookup of the configured alias, `max_model_len`, and `meta` object |
| `POST /v1/chat/completions` | OpenAI-style chat generation |
| `POST /v1/completions` | a raw prompt, without a chat template: [code completion](#raw-prompts-post-v1completions) |
| `POST /v1/responses` | OpenAI Responses Core generation, state, typed Items, and SSE |
| `POST /v1/responses/input_tokens` | Responses prompt-token count without generation |
| `GET /v1/responses/{id}` | retrieve a locally stored terminal Response |
| `DELETE /v1/responses/{id}` | delete a locally stored Response |
| `GET /v1/responses/{id}/input_items` | list that Response's normalized input Items |
| `POST /v1/responses/{id}/cancel` | 400 `background_not_supported` (404 for an unknown id): there is no background execution |
| `POST /v1/responses/compact` | `compaction_not_supported` |
| `POST /v1/messages` | Anthropic-style message generation |
| `POST /v1/messages/count_tokens` | checkpoint-native expanded input-token count |

### Base URLs

Anthropic SDKs append `/v1/messages` to their base URL, so their base URL is
`http://127.0.0.1:8080`. OpenAI SDKs take `http://127.0.0.1:8080/v1`. A client given the OpenAI-style
base URL requests `/v1/v1/...`. Every path above except `/health` also answers under that doubled
prefix, with the same behavior, errors, and request IDs.

### Health, drain and failure

- `GET /health` returns HTTP 200 with `{"status":"ok"}` while the Engine can accept work. After an
  Engine-wide failure it returns HTTP 503 with `{"status":"unavailable"}`; while draining or stalled
  (below), 503 with `"draining"` or `"stalled"`. The body also carries the load gauges
  `active_requests`, `running_requests`, `waiting_requests` and `materializing_requests`, and two signs
  of trouble that leave the status `ok`: `seconds_without_progress`, how long the Engine has held
  work and done none of it (0 while it works or is idle, so a hang shows long before
  `--health-stall-ms`), and `engine_resets`, the failures since start that the Engine went on from.
  Temporary queue saturation does not make the Engine unavailable. The endpoint remains
  unauthenticated.
- On SIGTERM or SIGINT the server drains: `/health` and new requests get 503 while requests in
  flight finish, for at most `--drain-timeout-ms` (default 60000). A second signal stops at once.
  Either way the requests still running then end: a stream stops (its client sees the connection
  close), and a request without streaming is answered 503 `server_draining` with `Retry-After`
  (never its cut text as a finished answer). On Windows, closing the console window, logoff and
  shutdown stop at once.
- **Update check.** At start the server fetches the release manifest once, in the background, and
  logs a newer release as one warning line. `NINFERNO_UPDATE_CHECK=0` (or `off`, `no`, `false`)
  turns it off; `NINFERNO_UPDATE_URL` names another manifest. Nothing waits for it, and a failed
  check is logged at debug level only.
- With `--health-stall-ms` (default 60000; 0 off), `/health` is 503 while the Engine has work and
  makes no progress that long.
- **Engine-wide failure.** It is permanent for the process: the requests it held have already
  failed, so the server drains as after SIGTERM (bounded by `--drain-timeout-ms`) and exits with
  status 1. A supervisor that restarts on failure (systemd `Restart=on-failure`, a Docker restart
  policy, a Kubernetes container) then starts a fresh server; no liveness probe is needed for that.
  A failed CUDA call during generation (a device-side fault, an illegal address, a lost device) is
  such a failure, as in vLLM and SGLang. Every request in flight is answered HTTP 503
  `service_unavailable` with `Retry-After` (a stream that already started ends with an error
  event), and the process exits with status 1 after the drain.
- **Hub failure at start.** When the hub does not answer (no connection, a cut transfer, a timeout,
  HTTP 408, 429 or 5xx) and the cache cannot stand in, the process exits with status 75
  (`EX_TEMPFAIL`): a later try may pass. Any other failure to start, the hub's own refusal (401,
  403, 404) included, exits with status 1 (`--plan` exits 0 when the plan fits, 2 when it does not).
  ninferno-ui reads 75 as "the hub could not be read", never the message's words.
- **Recoverable CUDA error.** A failed CUDA call the device survives (a failed allocation, a bad
  launch configuration) is not Engine-wide. The requests being generated are answered HTTP 503 with
  `Retry-After`, the Engine resets its sequence state and the context cache, and the queued
  requests go on. A second such error within five minutes is treated as Engine-wide, so a condition
  the reset did not cure ends in a restart.
- **Unreadable output.** An error met while reading one request's output (its text, its stop
  strings, its tool calls) fails that request alone (HTTP 500); the others go on undisturbed.
- **Request failure.** Any other error raised while serving requests on a healthy device (a defect
  met by one request's media prefill or admission) does not stop the server. A
  request being admitted when it happened is answered with the error (HTTP 500); the requests
  already running are answered HTTP 503 with `Retry-After`; the Engine resets its sequence state
  and the context cache as above, and the queued requests go on. Three such failures with no
  token generated between them are Engine-wide: the server restarts.

- **Connections.** HTTP/1.1 keep-alive holds for refusals too: an error the server rendered after
  reading the request whole (400, 401 on a request without a body, 429, 503) keeps the connection
  for the caller's next request. A refusal that leaves a body unread (413, 415, a key refused
  before the body was read), every answer while the server drains and `/health`'s 503 of a failed
  server close it. A request with ambiguous framing gets 400 and the connection is closed. That covers
  an HTTP/1.1 request without a `Host` header, more than one `Host` header or an invalid one,
  `Content-Length` values that disagree or do not parse, and a non-zero `Content-Length` beside
  `Transfer-Encoding`. A `Transfer-Encoding` other than a single `chunked` gets 501.
  `Transfer-Encoding` with `Content-Length: 0` is served, and then the connection closes.

### Request IDs

Every OpenAI-compatible response carries an `x-request-id` header, including streaming and
error responses: the client's own `X-Request-Id` when it sends one that is a plain token (letters,
digits, `-`, `_`, `.`, `:`; at most 128 characters), else one the server makes. Anthropic endpoints
answer in their own `request-id` header (and an error body's `request_id`) by the same rule, so a
gateway that sends one `X-Request-Id` for both dialects finds every request in the log; without
one they carry a `req_…` id the server makes. The server's log names that id on each request's start
line and on every refused request (a 4xx before generation is logged too).

### Keep-alive and dead peers

- After five seconds without a protocol event, the OpenAI SSE endpoints emit the standard
  `: keep-alive` comment, and Anthropic Messages emits `event: ping` with `{"type":"ping"}`, as
  Anthropic does. Clients that time out on events rather than bytes stay live. The heartbeat is
  transport-only: it does not change generated text, semantic event ordering, usage, stored
  Responses, or request logs.
- On Linux, accepted connections also use TCP keepalive and a 15-second `TCP_USER_TIMEOUT`.
  Together with the heartbeat, a dead or unacknowledging peer is normally cancelled within about 20
  seconds, including while the request is waiting or prefilling.
- Every connection holds one HTTP worker while its request is read. The request line and headers
  have a 5-second total deadline. A body must grow by at least `--request-body-min-kib-per-sec`
  (16 KiB/s) over every 10-second window, counting the bytes of chunk framing as well, otherwise
  the server answers HTTP 408 `request_body_too_slow` and closes the connection. A sender that
  trickles a body therefore holds a worker for about ten seconds, not for as long as it likes.
- The worker pool is finite (49 workers by default) and, on Linux, queues at most half as many
  more connections (at least 16). A connection past the queue is answered at once on the accepting
  thread: `GET /health` with the health answer, anything else with HTTP 503, `Retry-After: 5` and
  code `server_busy`. Senders that fill the pool therefore cannot make the server unreachable to a
  liveness probe, and nobody waits in an unbounded queue. That `/health` answer reports the Engine
  (liveness): a saturated pool does not make it unhealthy. A past-the-queue connection that has sent
  no bytes yet (a connection a proxy opened ahead and keeps idle) is closed without an answer, which
  proxies treat as an ordinary idle close and retry; only a connection with request bytes gets the
  503. A 503 is written before the request is read: a small request is read and dropped so the
  client sees the answer, a large one still in flight may reset the connection.
  - Linux hands a connection to the server when its first bytes arrive (`TCP_DEFER_ACCEPT`); a
    client that connects and says nothing is handed over by the kernel's SYN-ACK retransmit
    after about 3-7 s, so it waits that long instead of taking a worker at once.
  - The queue size is a choice, not a limit of the design: half the pool, at least 16, so the default
    pool holds 49 workers and 24 queued connections, 73 in all. A client or SDK pool beyond that is
    answered 503 with `Retry-After: 5`, which the OpenAI and Anthropic SDKs retry. A bench that opens
    more connections than that at once should lower its concurrency or retry.
  - On other systems the queue is unbounded as before and only the body rate applies. A connection that is queued waits for a worker to free up, which
  takes seconds. On a network where clients are hostile, a buffering reverse proxy in front still
  helps: it sends the body to NInferno only once it has received all of it.
- A peer whose TCP stack remains connected and acknowledges data cannot be distinguished from a
  reading application. Proxies must close their upstream NInferno connection when the downstream
  client disappears.

## 5. Models endpoint

`GET /v1/models` and `GET /v1/models/{id}` return the configured public OpenAI model alias
(default: the artifact's `metadata.name`, else its file name, overridable with `--model-id`). They also return the
effective `max_model_len` (the `--max-context` ceiling) and a `meta` object in the shape exposed by
`llama.cpp`. The `meta` facts describe the registered artifact behind the alias:

| Field | Meaning |
|---|---|
| `n_vocab` | tokenizer token domain |
| `n_ctx` | configured per-request context ceiling (equal to `max_model_len`) |
| `n_ctx_train` | model native/training context |
| `n_embd` | model embedding width |
| `n_params` | total logical weight elements across the registered artifact tensors |
| `size` | encoded weight payload bytes of the registered artifact |
| `ftype` | encoded tensor formats of the artifact, joined with `+` when mixed |
| `plan_level` | the plan ladder's rung the free memory picked at startup (1 is the top) |
| `plan` | that rung: `rung`, `rungs`, `selected_rung` (before the kernel warm-up), `configured_rung` (the first rung at the configured prefill chunk; the rungs above it only widen an automatic chunk), `reserve` (`kept`, `soft`, `warm_up`), `step`, `survival`, `max_context`, `kv_tokens`, `cached_device_states`, `prefill_chunk`, `ring_tokens` (the sliding rings' tokens for each request where the requests share them, else 0), `bytes`, `free_bytes`, `weight_bytes`, `device_total_bytes`, `top_shortfall_bytes`, `next_shortfall_bytes`, `reserve_limited_context` and `reserve_limited_kv_tokens` (the longest context, and its pool, that fits without the class reserve when the reserve alone limits the plan; 0 otherwise), `advice` ([automatic context selection](#automatic-context-selection)) |
| `decision_fingerprint` | the engine's [decision fingerprint](../maintainer/deterministic-decisions.md#fingerprint), `nf1-` and 16 hex digits |
| `decision_manifest` | its plan manifest, `nm1-` and 16 hex digits |
| `speculation` | what the server runs since startup: `config`, `selection`, `reason`, `fallback` ([per-request record](#per-request-record)) |
| `device_pci_bus_id`, `device_uuid` | the board the engine runs on (`0000:01:00.0`, `GPU-…`), beside the fingerprint and not part of it |

`GET /v1/models/{id}` returns the same object for the single configured alias and `404` for any
other id.

The list also carries an empty top-level `models` array. Codex decodes that field as its own
backend's model catalog on every start. With it present the refresh succeeds and Codex uses its
fallback metadata for the alias instead of logging a decode error.

## 6. OpenAI Chat Completions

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

The request `model` may name anything: a server serves one model, so a client's own default
(`gpt-4o`, an alias the user configured) means it, and Chat Completions and Responses answers echo
that `model` back. `/v1/models` lists the public model ID: the artifact's `metadata.name`, else its
file name by default, or the explicit `--model-id` override.
Every endpoint also answers without its `/v1` prefix (`/chat/completions`, `/models`), for
llama.cpp-style base URLs.

### Supported request features

**Messages and content**

- `system`, `developer`, `user`, `assistant`, and `tool` history, plus legacy `function` history.
- String content and ordered text/refusal parts. Adjacent parts are preserved without inserted
  separators, and empty wire content remains an empty turn.
- User `image_url` parts, tool-result `image_url` parts used by compatible clients, and the User
  `video_url` extension, using HTTP(S) or data URIs. Image detail `auto`, `low` and `high` (or
  omitted) all take the fixed Vision preprocessing profile.
- Assistant `reasoning_content`, `reasoning` and `thinking` history aliases. A template also sees
  the reasoning as `thinking` (gpt-oss keeps a tool-call turn's analysis from it; recent
  transformers fills the field the same way). A tool-call turn that carries both text and
  reasoning renders its reasoning and not the text for a template that reads `thinking` and
  refuses both (gpt-oss: the text is not shown to the model); the request is not refused.
- Assistant tool-call history, tool-result messages, and legacy function-call history. Results
  returned out of order (by clients that run the calls concurrently) are rendered in the order of
  their calls when their `tool_call_id`s all name calls of that assistant turn.

**Output control and sampling**

- `max_completion_tokens`, the legacy `max_tokens` spelling, and llama.cpp's `n_predict` (read only
  when neither OpenAI name is sent). Zero performs prompt processing
  without generation; a negative value (`-1`, how llama.cpp-style clients say "no limit") is the
  server's `--default-max-tokens`, as when the field is absent.
- `temperature`, `top_p`, presence/frequency penalties, and integer `seed`; a negative seed (`-1`)
  is a fresh one, as when the field is absent (`--seed` when set). A seed repeats a
  sampled answer under `--activations exact`. Under `fast`, a prompt prefix taken from the cache, or
  batch neighbours, can change the last bits of the logits and so a later draw (Nemotron 3.5: 1 of
  48 repeats; none with `--no-prefix-reuse`).
- The compatible `top_k` (`0..64`) and `min_p` (`0..1`) sampler extensions.
- `logit_bias` (Chat Completions): `{"<token id>": offset}` with the model's own token ids and
  offsets in `[-100,100]`, added to the logit before the penalties and the sampler; -100 bans the
  token: it loses to every token that is not banned, whatever its logit or the penalties (where an
  output constraint allows only banned tokens, one of those is still picked). A token id past the model's vocabulary is refused with 400; zero offsets are
  dropped. The tokens the checkpoint itself holds back (`suppress_tokens` in its
  `generation_config.json`) stay out, whatever their offset. Speculative verification samples from the same biased logits.
- `logprobs` and `top_logprobs` (Chat Completions; `top_logprobs` in `[0,20]`, nonzero only with
  `logprobs:true`): each output token's log probability, its text and bytes, and its most likely
  alternatives in `choices[0].logprobs.content`. They are vLLM's raw log probabilities: a
  log_softmax of the model's logits before `logit_bias`, the penalties, temperature, the filters and
  a constraint mask, so they do not depend on the sampling settings. Every output token is listed in
  order, reasoning included; a token the engine injected (the thinking budget's close) has
  logprob 0 and no alternatives; a token the model cannot produce reports -9999. A request with
  logprobs drafts like any other. Without a drafter it decodes one token a step, and a round that
  holds it runs one step for its batch neighbours too. A stream carries each token's
  entry in the first chunk sent after it, which may have text from later tokens or none.
- vLLM's `repetition_penalty` (`(0,2]`, 1 neutral; outside the range a 400 naming the field): a
  token the prompt or the output already holds has its logit divided by the penalty when positive
  and multiplied when negative, before `presence_penalty` and `frequency_penalty` (which count the
  output only). A model card's own `repetition_penalty` is not applied by default. Chat
  Completions only: Responses refuses it as an unknown parameter, Anthropic Messages ignores it
  with the unknown-field warning.
- Up to sixteen stop strings, applied to the answer only (a stop never ends a thinking model's
  reasoning). Empty strings mean none and are dropped. Under `tool_choice` `required` or a named
  function, a stop string that matches inside a call ends the output like any other stop, but the
  unfinished call is dropped (counted as `cut_calls_dropped` in the request log), not returned as
  text: the answer is empty or holds only the calls that were complete before the stop. A call
  that the stop left complete except for its closing markup is closed and kept (Qwen XML, Hermes
  JSON, Gemma 4; only for a stop that shares three bytes with the closer it swallowed). A syntax
  without a close marker (Mistral, Llama 3, harmony, Pythonic, Granite, Atem) loses the whole
  call region that the stop cut, its complete calls included. When a
  call was dropped, the turn reports `stop` / `stop_sequence` even if complete calls precede it, so
  a client does not take them for all the calls the model meant to make. With
  `tool_choice` `auto` the unfinished markup stays text, like any malformed call.
- The thinking switch as `enable_thinking`, `chat_template_kwargs.enable_thinking`, Ollama's `think`
  and `thinking: {"type": "enabled" | "disabled"}`; conflicting values are refused. A chat template
  that renders the same prompt either way (gpt-oss's harmony template, which always reasons) has no
  switch: the value is accepted and changes nothing; use `reasoning_effort` there.
- The boolean `ignore_eos` extension. `true` suppresses the checkpoint's own stop tokens so
  generation runs to the requested token budget. Caller-supplied stop strings and stop token ids
  still apply. Omitted or `false` keeps them. A constrained output (a forced or strict tool call, a
  `json_schema` response) still ends when its grammar completes.
- `n:1`, text-only `modalities`, and `response_format: {"type":"text"}`.

**Streaming and observation**

- Non-streaming responses and server-sent event streams.
- `stream_options.include_usage`, optionally shaped by `--usage-chunk-choice` for strict client
  parsers.
- llama.cpp-compatible terminal `timings`, plus opt-in `timings_per_token` and streaming
  `return_progress` observations ([below](#llamacpp-compatible-request-observations)).

**Tools**

- Function tools and free-form `custom` tools. A custom tool is served to the model as a
  single-string-input function under the caller's own tool name, so callers that dispatch by name
  keep working. A call to one is answered as `{"type": "custom", "custom": {"name", "input"}}` and
  read back from history in that shape. Its declared `format` (text, or a grammar given as
  `{"grammar": {"definition", "syntax"}}`) is prompt metadata only.
- `tool_choice` `auto`/`none`, and `required`, named-function, `custom`, or function-only
  `allowed_tools` selections. The forcing ones are enforced by a tool-call constraint on decoding
  (after any reasoning, a forced answer is the call or calls, with no text before them). `none`
  keeps the declarations in the prompt, as vLLM does by default, so a turn without calls (an
  agent's compaction or summary) reuses the conversation's cached prefix. No output is read back
  as a call then. The last user turn ends with the fixed line `Tools are unavailable for this reply;
  answer in plain text.` (after a blank line; when the last message is a tool
  result, at the end of that result's content, since a user turn added after it would make the
  template re-render the reasoning of the whole agent turn; after a system or developer message
  nothing is added). The line is always English and counts in `prompt_tokens`, `input_tokens` and
  `count_tokens`, because both the Qwen and Gemma 4 templates declare the tools in the system
  prompt and the call is otherwise the model's near-certain next token. `--tool-choice-none
  drop-tools` sends no declarations instead (vLLM's opt-in `--exclude-tools-when-tool-choice-none`;
  the cached prefix is lost, the line is not added, and a call written anyway is still cut). The model is also kept from opening a call: the syntax's call opener (`<tool_call>`,
  `<|tool_call>`, `[TOOL_CALLS]`, `<|tool_call|>`, `<function_calls>`) and its closer
  (`</tool_call>`, `<tool_call|>`, `</function_calls>`), and the template's tool-result opener and
  closer (`<tool_response>`, `<|tool_response>`, ...), get a `logit_bias` of -100 when the
  template's tokenizer encodes each as one token. A `logit_bias` of your own for such a token is
  replaced by the ban. A model refused its call would otherwise write the next structural token it
  knows. Its reasoning markers (`<think>`, `</think>`, `<|channel>`, `<channel|>`) are not banned
  (a model that may reason needs them, and one that may not uses them as the way out of a
  refused call, where banned they leave filler that looks like an answer); outside reasoning, the
  first marker of the call, tool-result or reasoning kind ends the turn instead: the text written
  before it is the answer, the marker is not published, and `finish_reason` is `stop`. A refused
  call that leaves only markup is therefore an empty `content` with `finish_reason` `stop`, never
  markup. A reasoning tag that is plain vocabulary (Qwen's `<think>`) ends the turn only where
  the answer begins with it; after text it is prose that may quote the tag. `ignore_eos` does not
  change this: it keeps the model's own end-of-turn tokens from stopping the output, not this
  rule. gpt-oss harmony has no opener token: its call is a message of its own, so the request
  carries a constraint on the message headers. After `<|start|>assistant` only `<|channel|>`
  follows, then only `analysis` or `final`, then only `<|message|>`: no recipient, no
  `commentary` channel, no `<|constrain|>`. The output is at most one analysis message and then
  the final message, which ends the output; the analysis text and the answer text are free. A
  request with its own constraint, with `ignore_eos`, or continuing an assistant message keeps
  the cut alone. Atem and Llama 3 JSON are not steered. A call any syntax
  writes anyway is cut out of the answer, as is one written as plain text (a Qwen model
  kept from `<tool_call>` can still write a bare `<function=...>`). A bare `{"name": "...",
  "arguments": ...}` object naming a declared tool (Hermes JSON) or Gemma 4's `call:...` is cut
  only where it begins the answer, never under `response_format`, and the text after it stays
  (streamed as it comes; a second bare call after the first stays text). The leading object is a
  call only when its top-level keys are `name` plus exactly one of `arguments` and `parameters`
  (and optionally `id`, `type`); a tool definition, a router object or a lookup result is text, as
  is a fenced ```` ```json ```` block. An answer that is exactly a call object at its start is thus
  treated as a call and cut. A first stray reasoning close (`</think>`, `<channel|>`) before the answer is
  dropped (Gemma 4 writes one after a tool response and then answers); a second ends the turn, so an
  answer that is only such closes is empty.
- `strict:true`, whose arguments the same constraint holds to the declared JSON Schema in every
  call syntax ([key order](#key-order-under-an-output-constraint)), and
  `parallel_tool_calls:false`, under which generation stops after the first call.
- A JSON `response_format` (`json_schema` or `json_object`) beside enabled tools, as Agent SDKs
  send. The answer is the calls or a text answer in that format, nothing else. When a call is
  required or named, the answer is calls only and the format has nothing to apply to. A regex,
  grammar or choice format beside enabled tools is rejected.

**Thinking**

- The top-level `reasoning_effort` field, where the `default` and `auto` aliases mean the
  template's own default (as if omitted).
- `enable_thinking` and `preserve_thinking`, either at top level or in `chat_template_kwargs`.
- A cap on the thinking tokens under the names other servers' clients send
  ([below](#thinking-controls)).

### Rejected options

Options whose observable behavior the Engine cannot provide are rejected when they request that
behavior:

- JSON constrained output outside the cases above;
- log probabilities on Anthropic Messages;
- audio/file input or audio output;
- image detail levels other than `auto`, `low` and `high`;
- web search, moderation, low/high verbosity;
- stored Chat Completions;
- non-empty legacy `functions`.

Each capability rejection identifies the affected field and the guarantee NInferno cannot provide.
The constrained-decoding spellings of other servers (llama.cpp's `grammar`, vLLM's
`structured_outputs` and `guided_json`, `guided_regex`, `guided_choice`, `guided_grammar`) are not
rejected: they are enforced like `response_format` ([constrained output](#constrained-output)); a
request may carry only one of them.

### Accepted but neutral fields

- `logprobs:false`, `verbosity:"medium"`, empty legacy tool
  controls, text-only `audio` configuration, and `prediction` are accepted without changing Engine
  execution.
- Metadata, user/safety identifiers, service-tier and prompt-cache hints are advisory.
- `mm_processor_kwargs` is accepted when empty or containing only null values. String-form image/video URLs are also accepted.
- Unknown top-level fields are accepted and have no effect. So that a misspelt option
  (`max_token`) does not pass unnoticed, the response carries
  `X-NInferno-Warning: unknown fields ignored: <names>` (Chat Completions and Anthropic Messages;
  the names are escaped to printable ASCII), and the request log records the same note.
- A string `name` on any message is accepted as an ignored, output-neutral compatibility hint:
  clients send it on user and assistant turns and mirror the function name onto tool results. It
  does not take part in tool identity, prompt rendering, or output, because the loaded chat
  templates cannot represent participant identity. Non-string values are malformed.

### Tool names and history arguments

- Tool and function names are 1 to 256 bytes of ASCII letters, digits, `_`, `-`, `.`, `:` and `/` on
  every endpoint, in declarations and in replayed calls alike. MCP and namespaced names such as
  `github.create_issue` or `fs:read` therefore work. A generated call is parsed by the same rule.
- A history tool call's `arguments` (in `tool_calls` or the legacy `function_call`) is a JSON string
  by the protocol. Some clients send the JSON object itself, which is taken as its serialized text.
  Arguments of any other type are malformed.
- Text that is not a JSON object (a call cut off or garbled by a model, possibly another backend's)
  is accepted in Chat, Responses and prompt files and reaches the template as `{"raw": "<text>"}`.
  Refusing it would fail every later request of the session.

### Errors

- Malformed protocol values return field-specific HTTP 400 errors.
- Invalid media sources, bytes, or decoded content use `invalid_media`.
- A media URL on a server that does not fetch them (`--remote-media off`, or `auto` with the server
  listening beyond loopback) is a 400 `remote_media_disabled`, before anything is asked of the
  network; the message says to send the media inline as a `data:` URI or start with
  `--remote-media on`.
- A media URL that is itself wrong (a host that does not exist, an HTTP 4xx answer, a redirect
  without a location or past the limit) is a 400 `invalid_media_url`. A remote server that cannot be
  reached or answers 5xx is a 502 `media_fetch_failed`. A fetch that runs out of time is a 504
  `media_fetch_timeout`.
- Failures in the normalized prompt contract use `invalid_prompt`.
- Typed capacity and availability failures retain their dedicated codes.
- Internal invariant failures are not relabeled as client input errors.

See also [error codes](#error-codes-summary).

### Reasoning output

- Reasoning is returned separately as `reasoning_content`; answer text remains in `content`. It is
  read by the markers of the model's own chat template: `<think>` (Qwen, DeepSeek R1, Granite and
  most others), Gemma 4's thought channel, gpt-oss's analysis channel, Muse Glimmer's message to
  itself, Mistral's `[THINK]` (Magistral, Ministral 3 Reasoning, Mistral 5 Nano).
- A reasoning close that the model quotes, in code or prose about the format, stays reasoning: one
  right behind an opening quote mark or backtick and followed by anything but a line break, or one
  between two like quote marks. A close behind a quote that ends a quotation (`"only."`, a code
  fence) ends the reasoning, as does one followed by a line break, one that ends the output, and
  every close that is a control token of the model (Gemma 4, gpt-oss, Muse Glimmer, Mistral): these
  models write the answer right behind it, and spell a marker they quote in ordinary tokens.
- Under an output constraint (`response_format`, strict tools, `tool_choice` required or named, or
  `parallel_tool_calls: false`) the first close ends the reasoning, as the constraint's grammar opens
  there.

### Tool-call parameter conversion (Qwen)

This applies across Chat Completions, Responses, and Anthropic Messages.

- A direct top-level tool-parameter `type`, the values of an `enum` or `const` without one, the types
  an `allOf` shares, or an `anyOf`/`oneOf` composed entirely of explicit primitive types, guides
  conversion of Qwen's untyped parameter text; a local `$ref` is followed. It does not decide whether
  structurally complete markup is a tool call.
- String-admitting values remain strings, including the empty string; only `null` for a parameter
  that may also be null is null. An empty block for a declared
  non-string parameter is omitted.
- Admitted JSON values retain their JSON type. Case-insensitive boolean text is normalized to `true`
  or `false`.
- A nonempty schema mismatch remains a structured call: valid JSON retains its represented type and
  other text becomes a JSON string, so the tool consumer can report the validation error and
  continue the agent loop.
- Schemas without a supported explicit type retain untyped inference. Text that is JSON keeps its
  JSON type. Other text is a string with only the framing newlines removed, so indentation and a
  final newline remain.
- NInferno does not apply defaults, enforce required properties, perform recursive JSON Schema
  validation, or use constrained decoding for these conversions.

### Tool-call parsing details (Qwen)

- **Nested markers.** String parameters preserve function/tool-call markers and balanced nested
  `<parameter=...>...</parameter>` text as value bytes. The Qwen wire format has no delimiter
  escape, so what follows decides where a value ends. A `</parameter>` that is not followed, after
  whitespace, by `<parameter=` or `</function>` is value text. So is one that looks like the call's
  end while another closing `</parameter>` is left over behind it: a written file that holds
  `</parameter></function></tool_call>` keeps its rest. When the tag left over could close either of
  two calls, the output falls back to ordinary content.
- **Missing `</parameter>`.** A value without its closing tag ends at a line that opens another
  parameter the tool declares and the call does not have yet, or at a `</function></tool_call>` that
  ends the output or comes right before the next call (counted in `closed_calls`). Any other tag of
  the call at the start of a line before that leaves the output text.
- **Repeated parameter.** A parameter repeated within one call keeps its last value, as a repeated
  JSON key does.
- **Quoted opener.** When text quotes the tool-call opener before the real call, the region
  starting at that quote does not parse. If that first opener does not begin a complete call, the
  parser tries the last four later openers, earliest first. The first one that parses completely
  supplies the tool calls, and the text before it is returned as ordinary content. If none parses,
  the whole output falls back to content with the first opener's fallback reason. An opener behind a
  value that a declared tool's call never closed is not tried: it may be the value's text.
- **Trailing text.** A complete first call followed by text is not a quote. The calls are kept and
  that text is returned as content after the text before them (vLLM keeps both too), counted in
  `trailing_content_bytes`. A remark between two calls keeps both. When what follows the remark is
  no complete call of a declared tool, or the remark quotes it in backticks, the whole output falls
  back as `trailing_content`.
- **Bare blocks and unclosed calls.** A Qwen 3.x model now and then writes its calls as bare
  `<function=NAME>...</function>` blocks without `<tool_call>`, or ends its turn with the stop token
  after a call's last `</parameter>`, before `</function>`. As vLLM does, bare blocks are calls when
  every block names a declared tool (counted in `unwrapped_calls`), and such a last call is closed
  (`closed_calls`). A call the output limit cut off is not closed, since more of its parameters may
  have followed. Neither applies to a call recovered from a thinking span the stop token left open.
- **Mistral.** One `]` missing from a call's arguments is put back where only it can be missing, when
  the object then ends the call (`closed_calls`).
- **Muse Glimmer.** The message header names the tool, so a call whose opening tags are missing is
  still a call, and so is one whose closing tags are missing where the model ended the message after a
  closed parameter or a whole list or object (`closed_calls`). An argument that may be a string and has
  no closing tag may be unfinished: that output stays text. A message without a body is a call without
  arguments when the tool requires none, and a tool's name written twice (`run.run`) is that tool.
  What the model addresses to `commentary` (text for the user between calls) and to `user` is one
  answer, a paragraph for each message.
- **A long tool call as it is written.** In Chat Completions and Messages streams a call longer than
  512 bytes comes in parts: the tool's name, then its arguments. Of a call in Qwen's XML
  or Muse Glimmer's they come up to the first tag that might end the value being written. Of a call in Gemma 4's syntax, gpt-oss's,
  Mistral's or the JSON one of Hermes a string comes as it grows, any other value once it is closed.
  The end of the arguments and further calls come with the end of the output, which alone decides
  whether it was a call. A call the output limit cut, or markup that turns out to be no call, leaves
  the part that was sent as unfinished JSON: do not run it. Where the output holds another call after
  all, that one follows whole. Without a stream, for a custom tool, for the other call syntaxes and
  in Responses the call comes whole.
- **Undeclared names.** See [Responses function tools](#function-tools) and `undeclared_calls` in
  [the request log](#tool-call-diagnostics).

### Chat template and message order

- `--chat-template FILE` selects a local Jinja template. By default the server uses the template
  stored in the artifact. A hub or local checkpoint that ships none (a base model) is converted
  with it, so it can be served. See the [CLI guide](../cli.md#input-and-output) for an example.
- A template that writes today's date (`strftime_now`) keeps the day the conversation began, so the
  prompt keeps its cached prefix past midnight. The server knows a conversation by the messages before
  its first assistant turn; a restart forgets the dates.
- Messages enter the selected template in their input order. The maintained Qwen templates keep
  system/developer messages at their original positions.
- A `developer` message reaches the template as a `system` message: templates know that role, and
  the official Qwen ones refuse any other.
- A stock template that refuses a system or developer message after the first ("System message must
  be at the beginning.") renders the conversation again, with each of them after the first as a
  user message. This also applies when several open the conversation (two system messages; a
  Responses `instructions` with a developer message). So does a template that would drop such a
  message after the conversation began without an error (one Qwen 3.6 template renders only the
  leading ones), so its text is never lost.
- Anthropic Messages accepts `role: "system"` entries anywhere in `messages` (proxies such as
  LiteLLM send them first or between user turns), after the top-level `system`. A run between an
  assistant's `tool_use` and its `tool_result` turn moves after that turn, as LiteLLM moves it.
- Control-token spellings quoted in message content, tool data or ordinary template kwargs are
  encoded as text. Media placeholders come from the template and bind to actual image/video inputs.
- `chat_template_kwargs` passes a JSON object to the template in Chat Completions, Responses and
  Anthropic Messages. Values duplicated in typed request fields must agree. Null standard options
  mean unspecified; other null values remain `none`. Messages, tools, generation mode and tokenizer
  special tokens cannot be overridden through kwargs.
- A completed assistant turn in the history with no text, no media and no tool calls (only
  reasoning, or nothing) is not rendered, in every API: a model imitates such turns
  and ends later turns without the call it was asked for. The final message is always rendered.

### JSON member order

Prompt-bearing JSON objects retain their received member order through request parsing and prompt
rendering, including tool schemas and historical tool inputs. Canonical model-origin tool arguments
retain that member order in aggregate and streaming responses, so an unmodified replay reconstructs
the same ordered tool call. NInferno does not canonicalize semantically equivalent JSON. If a client
reorders members, inserts defaults, or otherwise rewrites a tool object, the changed rendered input
does not match the model-held endpoint and can reuse only an earlier exact checkpoint.

A request's tools render in the order it sends them, whatever earlier requests sent, so the same
request renders the same prompt on any process and after a restart. A client whose tools arrive in
varying order (MCP servers that finish registering in another order) can start the server with
`--tool-order sorted`: every order of one set then renders sorted by name and keeps the cached
prefix. A request with a duplicate name or a cache boundary after a tool keeps its own order.

### Key order under an output constraint

A grammar that holds an object's optional properties to their schema order, each skippable, loses
fields: once the model writes a later optional key, no earlier one can follow, and the output is
still valid JSON. NInferno's grammars let the model write keys in its own order:

- An object's optional properties may come in any order, each at most once. Its required
  properties keep their schema order among themselves (the optional ones may sit before, between or
  after them), and the object cannot end before all of them are written.
- An object whose properties are all required keeps them in schema order. OpenAI strict mode
  requires every property to be required and documents that keys come in schema order; such
  schemas behave the same here.
- Additional properties, where the schema admits them, may sit anywhere among the declared ones.
- The same rule holds for nested objects, array items and `$ref` targets.
- Each at most once is tracked for up to 256 states per object (required properties written,
  times the set of optional ones written): eight optional properties with no required one, six
  with three required. Optional properties past those (in schema order), and every optional
  property of an object with `patternProperties` or `propertyNames`, may still come in any order
  but may repeat (the tool-call parsers of every syntax, like most JSON parsers, keep the last
  value).
- An object with `minProperties` or `maxProperties` takes the same rule with an exact count when
  every optional property is tracked (above) and it admits no other key: a key is admitted only
  while the object stays within `maxProperties` with room for its remaining required properties,
  and the object ends at `minProperties` or more. Any other counted object (a key that may repeat
  would count twice for one property) keeps its optional properties in schema order, so list them
  in the order the prompt asks for them.

Where each constraint applies, and what it holds:

| Output | Constrained when | Arguments or answer held to |
|---|---|---|
| `response_format` `json_schema` | always | the schema, keys as above |
| `response_format` `json_object` | always | any JSON object |
| Tool call, JSON syntaxes (Hermes, Mistral, Llama 3, gpt-oss harmony, Granite) | `tool_choice` `required` or named, a `strict` tool, or `parallel_tool_calls: false` | `strict` tool: its schema, keys as above; other tools: any JSON object |
| Tool call, Qwen XML | the same | `strict` tool: its schema, keys as above; other tools: declared and other parameter names in any order, each value any text up to `</parameter>` |
| Tool call, Gemma 4 | the same | `strict` tool: its schema, keys as above, in Gemma's value format (keys bare when they are made of letters, digits and `_-.$@`, otherwise `<\|"\|>`-quoted; strings `<\|"\|>`-quoted; numbers, booleans and null bare; the root must be `{"type": "object"}`; refused, `unsupported_schema`: a key or const/enum string holding `<\|"\|>`, a string pattern or format that may write `<`); other tools: any object in that format (a bare word as a value, which the parser reads as a string, is not written) |
| Tool call, Pythonic (OLMo 3) | the same | `strict` tool: its schema, keys as above, as `name=value` keywords with JSON values (refused, `unsupported_schema`: a top-level name that is not a Python identifier, keys by pattern at the top level, a reference back to the root); other tools: any text |
| Tool call, ATEM | the same | `strict` tool: its schema, keys as above, as `<atem:parameter name="K">` blocks, a string as the raw text between the tags and other values as JSON (refused, `unsupported_schema`: a name with a quote mark, keys by pattern at the top level, a reference back to the root, a const/enum string holding `</atem:parameter>`, a top-level string pattern or format that may write `<`); other tools: any text |
| A JSON `response_format` beside enabled tools | `tool_choice` `auto` | the calls as above, or an answer in the format |

In Qwen XML and ATEM a parameter's text is untyped: a value whose schema admits a string is read
back as a string ([parameter conversion](#tool-call-parameter-conversion-qwen)). A strict schema
that unions a string with another type (`anyOf` of a patterned string and an integer, say) can
have the other type written and read back as its text.

The constraint starts after the reasoning: under it, the first reasoning close ends the reasoning
and the grammar opens there ([reasoning output](#reasoning-output)). Whitespace between JSON tokens
(and inside Gemma 4 arguments) is bounded to runs of 64 characters, so a model cannot write
whitespace until `max_tokens`; a pretty-printed object with four-space indents fits it to depth 15,
and deeper indents are written shorter. Nesting depth is not bounded.

A schema may lead through 256 types and references inside one another (a recursive type counts once),
and a property name of an object that admits other keys may have 256 bytes. A request beyond either
answers HTTP 400.

Twenty strict tools, each with length bounds of its own, compile in 0.9 to 1.5 s to 34-54 MB on the
248k (Qwen3.5) and 262k (Gemma 4) vocabularies, and a token mask along a call costs under 1 ms, in
every syntax (`ninferno_tool_grammar_budget_test` with `NINFERNO_GRAMMAR_TOKENIZER` naming a
tokenizer.json). A free Gemma 4 argument key may be any name, so the mask at its start checks the
key-like tokens at run time: up to 30 ms.

`tools/smoke/serve_key_order.py` measures this against a running server: five optional fields
asked for out of schema order, constrained and unconstrained, reporting the fields lost per run,
the share of responses in schema order and near-empty objects that stopped early.

### Thinking controls

- `--default-thinking-budget N` sets a positive default thinking-token cap for requests that think,
  on models whose chat template defines how to end thinking early (Qwen, Gemma 4;
  gpt-oss's template does not, and there the default is not applied, while a request's own budget
  is refused). Non-thinking requests receive no cap. It may coexist with `--no-thinking`, because
  requests can explicitly enable thinking. A request's own budget overrides this default:
  Anthropic `thinking:{"type":"enabled","budget_tokens":N}` (at least 1024, that API's minimum), and
  on Chat Completions and Responses a positive `thinking_token_budget` (vLLM), `thinking_budget`
  (Qwen's API), `thinking_budget_tokens` or `reasoning_budget_tokens` (llama.cpp); Chat Completions
  also reads SGLang's `custom_params.thinking_budget` and `thinking.budget_tokens`. There `-1` means
  none of the request's own, `0` is refused (turn thinking off instead), and different values
  return `conflicting_template_option`. A `thinking_budget` in `chat_template_kwargs` is the
  template's own parameter and caps nothing by itself. For example, add `--default-thinking-budget 512` to the
  startup command to cap model-origin thinking at 512 tokens for every thinking-enabled request.
  Where the prompt starts the thinking (Qwen), the cap counts from the first output token; where the
  model opens it itself (Gemma 4 writes `<|channel>thought`), it counts from the token after that
  opener, and an answer that begins without one is not capped.
- **Room for the answer.** A thinking request without a budget (none in the request, no
  `--default-thinking-budget`) gets one: three quarters of its output limit (the request's
  `max_tokens`, or less where the context leaves less), so the thinking closes in time for an
  answer of at least a quarter of the limit. Without it a long thinking could spend the whole limit
  and return no answer. Only where the template can end thinking early (not gpt-oss), and not
  where the limit is too small for the closing tokens and an answer. `--no-answer-room` turns it
  off; a request's own budget, or the server's default, always wins.
- **At the cap.** The Engine first honors a natural `</think>`, stop condition, cancellation, or
  total output/context limit. If thinking remains open, it commits the template's early-close
  control (Qwen's canonical guidance and close marker; Gemma 4's channel close) to the same model sequence without sampling, streams the guidance as a
  reasoning delta, and continues normal content or tool-call generation. Inserted tokens count in
  completion usage and the request's `max_tokens`/`max_output_tokens` budget.
- **No room.** If the effective output capacity extends past the cap but cannot fit the complete
  tokenizer-derived control suffix plus one post-close model token, preparation is rejected with
  HTTP 400 `thinking_budget_capacity_insufficient` rather than partially inserting control. Where the
  model opens its thinking itself, that is only known once it has, so there the output limit ends the
  thinking instead of a refusal. The
  server does not promise that the model will emit nonempty content or a tool call after the marker.
- **Effort.** `reasoning_effort: "none"` requests disabled thinking. The selected template
  interprets the other standard values (`minimal`, `low`, `medium`, `high`, `xhigh`, `max`). A value
  the template does not take renders at the next stronger level it takes (Qwen 3.8 takes `low`,
  `medium` and `xhigh`: `minimal` runs as `low`, `high` as `xhigh`), or at its strongest where it
  has none stronger (`max` runs as `xhigh`). `none` turns the thinking off where the template can
  (Qwen4 calls it `off`); a template that cannot, and refuses the word, runs at its weakest level
  (Muse Glimmer 1.5 and Mistral 5 Nano: `low`). The request's log line names the level it ran at
  (`thinking max (runs as xhigh)`); the response does not. An effort in
  `chat_template_kwargs` is the same option and moves the same way; it takes the standard values
  only. Conflicting explicit
  `enable_thinking` and effort values return `conflicting_template_option`.
- **Preserve.** `preserve_thinking` controls reasoning retention according to the selected
  template. Request options override server defaults set with `--no-thinking` and
  `--preserve-thinking`. Unspecified thinking, effort and preservation options use the template's
  defaults, with one exception: a request whose thinking is off (`enable_thinking` false, from the
  request or `--no-thinking`), with preservation unset and no reasoning in its history, is
  preserved. Qwen3.6's template drops the think blocks of the assistant turns before the last user
  message and writes an empty one into the turns after it; preserved, every assistant turn carries
  the same empty block, so an agent's next user message re-renders none of its earlier tool turns
  and their cached prefix is reused. Pass `preserve_thinking: false` (or start the server with
  `--no-preserve-thinking`) for the template's default. The inferred value shapes only that
  request's prompt: the request log and a stored Responses record keep preservation unset, so a
  later turn that thinks does not inherit it.

### Streaming format

- A stream opens with an SSE comment (`: stream`), which clients skip.
- The assistant role travels in the first chunk's delta: with the first token, as vLLM, SGLang and
  llama.cpp send it, or with the first prompt-progress chunk when `return_progress` is set. A client
  that times the first chunk therefore measures prefill.
- Reasoning and content deltas are separate, then a finish-reason chunk and `[DONE]`.
- An error after the stream started is a `data:` chunk with the error object, then `[DONE]`.
- When `stream_options.include_usage` is true, a final empty `choices` chunk contains completed
  usage.
- Aggregate and streamed usage include cached prompt tokens and reasoning-token details. Choices
  carry `logprobs: null` when log probabilities were not requested, else
  `{"content": [...], "refusal": null}`. Aggregate assistant messages
  carry `refusal: null`, because refusal output is not supported.

### llama.cpp-compatible request observations

Every successful Chat Completions response includes a top-level `timings` object. This is a
llama.cpp-compatible response extension, not an OpenAI field. In a stream it is attached to the last
JSON chunk before `[DONE]`: the empty `choices` usage chunk when `stream_options.include_usage` is
true, otherwise the finish-reason chunk.

```json
{
  "timings": {
    "cache_n": 4096,
    "prompt_n": 4096,
    "prompt_ms": 83.0,
    "prompt_per_token_ms": 0.020263671875,
    "prompt_per_second": 49349.39759036145,
    "predicted_n": 129,
    "predicted_ms": 1140.0,
    "predicted_per_token_ms": 8.90625,
    "predicted_per_second": 112.28070175438596
  }
}
```

- `cache_n` is the exact Engine-proven reused prompt prefix and `prompt_n` is the remaining prompt
  suffix, so `cache_n + prompt_n` equals `usage.prompt_tokens`.
- Prompt time starts when admission commits that exact reuse choice and ends when the first output
  token is committed. Generation time starts at that first token and ends at the last committed
  output token. Generation speed therefore uses `max(predicted_n - 1, 0)` token intervals: the first
  token belongs to prompt latency and is not counted again as a decode interval.
- `predicted_n` counts decoded tokens. Two texts are committed at once, without a decode: the one
  that closes the thinking at its budget, and the end of an answer whose constraint leaves no other
  (the rest of a choice once it is the only one, the last brace of a JSON object, the stop token
  behind them). Their tokens are in `usage.completion_tokens`, and `injected_n`, present where there
  are any, counts them, so `predicted_n + injected_n` equals the usage. A request with `logprobs`
  decodes such an end too.
- Zero-token, one-token, zero-duration, and exact-cache-hit cases report finite zero rates rather
  than `NaN` or infinity.
- Speculative requests additionally include terminal `draft_n` and `draft_n_accepted` when draft work
  occurred.

**`timings_per_token`.** Set top-level `timings_per_token: true` on a streaming request to attach
the latest cumulative timing snapshot to each visible reasoning or content chunk and, when
`return_progress` is also enabled, to each prompt-processing chunk.

- During prompt processing the snapshot is prompt-only: `predicted_n`, `predicted_ms`,
  `predicted_per_token_ms`, and `predicted_per_second` remain zero until the first output commit.
  `prompt_ms` is the elapsed wall time since committed admission. The prompt rates span the
  processed suffix (`processed - cache`) tokens rather than the complete prompt.
- This does not enable terminal timings, which are always present.
- A model commit that is temporarily hidden by UTF-8, stop-string, reasoning, or tool-call buffering
  still advances the cumulative token count. The next visible chunk observes that committed
  frontier.
- The option increases response serialization and transport volume and is off by default.

**`return_progress`.** Set top-level `return_progress: true` together with `stream: true` to receive
prompt-processing chunks:

```json
{
  "prompt_progress": {
    "total": 8192,
    "cache": 4096,
    "processed": 6144,
    "time_ms": 41
  },
  "timings": {
    "cache_n": 4096,
    "prompt_n": 4096,
    "prompt_ms": 41.5,
    "prompt_per_token_ms": 0.020263671875,
    "prompt_per_second": 49349.39759036145,
    "predicted_n": 0,
    "predicted_ms": 0.0,
    "predicted_per_token_ms": 0.0,
    "predicted_per_second": 0.0
  }
}
```

- The `timings` object appears only when `timings_per_token: true` is also set. It reports the same
  prompt-only live snapshot as above. `time_ms` is integral milliseconds while `timings.prompt_ms`
  keeps sub-millisecond precision. The prompt rates cover the 2,048 processed suffix tokens so far.
- The initial event has `processed == cache`. Later cumulative events are published only after the
  corresponding prefill unit commits, may be coalesced when the consumer is slower than prefill, and
  never move backwards.
- The final event has `processed == total` and precedes the first output delta. For an exact
  full-prefix hit, the initial event already has `cache == processed == total` and no synthetic
  prompt work is reported.
- `time_ms` is elapsed wall time since committed admission. Clients may calculate actual suffix
  progress as `(processed-cache)/(total-cache)` when the denominator is nonzero.

### Multimodal request

Start the server with `--vision` before sending media:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Describe this image."}
      ]
    }],
    "max_tokens": 128
  }'
```

OpenAI image and video sources may be HTTP(S) URLs or base64 data URLs.

**Limits.**

- Text and media requests use one complete-prompt context contract. After chat-template rendering
  and media-token expansion, the result must fit Engine `--max-context`.
- The current Vision runtime also has a 32,768 merged-token envelope (131,072 raw patches). The
  effective Vision limit is `min(--max-context, 32768)`.
- There is no fixed image/video item-count limit. Item count is admitted through aggregate
  source-byte, decoded-pixel, raw-patch, Vision-token, and live-memory budgets.

**Media cache.**

- Cache misses run as independent decode, resize and BF16-pack tasks on a bounded host worker pool.
- Prepared payloads are keyed by SHA-256 of the acquired bytes plus modality. Repeated media in later
  requests reuses the exact immutable BF16 patch input. Concurrent identical misses use one
  single-flight build.
- `--media-cache-mib` bounds LRU-retained payloads. `--media-live-mib` bounds every cache-,
  request-, or runtime-referenced payload.
- Cache eviction does not invalidate a request reference. Live bytes are returned only when the final
  reference is released. With `--kv-lease-window` on, a request keeps its payloads until its answer ends,
  to resume from them (up to 208 MiB a request by default).
- A request-level preparation gate derived from the live limit prevents concurrent partial builds
  from deadlocking the memory account.

**Size errors.**

- An expanded prompt beyond `--max-context` returns HTTP 400 `context_length_exceeded`, including the
  prepared token count and configured context ceiling. Its message starts with
  `prompt is too long: the request exceeds the available context size`, the phrase agent harnesses
  (Claude Code, Pi and others) match to compact the conversation and retry.
- A media preprocessing resource rejection returns HTTP 400 `media_budget_exceeded`.
- HTTP 413 `request_too_large` is reserved for a raw request body that exceeds `--max-request-mib`
  before JSON parsing. It is not used for model-context or media resource errors.
- Request bodies are read uncompressed: a `Content-Encoding` such as `gzip` returns HTTP 415
  `unsupported_content_encoding`.

### Raw prompts: `POST /v1/completions`

The older OpenAI endpoint, for editors that complete code while you type and for base models. The
prompt goes to the model as written: no chat template, no tools, and nothing is read into the
answer, which is `choices[0].text`.

```bash
curl http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.5-9b",
    "prompt": "<|fim_prefix|>def area(r):\n    return <|fim_suffix|>\n\nprint(area(2))<|fim_middle|>",
    "max_tokens": 64, "temperature": 0
  }'
```

- `prompt` is a text, whose special tokens are read as such, or an array of token ids, or a list
  that holds one of either. A text gets the token a document starts with where the model has one
  (Gemma 4's `<bos>`) unless it begins with it; token ids are taken as they are.
- `max_tokens` is 16 where the request names no limit, as OpenAI documents it. `-1` is the server's
  `--default-max-tokens`.
- `logprobs` is a number, 0 to 20 alternatives a token, and answers in this endpoint's own form:
  `tokens`, `token_logprobs`, `top_logprobs` and `text_offset`, in characters of the answer.
- The sampling fields, `stop`, `stream`, `stream_options`, `seed`, `logit_bias`, `ignore_eos`, the
  output constraints, `timings_per_token`, `return_progress` and `ninferno.draft_tokens` are those of
  Chat Completions. A field the request leaves out takes the model card's value, but for the presence
  penalty: it is 0, since a completion repeats the names of its prompt.
- The drafter and the context cache work as for a chat.
- Refused with 400: several prompts in one request, `suffix` (write the model's own markers into the
  prompt), `echo`, `n` or `best_of` above 1.

## 7. OpenAI prompt caching

Chat Completions and Responses translate OpenAI cache hints into optional shared-prefix write
candidates:

| Hint | Effect |
|---|---|
| `prompt_cache_options` omitted | a default implicit candidate at the latest representable content boundary |
| `mode:"implicit"` | the same automatic candidate, requested explicitly |
| `mode:"explicit"` | disables that implicit write for the request |
| `prompt_cache_breakpoint:{"mode":"explicit"}` on supported content | an explicit candidate |

- One request carries at most four distinct writes. An implicit target occupies one slot unless it
  coincides with an explicit target. The remaining slots contain the latest explicit boundaries.
- Earlier schema-valid historical breakpoints are accepted but are not new write candidates. Exact
  reads of already-published prefixes do not require the request to repeat a marker.
- These fields are optimization hints. A legal boundary that cannot be represented as an exact
  rendered-token frontier is ignored without changing prompt content.
- `prompt_cache_key` (at most 256 bytes) is not an Engine session key or prefix identity;
  `safety_identifier` may carry up to 128 characters.
- Valid TTL/retention values are accepted, but NInferno does not promise their wall-clock residency.
  Physical retention follows the resource scheduler.

### Automatic system/developer shared prefix

OpenAI-protocol requests publish an automatic shared-prefix candidate at the last content. Agent
clients (Hermes, OpenCode, Copilot, MCP hosts) rarely send `prompt_cache_breakpoint`, so a new
session that shares only the system/developer head with an earlier one would prefill that head
again.

With automatic writes on, the server also publishes a `DefaultAutomatic` candidate at the end of the
contiguous leading system/developer run (Chat Completions `messages`, Responses `instructions` and
leading Items). Sibling sessions reuse that head without a client marker. The candidate takes one of
the four marker slots: when a request also carries the most explicit breakpoints, the oldest
explicit one is dropped, as for the last-content candidate. `prompt_cache_options.mode: "explicit"`
never adds it. `--no-auto-system-shared-prefix` turns it off for both protocols.

Requests sent at once that begin alike (an agent's subtasks) read the shared beginning once: the
others wait while the first one is read, and a full cache then makes room for that beginning as it
does for a client's own marker.

## 8. OpenAI Responses Core

NInferno implements the typed-Item and semantic-event core of the OpenAI
[Responses API](https://developers.openai.com/api/reference/resources/responses/overview). All
supported model instances use this same adapter and Engine route. It is intentionally not
advertised as full parity with OpenAI-hosted tools, durable cloud storage, background jobs,
Conversations, or compaction.

### Create a Response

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

The same endpoint works with OpenAI SDKs by replacing their base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-secret")
response = client.responses.create(
    model="qwen3.8-27b",
    instructions="Answer concisely.",
    input="What is speculative decoding?",
    max_output_tokens=128,
)
print(response.output_text)  # SDK helper derived from response.output
```

`output_text` is an SDK convenience property. It is not emitted as a top-level wire field. The wire
response contains typed `output` Items.

### Create request fields

| Field | NInferno Responses Core contract |
|---|---|
| `model` | required non-empty string; any name means the served model |
| `input` | string or typed Item array; it may be omitted or empty only when `previous_response_id` already supplies a user query |
| `instructions` | optional string, inserted before the reconstructed conversation for this request only |
| `previous_response_id` | optional ID of a retained local Response |
| `max_output_tokens` | non-negative integer; omission executes with `--default-max-tokens` but remains `null` in the Response object |
| `stream` | boolean; `true` selects Responses SSE rather than a JSON body |
| `store` | boolean, default `true`; controls local retrieval and continuation state |
| `temperature` | finite number in `[0,2]` |
| `top_p` | finite number in `[0,1]` |
| `metadata` | at most 16 string pairs; keys at most 64 characters and values at most 512 |
| `client_metadata` | Codex client extension; an object or `null`, accepted as opaque tracing metadata with no generation effect |
| `reasoning.effort` | `none` requests disabled thinking; other standard effort values pass to the selected template |
| `reasoning.summary` | omitted, `null`, or any string; every string requests the same fixed protocol placeholder without changing model execution, and the original value is echoed in the response |
| `chat_template_kwargs` | template parameters as a JSON object; standard options merge with typed fields |
| `preserve_thinking` | alias for `chat_template_kwargs.preserve_thinking`; conflicting values are rejected |
| `thinking_token_budget`, `thinking_budget`, `thinking_budget_tokens`, `reasoning_budget_tokens` | extension: a cap on the thinking tokens, a positive integer or `-1` for none ([thinking controls](#thinking-controls)) |
| `text.format` | omitted, `{"type":"text"}`, `{"type":"json_object"}` or `{"type":"json_schema", "name", "schema", ...}` (`name` required; strict or not), enforced as Chat Completions' `response_format` is ([constrained output](#constrained-output)); `client.responses.parse(text_format=...)` returns a Response whose `output_parsed` is the parsed object |
| `tools` | direct function definitions or namespace groups containing function definitions; see [Function tools](#function-tools) |
| `tool_choice` | `auto`, `none`, `required`, a named `{"type":"function","name"}` or `{"type":"custom","name"}`, or function-only `allowed_tools` with mode `auto` or `required`; `required` and a named tool are enforced by a constraint (an empty `allowed_tools` set leaves nothing to force); a namespaced selection carries both `namespace` and `name` |
| `parallel_tool_calls` | `true` by default; `false` is enforced: the output stops after the first call |
| `max_tool_calls` | non-negative integer accepted as a hosted-tool no-op; NInferno does not execute hosted tools |
| `truncation` | omitted or `disabled`; overlong input fails instead of silently dropping Items |
| `top_logprobs` | `0..20`: alternatives per token in `output_text.logprobs`; nonzero asks for log probabilities as the include below does |
| `service_tier` | omitted, `auto`, or `default`; the response reports `default` |
| `background` | omitted or `false` |
| `include` | omitted, empty, `"reasoning.encrypted_content"` (the local raw-reasoning mirror described below) and `"message.output_text.logprobs"` (the log probability of each output token after the reasoning, as Chat Completions reports them, in the message's `output_text.logprobs`: the terminal response, `response.output_text.done` and the message's done events; the `response.output_text.delta` events carry none. An output of tool calls alone has no `output_text` and so no log probabilities) |
| `stream_options.include_obfuscation` | optional boolean; accepted as a transport hint, but this local server emits no padding |
| cache and client hints | `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`, and explicit breakpoints follow [OpenAI prompt caching](#7-openai-prompt-caching); `safety_identifier` and `user` are accepted as client hints |

Unknown top-level fields fail with `unknown_parameter`. Recognized but unsupported features fail
with a field-specific 400 error instead of being silently ignored. When a rejection is caused by a
specific value, the error names that value (ASCII-escaped and truncated), its size where relevant,
and its location in the request. The location appears both in the error `param` (for example
`tools[0].function.name` or `messages[2].tool_calls[0].function.name`) and in the message text.

Unsupported Create fields include Conversations, prompt templates, context management, hosted
moderation, `include` values other than `reasoning.encrypted_content` and
`message.output_text.logprobs`, background execution, compaction, files/audio, and OpenAI-hosted
and MCP tools. Except for the two explicitly documented placeholders (`reasoning.summary` and the
local raw-reasoning mirror), these are compatibility boundaries rather than silently accepted
approximations.

### Input Items

String `input` is normalized to one user `message` with an `input_text` part. Array input accepts:

| Item | Supported form |
|---|---|
| `message` | roles `user`, `assistant`, `system`, and `developer`; string content or typed content array |
| `input_text` | message content part containing string `text` |
| `output_text` | assistant-message replay part containing string `text` |
| `refusal` | assistant-message replay part; its text enters assistant history |
| `input_image` | user- or assistant-message part with HTTP(S) or data-URI `image_url`; detail omitted, `auto`, `low` or `high` (one fixed preprocessing profile); requires server `--vision` |
| `input_video` | NInferno extension with HTTP(S) or data-URI `video_url`; requires server `--vision` and a model that takes video (Qwen 3.5/3.6/3.8; Gemma 4 takes images only) |
| `reasoning` | raw replay Item with `reasoning_text` content; summary/encrypted metadata may accompany raw text. An Item without raw text (a session carried over from OpenAI: summary and another server's `encrypted_content`) is echoed but left out of the prompt, with a note in the request log |
| `function_call` | completed assistant call with optional `id` and namespace, plus required `call_id`, `name`, and JSON-object string `arguments` |
| `function_call_output` | completed result with required `call_id` and optional matching name/namespace assertion; `output` may be a string or a non-empty array of `input_text`/`input_image` parts |

`input_file` with `file_data` (a data URI or base64 of a PDF) or `file_url` is read as a PDF
document ([PDF documents](#pdf-documents)); `file_id` is not supported.

Not supported: `input_audio`, image and file `file_id`, image detail other than
`auto`/`low`/`high`, partial tool Items, and other Item/content types. HTTP media URLs stored in a
response chain are fetched again when that chain is continued. Use data URIs when the historical
media bytes must be immutable.

**History assembly.**

- Contiguous assistant-owned Items form one assistant history turn in the representable order
  `reasoning` -> assistant message content -> `function_call`. Multiple message Items append their
  content parts, multiple calls retain declaration order, and a reasoning-only turn is retained.
- A `reasoning` Item between calls (a model that reasons before each parallel call) joins the turn.
  Its text follows the earlier reasoning, separated by a blank line, ahead of all the calls.
- An assistant message between a call and its result (LiteLLM's adapter sends a turn's calls before
  its text) is the text of that turn, ahead of the calls. A user, system or developer message there
  follows the results.
- A user, system, developer, or `function_call_output` Item ends the group. Reasoning behind the
  turn's message content or other reasoning fails with `invalid_assistant_history`.
- Results are validated by `call_id` and reordered to call declaration order before prompt
  rendering. Unknown, duplicate, or unrepresentable partial result sets fail with
  `invalid_tool_history`.
- Canonical input Items retain client order. Input Item IDs are preserved when supplied and generated
  otherwise. Duplicate IDs fail.
- System and developer message Items retain their positions in the input array. Top-level
  `instructions` is represented as a leading developer turn for the current request. Target-specific
  role lowering occurs only in the Qwen family frontend.
- An `input_text`, `input_image`, or tool-result part may carry
  `prompt_cache_breakpoint:{"mode":"explicit"}`. Write selection follows
  [OpenAI prompt caching](#7-openai-prompt-caching). Boundaries affect reuse opportunities, not
  prompt identity or output semantics. String message status/phase metadata is accepted but has no
  Qwen prompt representation.

### Function tools

Responses function definitions may be declared directly rather than inside Chat Completions' nested
`function` object:

```json
{
  "type": "function",
  "name": "get_weather",
  "description": "Get current weather",
  "parameters": {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"]
  },
  "strict": false
}
```

They may also be grouped in a Responses namespace:

```json
{
  "type": "namespace",
  "name": "mcp__weather",
  "description": "Weather service",
  "tools": [{"type": "function", "name": "get_current"}]
}
```

- NInferno gives each namespace/function pair a distinct internal Engine identity and restores the
  separate `namespace` and `name` fields in aggregate output, SSE events, and replayed Items. The
  same function name may therefore appear in different namespaces. Namespace members remain
  ordinary client-executed functions; this does not add a remote MCP executor.
- NInferno renders these definitions in the Qwen prompt and parses model output into separate
  `function_call` output Items. Each output has a protocol Item `id` (`fc_...`) and a distinct
  `call_id` (`call_...`). The client executes the function and sends a `function_call_output` Item
  in a later request.
- A call whose name is not in the current effective tool set is still published as a call, as vLLM
  and llama.cpp do. The client answers it as an unknown tool and the model recovers, where text
  would end the agent's turn and lose the parallel calls beside it. Declared names pick the call
  region first, so a quoted example of an undeclared call does not displace a declared call after
  it. Llama 3's JSON form, whose call opens like any JSON answer, still needs a declared name.
- `allowed_tools` with mode `auto` filters that set without changing declaration order (unless the
  server runs with `--tool-order sorted`, which renders every set sorted by name); mode `required`
  also forces a call among them (an empty `tools` list leaves no tool to call, and the answer is
  unconstrained text).
  `tool_choice:"none"` disables structured tool output even when the history contains earlier calls.
- Function definitions are request configuration rather than conversation Items. They must be sent
  again on tool-result turns.

**Hosted, custom and deferred tools.**

- NInferno does not execute tools, so hosted tools and remote MCP tools are rejected, except a hosted
  `web_search` tool: Codex declares one in every request, so it is left out of the prompt (a
  `tool_choice` that forces it is still rejected).
- A custom free-form tool (Codex declares its own built-ins, such as `apply_patch`, this way) is
  served to the model as a single-string-input function under its own name. Its call is answered as
  a `custom_tool_call` Item whose `input` is that string, streamed as
  `response.custom_tool_call_input.delta`/`.done`. `custom_tool_call` and `custom_tool_call_output`
  history Items are read back. `tool_choice` `{"type": "custom", "name"}` forces it. Its declared
  `format` (text, or a grammar with `syntax` and `definition`) is prompt metadata only.
- Output schemas and caller restrictions that exclude direct invocation are rejected because their
  semantics cannot be honored.
- A `tool_search` tool with `execution: "client"` (Codex keeps most of its tools behind one) is served
  as a function, and a call to it is answered as a `tool_search_call` Item. The tools of the
  `tool_search_output` the client sends back join the request's `tools`. A tool with
  `defer_loading: true` is offered only once such an Item has loaded it.
- Tools may also arrive as `additional_tools` input Items (`{"type": "additional_tools", "tools":
  [...]}`, as Codex sends them). Their tools join the request's `tools`, in input order (sorted by
  name under `--tool-order sorted`), and the
  Item makes no message. A later Item may define a tool or namespace again. The latest definition
  replaces the earlier one where it stands, and a namespace keeps the description it was first
  declared with.

**Agents and compaction (Codex).**

- An `agent_message` Item is a user message with the text of its parts; `multi_agent_call` and
  `multi_agent_call_output` are read as a call and its result. NInferno runs no agents itself.
- A `compaction_trigger` as the last Item asks the model for a summary of the conversation. The answer
  has the summary as a message and, when it is complete, as a `compaction` Item, whose
  `encrypted_content` is that text and is **not encrypted**. A `compaction` Item in a later input
  stands for the conversation it summarizes; one from another server cannot be read and is left out
  with a note in the request log.

### Response object and usage

A terminal wire response has `object: "response"`, one of `completed`, `incomplete`, or `cancelled`
in `status`, and a typed `output` array. NInferno may emit:

- a `reasoning` item containing raw `reasoning_text` (with a placeholder summary if
  `reasoning.summary` is requested);
- an assistant `message` containing an `output_text` part;
- one or more `function_call` Items (`custom_tool_call`, `tool_search_call` for those tools);
- a `compaction` Item, when the input ended in a `compaction_trigger`.

When `include:["reasoning.encrypted_content"]` is requested, reasoning Items also carry an
`encrypted_content` equal to their raw `reasoning_text`. This field is **not encrypted** and
provides no confidentiality.

Status:

- Ordinary model/string stops produce `completed`.
- Output-token or context-capacity exhaustion produces `incomplete` with
  `incomplete_details.reason: "max_output_tokens"`.
- Errors accepted after an SSE response has started produce `response.failed`. Validation and
  preparation errors remain normal HTTP error responses.
- `completed_at` is populated only for completed Responses.
- A reasoning-only incomplete result contains no invented empty assistant message.

Usage is checkpoint-native:

```json
{
  "input_tokens": 42,
  "input_tokens_details": {"cached_tokens": 17},
  "output_tokens": 12,
  "output_tokens_details": {"reasoning_tokens": 5},
  "total_tokens": 54
}
```

- `input_tokens` includes the chat template and expanded media tokens.
- `cached_tokens` is the exact checkpoint-proven prompt prefix reused by the Engine.
- `output_tokens` is the count of accepted generated token IDs, including a withheld stop token when
  applicable.
- `reasoning_tokens` is counted in the Qwen output decoder while accepted tokens are still in the
  reasoning channel. It is not estimated by re-tokenizing decoded text. A reasoning channel that
  carried no text counts 0, because its markers are not reasoning. (Gemma 4 opens and closes an
  empty thought after a tool result with thinking off.)

### Responses streaming

Set `stream:true` for semantic Server-Sent Events. Every frame uses both the SSE event name and a
matching JSON `type`, and every JSON event has a monotonically increasing `sequence_number`:

```text
event: response.output_text.delta
data: {"type":"response.output_text.delta","sequence_number":7,...}

```

The normal lifecycle is:

1. `response.created`, then `response.in_progress`;
2. `response.output_item.added` and `response.content_part.added`;
3. zero or more `response.reasoning_text.delta` or `response.output_text.delta` events;
4. matching `*.done`, `response.content_part.done`, and `response.output_item.done` events;
5. exactly one `response.completed`, `response.incomplete`, or `response.failed` terminal event.

- **Summary events.** For a reasoning Item requested with any string-valued `reasoning.summary`, its
  `response.output_item.added` and `.done` payloads carry the same placeholder summary. Immediately
  after the Item is added, the stream emits `response.reasoning_summary_part.added`,
  `response.reasoning_summary_text.delta`, `response.reasoning_summary_text.done`, and
  `response.reasoning_summary_part.done` with `summary_index:0`, then continues with the raw
  `reasoning_text` content lifecycle. Omitted or `null` summary requests emit none of these summary
  events and retain an empty Item `summary` array.
- **Encrypted-content mirror.** For `include:["reasoning.encrypted_content"]`, the in-progress
  `response.output_item.added` Item omits `encrypted_content`, because the complete reasoning text is
  not available yet. `response.output_item.done` and the terminal Response output contain the same
  complete raw mirror. A response with no reasoning Item emits no encrypted placeholder.
- **Function arguments.** They use `response.function_call_arguments.delta` and `.done`. IDs, output
  indices, and content indices remain stable, and concatenated deltas equal the terminal Item.
- **No `[DONE]`.** Responses SSE does not emit the Chat Completions `[DONE]` sentinel.
- **Tool markup.** With tools enabled, ordinary answer text still streams immediately. Only an
  ambiguous `<tool_call>` suffix or the structured tool region is held. Malformed tool markup is
  flushed back as ordinary text without losing bytes.

### Local response state and resources

`store` defaults to `true`. Stored Responses live only in this server process and are bounded by an
LRU store (`--response-store-max-records`, `--response-store-max-mib`). They are lost on restart and
are not OpenAI's durable cloud retention service.

- **`previous_response_id`** reconstructs the complete stored input/output Item history before the
  new input. The current `instructions` value is placed first but is not saved into the continuation
  context, matching the Responses rule that previous top-level instructions do not carry forward.
  The reconstructed prompt follows the ordinary Engine path, so compatible checkpoint reuse applies
  naturally.
- **`preserve_thinking`.** A stored Response also retains its resolved value. A child which omits the
  field inherits the parent value. An explicit different value creates a new semantic branch; prompt
  rendering and identity still determine reuse. Changing the boolean alone never invalidates an
  exact checkpoint already proved compatible by the model runtime.
- **Session key.** For Engine-local reuse, a stored root Response receives one bounded session key
  derived from its response ID, and every `previous_response_id` child inherits that key.
  `store:false` roots remain anonymous. A `store:false` child may read its inherited session
  checkpoint but does not replace the stored chain's latest endpoint. Response-store eviction or
  deletion removes the HTTP object, not an independently retained Engine checkpoint; the latter
  remains bounded by the Engine's own retention and pressure policy. No session key or cache marker
  is added to the HTTP schema.

Resource behavior:

| Endpoint | Contract |
|---|---|
| `GET /v1/responses/{id}` | returns the stored terminal object, or 404 `response_not_found`; stream recovery and non-empty `include` are rejected rather than ignored |
| `DELETE /v1/responses/{id}` | removes public retrieval and returns `response.deleted`; descendant contexts already retained by other Responses remain usable |
| `GET /v1/responses/{id}/input_items` | returns normalized Items supplied to that request; supports `after`, `limit` `1..100` (default `20`), and `order` `asc\|desc` (default `desc`); image URLs are redacted unless `include=message.input_image.image_url` |
| `POST /v1/responses/{id}/cancel` | explicitly fails because background execution is unsupported |
| `POST /v1/responses/compact` | explicitly fails with `compaction_not_supported` |

- `store:false` Responses cannot be retrieved or used as `previous_response_id`. LRU eviction,
  explicit deletion and a restart (the store is in process memory) also make an ID unavailable.
  Naming one as `previous_response_id` fails with status 400 and `previous_response_not_found`,
  the answer on which OpenAI clients resend the full input without it.
- A request whose input and `previous_response_id` context alone exceed the configured store
  capacity fails with `response_store_capacity_exceeded` and status 400 before generation. One whose
  output then makes the Response larger than the store is answered unstored: the Response says
  `"store": false` (it cannot be retrieved or named as `previous_response_id`) and the server logs a
  warning, rather than discarding the generated answer.

### Responses input token count

`POST /v1/responses/input_tokens` uses the same prompt path as Create and does not run generation.
It accepts `model`, `input`, `instructions`, `previous_response_id`, reasoning, function tools and
tool choice, supported text/truncation values, and the `preserve_thinking` extension. Parent lookup,
call-ID normalization, template rendering, and media expansion are therefore identical to the
corresponding Create request.

```bash
curl http://127.0.0.1:8080/v1/responses/input_tokens \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","input":"Count this prompt."}'
```

```json
{"object":"response.input_tokens","input_tokens":11}
```

## 9. Anthropic Messages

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

The request `model` is any non-empty local proxy label. It is echoed in the response and does not
select the resident artifact.

### Messages and system text

The endpoint accepts top-level System text, ordered User/Assistant/System history, text and image
blocks, Thinking history, tool-use history, tool results, user-defined tools, aggregate responses,
and Anthropic SSE.

- Consecutive User or Assistant messages are joined without adding separators. Mid-conversation
  System messages retain their input position.
- A final text-only Assistant message is an Assistant prefill: generation continues its existing
  text instead of opening another turn, from exactly the text sent: white space at its ends counts,
  also where the chat template trims a message. Assistant prefill cannot contain media, Thinking, or
  tool calls and cannot start with Thinking enabled.
- **Claude Code billing header.** Claude Code may place its attribution metadata in the first block
  of a top-level System array. If that block is a text block beginning exactly with
  `x-anthropic-billing-header:`, NInferno consumes the whole block before token counting, prompt
  preparation, and cache identity construction. The rule is positional: a string-form System value,
  a later array block, or an inline System message with the same text remains ordinary prompt
  content. A `cache_control` marker attached to the consumed block is consumed with it rather than
  moved to adjacent content.

### Limits and stops

- `max_tokens` is optional for local clients and otherwise uses `--default-max-tokens`. A positive
  value is the complete output budget. `max_tokens:0` is rejected, because NInferno does not
  expose a completed zero-output cache-prewarm lifecycle.
- `temperature`, `top_p`, `top_k`, and `stop_sequences` enter Engine execution. Chat `stop` and
  Messages `stop_sequences` take at most 16 strings; an empty one is ignored.
- A matched custom stop is returned as `stop_reason:"stop_sequence"` together with the actual
  `stop_sequence`. Context exhaustion returns `model_context_window_exceeded`.

### Thinking

- Thinking supports `disabled`, `adaptive`, and `enabled`. Enabled Thinking requires
  `budget_tokens >= 1024`, and that budget is passed to the Engine.
- Unlike the Anthropic API, a budget at or above `max_tokens` is accepted. The output limit ends
  thinking before the budget can, so the budget takes no effect. Clients such as Qwen Code send a
  fixed budget while shrinking `max_tokens` to the context left.
- Visible Thinking is returned with an opaque compatibility signature. SSE emits its
  `signature_delta` before closing the block. Request lowering reconstructs the local prompt from
  the visible `thinking` text and treats `signature` as non-semantic transport metadata, so retained
  history remains usable across serve restarts.
- `display:"omitted"` (Claude Code sends it in headless mode) returns Thinking blocks with empty
  `thinking` text and streams no `thinking_delta`. The reasoning travels base64url-encoded in the
  signature, and an echoed empty block with such a signature restores exactly that text, so the
  next prompt equals the visible-Thinking one. The signature is not encrypted: it hides the
  reasoning from display, not from the client.
- `preserve_thinking` remains a NInferno extension for closed-turn reasoning history.
  `output_config.effort` passes its protocol-validated value to the selected template. With
  `thinking: {"type": "disabled"}` there is no reasoning for it to scale: the request is served
  without it, and `notes` says so.

### Tools

- User-defined, non-strict tools support `name`, `description`, object `input_schema`, and
  `input_examples`.
- `tool_choice` `auto`, `none`, `any`, and a named `tool` are executable. `any`, a named tool,
  `strict:true` arguments, and `disable_parallel_tool_use` attach a tool-call constraint that
  enforces them.
- Tools may change inside the conversation. A `role: "system"` message can hold `tool_addition` blocks
  (with a `tool_reference` to a declared tool, or a `tool_definition` that carries a new one) and
  `tool_removal` blocks, and a `tool_reference` in a `tool_result` loads the tool it names, as Claude
  Code's own tool search answers. A tool with `defer_loading: true` is offered to the model only once
  one of these names it; the request log notes how many were not. The template renders one tool list
  ahead of the messages, so a change of the list makes the next request read the conversation again.
- Rejected, because their loader or executor is absent: tools that exclude direct model calls,
  Anthropic-provided/server tools, toolsets (MCP among them), and containers.
- `tool_result` preserves text/image order and marks `is_error:true` explicitly in the model prompt.
  For a visible Assistant tool-use turn, the next User turn must provide exactly one leading result
  for every declared ID. Valid results are matched by ID and normalized to call order. A history
  that begins with results remains valid as a truncated or imported conversation.

### Cache control

- Block-level ephemeral `cache_control` on tools and supported System/User/Assistant/tool-history
  blocks creates explicit shared-prefix candidates. At most four distinct block-level breakpoints
  are accepted.
- Request-level `cache_control` targets the last cacheable block. It merges with an explicit
  breakpoint at the same target and TTL, conflicts at the same target with a different TTL, and
  needs an available fifth slot when four different explicit targets already exist.
- **Claude Code's auto mode** has each action checked by a request of its own, whose transcript grows
  in front of a closing `</transcript>` block. That block gets a breakpoint before it when the last
  User turn holds a `<transcript>` block as well and one of the four slots is free, so the next check
  reads the new action and the instructions only. The prompt is unchanged.
- TTL must be `5m` or `1h`. It is a protocol hint, not a wall-clock residency guarantee.
- NInferno maps representable boundaries to exact prompt frontiers and ignores a legal but
  unrepresentable advisory boundary without changing the prompt. Reuse still requires exact rendered
  identity and can read an existing owner without another `cache_control`.
- Aggregate usage reports verified reused tokens in `cache_read_input_tokens` and leaves cache
  creation unknown. Streaming emits `message_start` after Engine admission commits the prefix
  selection and before transfer/prefill output, so its uncached/cache-read split is already exact.
  Terminal cumulative usage matches the aggregate response.

### PDF documents

A PDF reaches the model as text: a `<document>` element with the title (the block's `title`, or the
OpenAI `filename`) and context, then one `<page number="N">` element per page with that page's
text layer. All three protocols take it: an Anthropic `document` block (base64 or URL source), an
OpenAI Chat `file` part (`file.file_data`) and a Responses `input_file`. The PDF counts against the
request's media byte budget; it needs no vision.

The text comes from pdfium, loaded when the first PDF arrives: `libpdfium.so` (`pdfium.dll` on
Windows) at the path in `NINFERNO_PDFIUM` (tried first), beside `ninferno-serve`, in the release's
`lib/`, or on the system library path. Without it a PDF is refused (`documents_not_supported`) and nothing else
changes. A page without a text layer (a scan, a figure) reaches a vision server as the page's
image (at most 150 dpi and about 2 megapixels, up to 100 such pages per document), in its place
among the pages; a text-only server marks it as unread and refuses a PDF with no text at all.
Refused as well: a password-protected or unreadable PDF (`invalid_document`) and one past 1000
pages (`document_too_large`).

### Rejected and ignored content

- Documents with a text source (`source.type` `text`) or text content blocks (`content`), in a
  message or a tool result, are read as text: a `<document>` element with the block's `title` and
  `context`. No citations are produced.
- PDF documents (`source.type` `base64` with `application/pdf`, or `url`) are read by their text
  layer ([PDF documents](#pdf-documents)).
- Rejected, with the missing capability identified: Files API sources, Search Results,
  Structured Outputs, server-tool results, container uploads, and other execution-dependent
  blocks.
- Do not block an otherwise executable request: metadata, service tier, inference geography,
  protocol-version/beta headers, cache TTL, and unknown advisory fields.

### Errors and streaming

- Every Messages response carries a `request-id` header: the client's own `X-Request-Id` when it is
  a plain token, as on the OpenAI paths ([request IDs](#request-ids)), else a `req_…` id. Error bodies also carry `request_id` and use
  Anthropic error categories.
- Local admission overload maps to HTTP 529 and queue/media timeouts to HTTP 504.
- Streaming owns the full Anthropic block lifecycle for Thinking, text, and tool use.

### Token counting

`POST /v1/messages/count_tokens` uses the artifact's tokenizer, chat template, and media expansion
without generation. It shares the same prompt normalization, tools, Thinking mode, Assistant
prefill, media processing, and cache-marker interpretation as Messages. Output-only sampling and
streaming fields do not affect the count.

```bash
curl http://127.0.0.1:8080/v1/messages/count_tokens \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Count this prompt."}]
  }'
```

## 10. Authentication, CORS and exposure

### API key

Pass `--api-key VALUE` to require the same value as an OpenAI bearer token or Anthropic `x-api-key`
header. Other users of the host can list a command line, so the key can instead come from a file
(`--api-key-file PATH`, a file holding the key alone on one line) or from the `NINFERNO_API_KEY` environment variable, which is
read when neither flag is given.

- `GET /health` and CORS preflight requests remain unauthenticated.
- An empty value is refused at startup (it would otherwise serve without authentication).
- The key is compared in constant time.

```bash
curl http://127.0.0.1:8080/v1/models \
  -H 'Authorization: Bearer local-secret'
```

### CORS

`--cors` adds permissive browser CORS headers.

- Its preflight answer allows whatever request headers the browser asks for (browser SDKs add their
  own, such as `x-stainless-*`), grants a public page's Private Network Access request, and may be
  cached for ten minutes.
- It is disabled by default. Then a request that carries an `Origin` header (a browser page's,
  cross-site or DNS-rebound) is refused with HTTP 403 `cross_origin_request`, except
  `GET /health`. Otherwise a page could run generations through a "simple request" (a `text/plain`
  or form body needs no preflight).
- curl and the OpenAI and Anthropic SDKs send no `Origin`.

## 11. Server options

The tables list executable defaults. Run `./build/apps/ninferno-serve --help` for the exact option
contract.

### Model source

| Option | Meaning | Default |
|---|---|---:|
| `--recipe NAME` | conversion recipe of a hub model or checkpoint | the official one |
| `--quant LABEL` | the GGUF quantization of a hub model | NVFP4, MXFP4, Q8_0, BF16, ... in that order |
| `--prepare-only` | fetch and convert what a start takes, then exit | off |
| `--build-manifest` | as the first argument: print what this binary holds of the generic GEMM kernels and the compilers that built it as JSON, then exit, no GPU and no model ([build manifest](#build-manifest)) | off |
| `--plan` | print the plan ladder, the rung the free memory picks now and the advice, then exit without serving ([automatic context selection](#automatic-context-selection)) | off |
| `--json` | with `--plan`: print it as JSON | off |
| `--no-load` | with `--plan`: plan without loading or downloading the weights and without a GPU, from the model's header or config ([the plan without the weights](#the-plan-without-the-weights)) | off |
| `--plan-device NAME` | with `--plan --no-load`: plan for a named board of the PCI-ID table (`"RTX 4090"`, `0x2684`, then `,headless`/`,display`, `,linux`/`,wddm`) instead of the CUDA device | the CUDA device |
| `--plan-idle` | with `--plan --no-load`: plan the idle card, and put what a start right now would get at the free memory beside it (`now`); ninferno-ui plans a model converted here this way. The exit code then says whether the idle card fits (0) or not (2); `now.fits_now` says whether a start right now would | the free memory now |
| `--plan-free-now BYTES` | with `--plan --no-load --plan-idle`: the card's free memory as the caller reads it (NVML), for `now` where serve cannot read it itself: a card too busy to open a context still names its board. ninferno-ui passes it. Refused without `--plan-idle` or with `--plan-device` | none (serve's own reading) |
| `--with-drafters` | always attach the drafters of a GGUF hub model (a separate download), and fail the start when one cannot be had | attached when the speculation rests on one |
| `--drafter-download auto\|off` | `off`: never download a separate drafter (the model's own MTP layers still draft); refused with `--with-drafters` or `--spec dflash`/`dflash2` without `--drafter` | `auto` |
| `--model-id ID` | override the public OpenAI model alias | the artifact's `metadata.name`, else its file name; a Hugging Face id when serving one |
| `--chat-template FILE` | local Jinja chat template | the artifact's |
| `--device N\|pci:BUSID\|GPU-UUID` | the GPU: N counts GPUs in PCI bus order, as nvidia-smi does (0 first); `pci:0000:01:00.0` or `GPU-<uuid>` (`nvidia-smi -L`) names one board. | `0` |

### Network and access

| Option | Meaning | Default |
|---|---|---:|
| `--host H` | listen address | `127.0.0.1` |
| `--port N` | listen port | `8080` |
| `--api-key KEY` | required bearer or `x-api-key` value | unset |
| `--api-key-file PATH` | the same key read from a file (one line) | unset; `NINFERNO_API_KEY` when neither is given |
| `--cors` | permissive browser CORS headers | off |
| `--remote-media auto\|on\|off` | whether http(s) media URLs in requests (images, videos, PDF documents) are fetched, never from private or loopback addresses; `auto` fetches only while `--host` is loopback (it sees only that address: behind a proxy or tunnel to a loopback server, pass `off`; ninferno-ui does when it listens beyond loopback). A URL not fetched is HTTP 400 `remote_media_disabled`; the start logs one `remote media \| ...` line | `auto` |
| `--max-request-mib N` | body-size limit before JSON parsing (a body nesting arrays and objects deeper than 128 levels is refused with HTTP 400) | `384` |
| `--request-body-min-kib-per-sec N` | a request body must grow by at least N KiB/s over every 10 seconds, else the read stops with HTTP 408 `request_body_too_slow` and the connection closes; `0` off | `16` |
| `--max-request-json-values N` | most JSON values (scalars, arrays, objects, object keys) a request body may hold; more is HTTP 400 `request_json_too_large`, stopped while the body is parsed. Each value costs about 100 bytes of memory whatever its text size, so this, not `--max-request-mib`, bounds the parse | `1000000` |
| `--max-request-messages N` | most messages in one request (Responses: `input` Items); more is HTTP 400 `too_many_messages` before the prompt is parsed or rendered | `16384` |
| `--drain-timeout-ms N` | longest wait for requests in flight after SIGTERM/SIGINT | `60000` |
| `--health-stall-ms N` | `/health` is 503 while the Engine has work and makes no progress this long; `0` off | `60000` |

### Memory, context and concurrency

| Option | Meaning | Default |
|---|---|---:|
| `--max-context N` | logical context ceiling of each sequence; a prompt whose bytes alone prove it longer (no token covers more bytes than the vocabulary's longest) is refused before it is tokenized to its end | auto: the model's own, or the longest multiple of 64 (at least 1024) that fits |
| `--kv-capacity N\|auto` | explicit shared Main Text KV capacity, or maximize it from remaining GPU memory | omitted means `auto` with an automatic context, or with an explicit one and several slots (at most `--max-concurrency` x `--max-context`, at least one context); `--max-context` with one slot |
| `--kv-auto-headroom-mib N` | MiB the automatic KV capacity leaves free for the CUDA driver's own allocations; needs an automatic capacity (refused with an explicit one); 0 disables the reserve, and then allocations the planner does not model may fail at startup or during execution | `32` |
| `--max-concurrency N` | maximum admitted requests; valid range `1..8` | `1` |
| `--max-pending-requests N` | additional requests allowed to wait for admission | `16` |
| `--pending-timeout-ms N` | maximum preparation-plus-admission wait | `600000` |
| `--prefill-chunk N` | text-prefill chunk; omitted, an MoE on a GPU generation with lab constants (Ada) takes the configuration choice's widest chunk (2048 or 4096 where the prompt fills it: an MoE's prefill grows with the tokens each expert takes) | `1024`; an MoE, and any model on a GV100 or another Volta board, with `--max-concurrency 1` up to 4096 where the memory has room after the context ([automatic context selection](#automatic-context-selection)); halved down to 128 when needed; an explicit value is kept |
| `--kv-lease-window N` | KV a request reserves past its prompt at admission, in output tokens (at least one speculative round); it extends the reservation as it decodes, releasing idle cached context when the pool is short. When a reservation still cannot grow, the request admitted last leaves its lane (recompute preemption, as in vLLM: the older requests keep running), its conversation cached like a cancelled one's, and queues again at the head to resume from its text once another request has finished, recomputing only what the cache lost; its stream does not break. Penalties, an output constraint and a thinking budget go on where they were (never while the closing tokens of a thought are pending). A request whose images and videos hold more than an eighth of what `--media-live-mib` leaves beside the largest prompt (208 MiB by default, about 18 megapixels) cannot resume and waits instead, its KV kept and no request admitted meanwhile, while the others run and free pages; only when every running request waits does the one admitted last end early, with `device_memory` as its reason in the request log and beside `finish_reason` `length` (`stop_reason` in Chat Completions, `incomplete_details.reason` in Responses; Messages: `model_context_window_exceeded`). An agent client asking `max_tokens` 32000 no longer holds a whole context while it answers in a few hundred tokens. Where the pool does not bind it costs nothing measurable (RTX 4090, RTX 5090, A100: decode at 24K and C1/C4 within noise); `0` reserves the whole output budget | `4096` |
| `--ring-pages N` | Gemma 4 without shared keys (12B, 26B, 31B): pages of 64 tokens of the sliding layers' rings for each request and each cached state, in one pool for all of them, never less than one whole ring. A request has the pages of its text, up to a whole ring (17 for the 1,024-token window), so the pool may be smaller than all the rings together. Where it is short, cached states move to the Host or are dropped, a request's own last, then the request admitted last leaves its lane and resumes, as with `--kv-lease-window`; a request that cannot resume reserves the rings of its whole answer. Other models ignore it. `0`, or omitted: whole rings, and fewer where the context would be below 32,768 tokens beside a drafter or 16,384 without one ([automatic context selection](#automatic-context-selection)); the start log's `context | the sliding layers' rings` says what they hold | the plan's |
| `--concurrent-prefill` | admit waiting requests while others prefill: the prefilling requests take chunks in turn (a later request's first token comes sooner, an earlier long prompt's later); output unchanged | off |
| `--answer-share PERCENT` | what running answers keep of the GPU, `0..90`, once another request's prompt has been read beside them for half a second; its chunks then take about 150 ms at most. More of it makes the answers faster and that prompt's first token later; `0` gives the answers one round a chunk of the full width. Under `--concurrent-prefill` every request has an equal share instead | `20` |
| `--kv-dtype auto\|bf16\|int8\|fp8\|nvfp4\|k8v4` | KV-cache storage; see below. `auto`: the [configuration choice](#the-plan-without-the-weights) for the model on this GPU (the family's codec where the GPU generation has no lab constants) | `auto` |
| `--sliding-kv-dtype bf16\|fp8` | the sliding-window layers' rings (Gemma 4, the dense decoders that have them): `fp8` keeps E4M3 codes with an FP32 scale per row, about half the StateImage bytes ([FP8 keys and values](#fp8-keys-and-values)); a model without sliding-window layers refuses `fp8`. Omitted, the rings follow the KV cache: `fp8` under a narrower KV codec where the family's rings take it, else `bf16` | follows the KV cache |
| `--state-dtype f32\|bf16\|f16` | the recurrent state of the Qwen 3.5/3.6/3.8 Gated DeltaNet layers: `bf16` and `f16` halve every state slot and cached state image (`f16` rounds eight times finer, within FP16's range); the recurrence still runs in FP32 and rounds the state to the storage when it stores it and at every 16-token chunk end of a prefill call, so a prefill cut on the chunk grid (a prefill chunk size, a cache capture or restore) leaves the bytes as they are. Omitted, the state is one step finer than the KV cache: `f32` under a `bf16` KV cache and under `--activations exact`, else `f16` (the startup's capacity line says which). One wide call and the same tokens one call each still round differently, so `--activations exact` refuses an explicit `bf16` or `f16`, as do the other families (Nemotron-H keeps its Mamba2 state in FP32). Measured on Qwen3.8 27B: a 16K stepwise decode with `f16` stays closest to FP32 prefill logits (KLD 0.0018, top-1 98.1 %; `bf16` 0.0052 / 97.0 %), and batched decode (C4, C8) is up to 5 % faster on consumer GPUs, flat on the A100 | `f16` (Qwen 3.5 fast), else `f32` |
| `--activations exact\|fast\|int8` | numeric mode; see below. Omitted, the configuration choice picks it (`fast` unless `exact` costs under about 11 % of a typical request's time, and on a GPU generation without lab constants) | chosen (`fast`) |
| `--rope-yarn-factor F` | Qwen 3.5/3.6: rotate with YaRN over the checkpoint's own context and admit `F` (`1..64`) times it. Other families refuse any other value. | `1` |
| `--host-table auto\|device\|host\|disk` | Where a model's host table lives (Qwen4's 11-22 GB engram): `auto` places it in pinned host memory the GPU reads through PCIe; where this machine cannot pin the table now (#1373), in the artifact's file on the disk, its rows read a call at a time through a RAM row cache (`disk`); `device`; `host` (refused with `host_ram_short` when the RAM cannot pin it); `disk` (MTP or plain decode only: a DFlash round drafts inside the round, past the host's staging). On the disk a call's rows cost a few percent of decode (RTX 3090, Qwen4-35B-A3B UD-IQ3_XXS: -4.6 %); the outputs equal the RAM placement's. Other models have none. | `auto` |
| `--host-table-cache PERCENT` | Under `--host-table disk`, the share of the table's rows the RAM row cache keeps (1-100; Qwen4: 0.35 GB a 3 %). | `3` |
| `--expert-offload off\|auto\|MIB` | Keeps a MoE model's routed experts in host memory and the most used of them in a GPU cache (Qwen4, Qwen 3.5 and 3.6 MoE, Gemma 4 MoE, Mistral 5 Nano, Nemotron-H, Inkling 2 and gpt-oss models with GGUF, NVFP4, MXFP4 or groupwise expert banks; Gemma 4 runs its experts through the generic expert Op; an NVFP4 expert must be whole blocks of 32 rows; `--expert-cpu` stays off for Gemma 4, Inkling 2 and gpt-oss (their activations are not in the CPU pool) and for a file whose experts have their gate and up matrices in two formats; for any other model `--plan` and the start refuse it, before the weights load; probe stage): a call's missed experts are copied over PCIe into the cache (in place of the one the calls of the last tokens asked for least), a prefill call's into staging slots. `auto` gives the cache what the plan leaves free beside the cheapest plan that still holds a 32K-token request (or the asked context, when lower) at the asked chunk and concurrency; where that holds every expert, the model runs as without the option; a number is the cache in MiB. A prefill chunk left automatic starts at 4096; with `--max-concurrency 1` and a cache given in MiB it is up to 32768 where the memory beside the cache, the context and the cached states holds it, so that a long prompt copies the experts the cache lacks once (30,000 tokens: 1.6 to 3.4 times as fast). Where it does not hold it, and with `auto`, the cache lends its own memory to such a call for its time, as long as no other request decodes; an explicit `--prefill-chunk` is kept. Lets a model larger than the GPU run (Qwen4-35B-A3B UD-Q4_K_M on a 12 GB card: 64-99 tok/s) and trades a little speed for KV where it fits (RTX 3090: 237 vs 266 tok/s, 177K vs 52K tokens). Where the host cannot pin every routed layer's experts either, the last layers' experts stay in the model's file and each call reads the ones it misses from there (through the page cache; prefill-width calls read most of a layer), so the model still starts (Qwen4-35B-A3B UD-IQ3_XXS on an RTX 2080 Ti with 30 GB of RAM: 17 of 41 layers in the file, 30 tok/s at one request); such layers start with an empty cache, take no CPU experts and are not prestaged. Without the option the start takes `auto` by itself where the whole model does not fit the card, where it cannot hold what the requests need (one of 32,768 tokens or of the context asked for, and 8,192 a request in the pool) and `auto` holds more, or where the requests are priced more than 20 % faster so; and only where the host can pin every routed expert beside its margin (an eighth of its memory, 4 GiB at least) and the cache would not hold them all. The start then says which of the three it was and how much it pins; `off` keeps the whole model on the card (DECISIONS 469). | `auto` where that start is the better one, else `off` |
| `--expert-cpu on\|off` | Under `--expert-offload`, computes part of each call's missed experts (4 or more) on the CPU with ggml's dots instead of copying them; K-quant expert banks only (+9-17 % on 12-24 GB cards; IQ formats' CPU dots are slower than the copy). The CPU's dots quantize the activations their own way, which moves the output (Qwen4-35B-A3B UD-Q4_K_M on an RTX 3090, 4 GiB cache: mean KLD 0.0125 and 95.7 % top-1 agreement against every expert on the GPU, perplexity within 0.1 %), and which experts miss depends on what earlier requests left in the cache, so with it on the output is not reproducible across requests. | `off` |
| `--no-cuda-graph` | disable CUDA Graph decode | graphs on |
| `--decode-steps auto\|N` | ordinary decode steps per round, `1..32` ([decode round pacing](../cli.md#decode-round-pacing)) | `auto` |
| `--decode-wait auto\|spin\|block` | how the host waits for a round's end | `auto` |
| `--cuda-sync spin\|blocking\|yield\|auto` | CUDA device synchronization schedule ([CUDA synchronization](../cli.md#cuda-synchronization)) | `spin` |
| `--context-cost-presets FILE` | optional runtime context-cost preset registry | generic + compiled defaults |

**`--kv-dtype`.** `auto` takes the model family's format:

| Family | `auto` picks | Accepted |
|---|---|---|
| Qwen 3.5/3.6/3.8 | `int8` | `bf16`, `int8`, `fp8`, `nvfp4`, `k8v4` |
| dense decoders (gpt-oss, Llama, Mistral, Granite, Muse Glimmer, ...) | `fp8` on GPUs that convert FP8 in hardware (sm_89 on: Ada, Hopper, Blackwell); `bf16` below | `bf16`, `fp8` |
| Gemma 4 | `fp8` on sm_80 on (on RTX 30 int8 codes, and under `exact` `bf16`), `bf16` below; the sliding rings follow | `bf16`, `fp8` |
| Nemotron-H | `bf16` | `bf16`, `fp8` |

`int8`, `nvfp4` and `k8v4` are Qwen 3.5/3.6/3.8 formats. Other families refuse the formats they do
not take at startup.

**`--activations`.**

- `exact`: 16-bit activations on every quantized linear, so an answer does not depend on batch
  neighbours, prompt cuts, the prefix cache or speculation: BF16, or for the GGUF block formats of
  the ring tile 16-bit integers of one scale per 256 values, whose products add up in integers. It
  is slower, most at high concurrency and in NVFP4 prefill. Under `exact`, attention splits the KV cache by its row (the
  `--max-context`), so the guarantee holds within one server: another `--max-context` can change
  the last bits. A model with no BF16-activation route for a layer refuses `exact` at startup.
- `fast`: on wide calls NVFP4 activations in four bits and, for integer weights recorded `AllowA8`
  (the GGUF block formats Q4_0/Q4_1/Q5_0/Q5_1, Q8_0, the K-quants Q2_K..Q6_K, IQ4_NL/IQ4_XS and
  the codebook i-quants IQ3_XXS/IQ3_S/IQ2_XXS/IQ2_XS/IQ2_S/IQ1_S/IQ1_M; MXFP4; u4; not the output
  head; `kept_block_policy`), int8 activations. The ternary and two-bit TQ1_0, TQ2_0, Q1_0 and
  Q2_0 keep BF16 activations. The answer can depend on the load, and on where a prompt was cut.
  - On RTX 30, 40 and 50 a prefill call of up to 64 tokens waits for its weights, and a longer one
    for its products. The short one runs the int8 kernel that reads weights at the memory's rate
    (Q8_0 and the block formats but Q4_1, Q5_0, Q5_1 and those four). The long one keeps 16-bit
    activations for Q4_0, Q8_0, the K-quants, IQ4_NL/IQ4_XS and the IQ3 and IQ2 formats, and for
    NVFP4 where the board has no four-bit products or the checkpoint asks for 16 bits: the kernel
    that multiplies them is the faster one there (DECISIONS 135, 445, 446).
    BF16 matrices take the same kernel in a prefill call of any length, and so do FP8 ones on RTX
    30 and 40, from 1,024 rows on (DECISIONS 448, 449).
  - A MoE model's experts in Q4_K, Q5_K and NVFP4 keep 16-bit activations on RTX 30 and 40 in every
    prefill call, a short one too (DECISIONS 447). So do those in Q2_K, Q3_K and the IQ2 and IQ3
    formats, on RTX 50 as well (DECISIONS 470). Their rounds run as before.
  - The long calls of the other GGUF block formats, and every one on RTX 20, run ggml's int8 matrix
    kernel, 512 tokens at a time. It can split each sum across SMs by how many tokens that piece
    has (stream-k).
  - So a token in a piece of another size or start can get other last bits, and in a short piece
    another rounding of its activations. Two cold prefills of the same prompt with the same
    `--prefill-chunk` cut it alike. A prefill resumed from the cache at another point (a turn
    boundary, a long anchor, the end of an earlier answer) does not. We answered 24 conversations
    of three turns cold and from the cache, 96 greedy tokens each (RTX 4070 Ti SUPER): the logprob
    of a token moved by up to 0.38 on Gemma 4 12B and 0.25 on Qwen3.5 9B, and 22 and 20 of the
    answers came to a place where two words are that near and went on differently (#492).

  `--activations exact` gives the same bytes at any cut.
- `int8` (Qwen; other families refuse it at startup): eight bits. Every quantized linear may take
  int8 activations where its route has them and none takes four, whatever the artifact recorded:
  the sites it kept BF16 (heads and embeddings recorded BF16 excepted) and the NVFP4 weights
  recorded for 4 bits (routed and shared experts included) alike, which may move quality. NVFP4
  weights take them on every prefill call on every GPU but Volta (V100 multiplies
  NVFP4 with BF16 activations on its tiled route); on RTX 50 (FP4 tensor cores) decode stays BF16,
  and so does speculative verify on the layers with native NVFP4 kernels (generic-path shapes take
  int8 from 17 tokens), while GPUs without FP4 tensor cores use int8 there too. Qwen 3.5/3.6 MoE
  NVFP4 experts held at eight bits run the generic MoE. GGUF block weights depend on where a
  prompt was cut, as under `fast` (#492).

### Context cache

| Option | Meaning | Default |
|---|---|---:|
| `--no-prefix-reuse` | disable compatible-prefix caching | prefix reuse on |
| `--device-state-slots N` | extra Device checkpoint StateImages beyond the active-lane guarantee | up to `2 * max-concurrency` |
| `--host-state-slots N` | pinned Host StateImage capacity; an image for each of `--max-concurrency`, two at least, is pinned beyond it for the copies that run ahead of the next requests, where the host can spare them | `max(8, 2 * private continuations)`, scaled with Host KV to what the host can pin when neither is given |
| `--host-kv-mib N` | shared pinned Host Main/Backend KV byte capacity in MiB | `8192`, scaled likewise |
| `--max-private-continuations N` | private continuation descriptor capacity | `max(2 * max-concurrency, max-concurrency + 8)` |
| `--max-shared-prefixes N` | Engine-wide shared stable-prefix descriptor capacity | `max(max-concurrency, 7, cached Device states + Host state slots)`, the latter at most 256: every StateImage a cached prefix can hold (the requested counts, before the Host fit), so the count never binds before memory does |
| `--max-long-anchors-per-continuation N` | private long-anchor limit per continuation | `2` |
| `--no-auto-system-shared-prefix` | disable the automatic shared-prefix candidate at the leading system/developer frontier ([section 7](#automatic-systemdeveloper-shared-prefix)) | on |
| `--response-store-max-records N` | maximum locally retained Responses objects | `1024` |
| `--response-store-max-mib N` | total local Response envelope/Item/context budget | `256` |

### Speculation

| Option | Meaning | Default |
|---|---|---:|
| `--spec mtp\|dflash\|dflash2\|auto\|none` | speculative backend, or `auto`: the model's tuned profile (`off` is `none`) | `auto` |
| `--spec-select fixed\|thinking` | under `--spec auto`: one configuration for every request, or the profile's thinking/non-thinking default per request | by the profile's measurements |
| `--spec-load LANES:DEPTH[:block\|drafts],...\|none` | bounds on speculation under decode load instead of the profile's `load` table, each optionally with the DFlash draft width of its launches | the profile's |
| `--draft-width block\|drafts` | the DFlash draft width of every launch (`block`: every column the drafter was trained on; `drafts`: the anchor and the round's drafts); `--spec auto` drops a width its speculation does not run | `block` at one row, `drafts` from two |
| `--spec-shared-floor F` | a request below its break-even floor keeps drafting while another request of its step drafts and it emits at least `F` tokens per round (every round emits one, so `1`: whatever it accepts; below `1`: it stops at its floor) | `1` |
| `--draft-tokens N` | MTP `1..15`, up to the model's own MTP depth (Qwen 3.5 `5`, the Gemma 4 assistant `15`); DFlash/DFlash2 `1..15` | with `--spec mtp\|dflash\|dflash2`: the model's profile depth for that backend, else MTP `3`, DFlash/DFlash2 `7` |
| `--drafter DRAFTER.ninferno` | drafter artifact | the model's |
| `--lm-head-draft` | optimized proposal head | off |
| `--ngram-draft-tokens N` | Copies from the context beside an MTP drafter (Qwen 3.5/3.6/3.8, Qwen4, Gemma 4) or a DFlash or DFlash2 one with side drafts: the tokens that followed an earlier occurrence of a request's last tokens are a second set of drafts, and a round verifies the likeliest of both. Where they promise more than the drafter's depth, a round of up to four requests verifies up to 15 of them, and where one request decodes and they promise much more, up to `N` (at most 63) of them alone, without the drafter: a file written again with a new name in it comes out two to five times as fast, a chat as fast as without. How far they are believed follows what the request's own copies did. The model decides every token as without them: under `--activations exact` the text is the same (behind DFlash2 there are none then), in the default mode a round of another width may settle a near tie otherwise. `0` turns them off; a nonzero value is refused where no round verifies them. | auto (`63` where rounds verify copies) |
| `--ngram-min-match M` | Tokens that must recur before what followed them is a copy, at least 1. | `3` |
| `--stop-chains auto\|off` | MTP chains that end where they stop being likely (Qwen 3.5/3.6/3.8, Qwen4, Gemma 4). Where one request decodes, the drafter goes on past the profile's depth, to 9 drafts or the model's deepest, while the chance it gives its own chain is high enough to pay for another draft, and ends sooner where it is not: plain text gets short chains, code and repeated structure long ones. The floor comes from the round's price on this card. The model decides every token as without it; in the default mode a round of another width may settle a near tie otherwise. `off`, an explicit `--draft-tokens`, several requests at once, and a request that names its own depth: chains as deep as the launch. | `auto` |
| `--side-drafts auto\|off\|N` | The columns a round verifies behind an MTP, DFlash or DFlash2 drafter (Qwen 3.5/3.6/3.8, Gemma 4 with MTP, the dense decoders and gpt-oss with DFlash or DFlash2). They go to the likeliest places of the drafted chain and beside it, where the drafter's next choices stand; where the chain breaks at one the target agrees with, the round goes on from it. The model decides every token as without them, and sampled output keeps its distribution; in the default mode a round of another width may settle a near tie otherwise. `N`: that many columns more than the chain has drafts. `auto` takes as many as the round's price pays for at each depth and number of requests, none more for a mixture of experts. `off`, and any setting under `--activations exact`: the whole chain and nothing beside it. Other families refuse a nonzero `N`. A request with a token mask or a draft depth of its own verifies its chain. | `auto` |

### Generation defaults

| Option | Meaning | Default |
|---|---|---:|
| `--default-max-tokens N` | output limit when omitted by a request | `8192` |
| `--default-thinking-budget N` | positive thinking cap inherited by thinking-enabled requests | unset |
| `--no-answer-room` | a thinking request without a budget may think up to its whole output limit, instead of three quarters of it (the rest kept for the answer) | room kept |
| `--repetition-stop N` | end an output whose last N tokens (16..65536) repeat one period of at most 64 tokens four or more times: finish_reason `length` (Anthropic `max_tokens`, Responses `incomplete`), `repetition` in the request log | `0` (off) |
| `--repetition-thinking stop\|conclude` | `conclude`: a loop `--repetition-stop` finds while the thinking is still open closes the thinking (the control suffix a thinking budget injects, once) and the answer follows; `thinking_loop_concluded` in the request log. A loop in the answer, with no room left for the suffix, or on a template without a thinking-budget control (gpt-oss), still ends the output | `stop` |
| `--vision` | enable media input and load Vision GPU allocations | off |
| `--no-thinking` | disable thinking by default | thinking on |
| `--preserve-thinking` | preserve closed-turn assistant reasoning by default | off |
| `--no-preserve-thinking` | keep the template's default for a thinking-off request with no reasoning in its history, which is otherwise preserved for prefix reuse | off |
| `--usage-chunk-choice` | give the streamed usage chunk a zero-delta choice, for strict client parsers that reject the OpenAI-conformant empty `choices` array | off |
| `--temperature F` | process-level temperature override | unset |
| `--top-p F` | process-level top-p override | unset |
| `--top-k N` | process-level top-k override (`0..64`; zero selects the top-64 cap) | unset |
| `--min-p F` | process-level min-p override | unset |
| `--presence-penalty F` | process-level presence-penalty override | unset |
| `--frequency-penalty F` | process-level frequency-penalty override | unset |
| `--seed N` | fixed seed when a request omits one | fresh random seed per request |
| `--greedy` | force exact argmax for all requests | off |
| `--tool-order request\|sorted` | `sorted` renders a request's tools sorted by name, so that a client that sends one set in varying order (MCP servers registering in another order) keeps its cached prefix; a request with a duplicate name or a cache boundary after a tool keeps its order | `request` |
| `--tool-choice-none steer\|drop-tools` | `steer` keeps a `tool_choice` `none` request's tool declarations (the cached prefix) and ends its last user turn with the line `Tools are unavailable for this reply; answer in plain text.`; `drop-tools` removes the declarations (a re-prefill). Recorded in the server-start record | `steer` |

### Media

| Option | Meaning | Default |
|---|---|---:|
| `--media-cache-mib N` | LRU-retained prepared BF16 media payloads; `0` disables retention | `1024` |
| `--media-live-mib N` | all live prepared BF16 media payloads | `2048` |
| `--media-preprocess-threads N` | bounded media preprocessing workers; `0` selects at most 16 from host concurrency | `0` |

### Logging

| Option | Meaning | Default |
|---|---|---:|
| `--log-level trace\|debug\|info\|warning\|error\|critical\|off` | pretty stderr verbosity (`warn` and `fatal` are taken as `warning` and `critical`) | `info` |
| `--log-stats-interval-ms N` | aggregate throughput report interval; `0` disables it | `5000` |
| `--request-log-jsonl FILE` | append full-precision server/request records; past 1 GiB the file moves to `FILE.1` and a new one starts | disabled |

## 12. Logging and metrics

### Operational log (stderr)

Serve writes human-readable operational records to stderr as
`YYYY-MM-DD HH:MM:SS.mmm  LEVEL  message`.

- Normal output covers material startup milestones, readiness, request lifecycle, fixed-interval
  throughput, and shutdown. `--log-level debug` exposes internal startup and resource-planning
  detail.
- A terminal may use one transient line during startup, but Serve throughput is always a persistent
  record. Redirected stderr contains no terminal control sequences.
- Pretty values use readable units and rounded rates. Use the independent request JSONL for complete
  fields and full precision.
- Operational records never contain prompts, generated text, request bodies, credentials, or
  arbitrary client error messages.
- If a tool marker is returned to text because its structure or tool identity cannot be represented,
  Serve emits one warning with only the failure classification, never the generated markup.

### Structured request log (JSONL)

`--request-log-jsonl FILE` enables the machine-readable measurement log.

- The server opens `FILE` in append mode and flushes every event, so successive model or MTP blocks
  may share one campaign file. The parent directory must already exist. Failure to open the file
  aborts startup. The path is also rejected if it resolves to the model artifact.
- Every line is one `ninferno_serve_request_log` schema-v33 JSON object. All events carry
  `timestamp_unix_ms` and a process-unique `server_instance_id`. Request IDs are monotonic only
  within that server instance.
- Successful request-start records include request-scoped acquisition, media-preprocessing
  wall/work, tokenizer, cache hit/miss/single-flight, and payload-size fields. They do not infer
  request behavior from process-global counter deltas.

| Event | Contents |
|---|---|
| `server_start` | artifact path, architecture, public name, actual formats and prefill signature; the decision fingerprint (`decision`: fingerprint, manifest, taint and canonical text); the plan ladder's rung (`plan`: `rung`, `rungs`, `selected_rung`, `configured_rung`, `reserve`, `chosen` with the
rung's `max_context`, `kv_tokens`, `cached_device_states`, `prefill_chunk`, `ring_tokens`, `step`, `survival`,
`bytes` and `needed_bytes`, the device, weight and free bytes, the margins `base_margin_bytes`,
`reserve_bytes` and `allowance_bytes`, `top_shortfall_bytes`, `next_shortfall_bytes`,
`reserve_limited_context`, `reserve_limited_kv_tokens` and `advice`); resolved Engine and context-cache capacities, the decode pacing (`engine.decode_pacing`: `steps` as `auto` or an integer, `wait`, `cuda_sync`) and the maintainer options (`engine.maintainer`: `route_table`, `route_dir`, `dense_tune`, `moe_tune`, `tune_cache`, `debug_prefill_cuts`, `debug_poison`, `debug_poison_skip`, `artifact_io`, `drafter_registry`; [maintainer options](../maintainer/environment.md)), thinking/non-thinking sampler defaults plus process overrides, thinking-history and thinking-budget defaults, Device arenas, the optional non-additive Vision layout inside the unified workspace, Host State/KV capacity and occupancy, KV sizing ledger, CUDA Graph allowance, CUDA/GPU environment (GPU name, `gpu_pci_bus_id`, `gpu_uuid`; schema 33 added environment.gpu_pci_bus_id; schema 34 added decision.route_evidence; schema 35 added plan.configured_rung), and redacted argv |
| `request_start` | protocol, resolved sampler and seed, the plan ladder's rung (`plan_level`), requested reasoning effort, actual initial thinking mode and optional budget, Responses semantic-change flag, output budget, stream/message/tool shape, and `notes`: what the server accepted but did not use as sent (a reasoning Item without text left out, say) |
| `request_rejected` | parsed request shape, requested reasoning effort, media-item count, `phase: "prepare"`, and the exact HTTP status/type/code/parameter/message for a synchronous preparation rejection |
| `request_done` | finish reason, prompt/completion/cache/computed-prefill tokens, prefix reuse path, tool-call parse diagnostics, request-owned materialization cost/search diagnostics, thinking-budget application counters, unrounded request-stage seconds, per-request Engine Host exposure, and complete speculative-decoding counters |
| `request_error` | the resolved request configuration and the generation, cancellation, or pre-outcome transport terminal message |
| `throughput` | interval token/decode/context-cache pressure counter deltas, authoritative worker Host-work deltas, current scheduler/resource gauges, and decode-round batch statistics |

`requested_reasoning_effort` and `preserve_thinking` record the explicit options, or `null` when
unspecified; `effort_taken` is the level the prompt was written with where the chat template refused
the requested one, else `null`. `enable_thinking` records whether the request thinks: its prompt starts the reasoning
(Qwen), or leaves the model to open it (Gemma 4 with thinking on, gpt-oss). A thinking request takes
the thinking sampler preset and, under `--spec-select thinking`, the thinking speculation.

**Event lifecycle.**

- OpenAI Responses, OpenAI Chat, and Anthropic generation requests receive a request ID when they
  enter synchronous preparation.
- Successful preparation produces `request_start`. A preparation failure produces `request_rejected`
  without a matching start.
- Each started generation transaction then has exactly one machine terminal: `request_done` when the
  Engine returns its outcome, or `request_error` when generation fails before an outcome exists.
- Later response rendering, Responses storage, or terminal transport failures are operational
  response events only and do not add a second JSONL terminal.
- Schema/model validation rejections before preparation and token-count-only calls are not
  measurement requests and do not receive request IDs.
- The file contains no generated response text and never records an API-key value; `argv` replaces
  that value with `<redacted>`.
- Operational stderr summaries are rounded and are not the aggregation source.

#### Tool-call diagnostics

`request_done.result.tool_call_parse` records:

- whether a complete marker was seen;
- the structured call count;
- empty non-string arguments omitted during normalization;
- schema-mismatched arguments preserved for consumer validation;
- parameters repeated within a call (each kept its last value);
- whether the calls were recovered from reasoning;
- a stable text-fallback reason.

Details:

- A turn whose model ends with its stop token inside a thinking span it never closed has empty
  content. When that reasoning ends in a complete call region that the strict parser accepts whole,
  the calls are published and `recovered_from_reasoning` is `true`. The reasoning
  text stays in the reasoning channel. A call quoted earlier in the reasoning, followed by more
  reasoning, is not taken. A turn that ended so with no call recovered reports
  `ended_inside_reasoning` `true`: its reply has reasoning and no content.
- When the output limit cuts the last call off, the complete calls before it are published, and
  `cut_calls_dropped` counts the unfinished call whose markup was dropped (the finish reason stays
  `length`). A turn whose only call was cut off has empty content: the unfinished markup never
  reaches the client as text.
- `undeclared_calls` counts the published calls whose name the request did not declare.
- Fallback reasons are `none`, `malformed_structure`, `duplicate_parameter`, `invalid_tool_name`,
  `undeclared_tool` (Llama 3's JSON form only), and `trailing_content`.
- Related counters: `trailing_content_bytes`, `unwrapped_calls`, `closed_calls`.
- These counters contain no tool arguments or generated text.

#### Timing and token fields

- `request_done.result.model_thinking_tokens` counts the model-origin tokens accepted while thinking
  was open, including the token that closes it, for every response that starts in thinking, with or
  without a budget. Inserted thinking control is not model-origin. Before schema 22 the count was
  recorded only under a thinking budget and was 0 otherwise.
- `request_done.timings_seconds` contains `prepare`, `ttft`, `vision`, `prefill`, `decode`, and
  `total` as full-precision JSON numbers. Its `speculative` object contains `backend`,
  `draft_window`, `rounds`, `drafted_tokens`, `accepted_tokens`, `fallback_steps` (of them
  `constraint_fallback_steps`: DFlash rounds a constrained request verified without drafts because
  its step computed its masks before the round, [constrained output](#constrained-output)), and
  `accepted_per_position`. Rates can be derived downstream from raw token counts and seconds instead
  of rounded stderr strings.
- For `server_start.memory`, `workspace.capacity_bytes` is the only physical workspace allocation.
  When Vision is enabled, `vision_workspace` reports the aggregate prompt and maximum-item token
  bounds plus encode peak and handoff layout/usage within that same allocation. These bytes must not
  be added to `workspace.capacity_bytes`. The field is `null` when Vision is disabled.
- `request_done.engine_timing` separates FIFO `queue_wait_seconds`, blocking
  `device_wait_exposed_seconds`, and five mutually exclusive Host-active exposure phases under
  `host_exposed_seconds`: `engine_boundary`, `program_submit`, `program_post`,
  `engine_commit_output`, and `engine_maintenance`. `total` is exactly their sum and excludes Device
  wait. The nested `decode` object reports the request's decode-class Host exposure, Device wait,
  and round count. `units` reports its prefill/control unit counts. In a compact batch every
  participating request is delayed by the full round, so these values explain request latency but
  **must not be summed across concurrent requests**.

#### Throughput records

By default the server persistently reports aggregate activity every five seconds
(`--log-stats-interval-ms`).

- `prefill` counts prompt suffix tokens actually computed during the interval, excluding
  prefix-cache hits.
- `decode` counts tokens finally committed by decode rounds, excluding the first token produced by
  prefill. For MTP, DFlash and DFlash2 this is the accepted committed output, not draft or rejected
  tokens.
- Pretty `batch` and JSONL `average_size` are decode row-rounds divided by decode rounds during the
  same interval.
- The `running`, `prefilling`, `decode_ready`, `waiting`, `materializing`, `capture_pending`, and
  `terminal_pending` fields are the Engine scheduler snapshot at the end of the interval.
- The JSONL `context_cache` object reports selection, capture, transfer, COW, pressure spill,
  private/shared owner degradation and eviction, checkpoint drop, pressure search, budget
  exhaustion, maximal fallback, and historical-fork counters as interval deltas. `occupancy` and
  `last_selection` are end-of-interval gauges. Materialization predictions are request-owned and
  appear only on the corresponding `request_done` event.
- `pressure.searches` counts plans accepted into Program resource transactions, including a
  transaction that later ends in request-local abort. Committed victim counters likewise report the
  resulting stable cache changes.
- The JSONL `throughput.host_work` object is the aggregation authority: the Engine worker counts each
  wall-time segment once, independent of batch size. `elapsed_seconds` contains the same five
  mutually exclusive Host phases and their `total`. `device_wait_seconds` is separate.
  `work_class_seconds` splits Host and Device-wait time into decode, prefill, and control classes.
  `detail_subset_seconds` and `detail_invocations` expose admission, context-transaction, replica,
  and stats-publication slow paths. These detail values are already contained in a top-level Host
  phase and must not be added to `total`. Per-round, per-row-round, and per-invocation normalized
  values are `null` when their denominator is zero.
- Pretty throughput contains nonzero token rates and counts, the current running/prefill/decode-ready
  composition, nonzero waiting/materialization/terminal states, average decode batch, and Host-active
  time plus its fraction of the interval. Use JSONL for complete measurement analysis.
- Intervals with context materialization or retention activity are retained even when they contain
  no token execution. Only fully idle intervals are omitted. Downstream measurement should prefer
  the raw counters and seconds over rounded stderr rates.

### Prefix-reuse paths

The pretty completion record shows `cache N (P%, path)` using readable path labels. JSONL retains the
exact `prefix_cache_hit_tokens` and `prefix_reuse_path` fields. Machine paths are `root`,
`private_endpoint`, `private_turn_closure`, `private_response_replay`, `private_long_anchor`,
`shared_stable_prefix`, and `private_truncated_endpoint`.

`private_truncated_endpoint` is for models whose layers are all attention (a dense Qwen3, for
example: no linear layers, no sliding window, no drafter). A prompt which diverges inside the last
message of a cached conversation reuses that conversation's cache up to the divergence (at least
256 tokens, leaving a suffix of 17 or more tokens, or ending at a message boundary) and prefills the
rest. Only the rows the earlier request's own prefill wrote are reused. Under `--activations exact`
the answer equals a cold prefill's byte for byte; under the default (`fast`) the tokens usually
match but the logprobs can move: a resumed piece of up to 64 tokens can run another kernel than the
call that held it before, and where the int8 matrix kernel reads the prompt it splits K by the slice
width (issue #492). Hybrid and sliding-window models
(Qwen3.5, Gemma 4) keep the other paths: for them reuse needs a turn boundary, an identical prompt,
or a shared prefix at the end of a message.

## 13. Execution behavior

### Batching and admission

- The server owns one resident Engine with a startup-fixed capacity of `1..8` active generation
  requests.
- At each decode boundary, every decode-ready request is compacted into one batch and processed by
  one model traversal and, when graphs are enabled, one exact-batch CUDA Graph replay.
- A request joins that batch only after its single-request prefill finishes. When it completes or is
  cancelled, the next boundary rebuilds the batch without an empty row.
- `--max-pending-requests` bounds the requests waiting behind the active set. The total generation
  request lifetime capacity is `max_concurrency + max_pending_requests`, including requests still in
  CPU/media preparation and completed model results whose response has not yet been released.
- A full capacity returns HTTP 429 with code `server_overloaded`.
- Token-count requests (Anthropic `count_tokens`, Responses `input_tokens`) run the same preparation
  without generating. A separate capacity of the same size bounds how many run at once. Beyond it
  they are rejected as overloaded, as generation requests are.
- The absolute `--pending-timeout-ms` deadline starts before preparation, covers media acquisition
  and Engine FIFO waiting, and returns HTTP 503 with code `request_queue_timeout` if admission does
  not occur in time.
- Both answers carry `Retry-After` (1 s for a full capacity, 5 s for a timed-out admission). There
  is no admission ETA or unbounded overflow queue.
- Admission reserves the full prompt-plus-effective-output page entitlement through request
  completion. A request remains queued until a legal resource plan can satisfy that entitlement.

### Numerical failure check

Every round checks each request's final hidden state (the prompt's last position after prefill, each
decode step's, and each verified column of a speculative round) for a NaN or an infinity. The check
rides on the round's own synchronization. A state of the prompt that the context cache is to keep is
checked the same way, at the last position read, also when the request ends while its prompt is read.

- A request whose state is not finite fails alone with HTTP 500 and code `numerical_failure`. The
  batch's other requests go on.
- The context cache keeps nothing of a prompt from the failure on, so the same prompt sent again is
  computed again from the last state before it.
- The message names the model, its architecture, its weight formats and the GPU class. A failure
  that repeats on the same prompt points at a kernel route of those weight formats on that GPU
  class, or at a damaged artifact.
- For tests, `NINFERNO_DEBUG_NAN_FILE=<path>` makes the next check after that file appears remove it
  and write a NaN into the first row of the checked state.

### Input and output memory

A request body is parsed into a document before admission, on an HTTP worker, so up to one parse per
worker (49 by default) runs at once, not one per admission slot. Raw bytes are bounded by
`--max-request-mib`, but a body of many small values costs far more than its size (`{}` is three
bytes of text and about 80 bytes in memory, a factor of 25), so the number of values is bounded as
well: `--max-request-json-values` (1,000,000, about 100 MB per parse). A request with large media
has few values, and its bytes are held once. Lower the limit to bound the sum on a small host. When
a request that built a large document ends (text of 1 MiB or more, or 10,000 or more values, a
parse that was stopped at the limit included), the server returns the freed memory of its worker
thread to the operating system once its connection ends. Replayed tool-call arguments are kept as
text and parsed by the chat template, so all of them share one budget of
`--max-request-json-values`. Media requests additionally share one preparation permit, so a waiting
media request retains the same cancellation and timeout deadline. Model output is bounded by the same finite request count
and each request's effective output-token limit. Output callbacks and network serialization run
outside the GPU executor and do not delay formation of the next batch.

### Automatic context selection

`--max-context` is each sequence's logical ceiling. Omitted, the Engine plans with one rung of a
declared plan ladder ([plan levels](../maintainer/deterministic-decisions.md#plan-levels)). The
ladder comes from the model's own context, the options and the planner's bytes for each rung; the
free GPU memory after the weights picks the first rung that fits and sizes nothing itself. N is the
model's own context (under an explicit `--kv-capacity`), C the concurrency, and every step keeps
about 95.7 % (2^(-1/16), less the rounding to whole pages) of the axis it moves:

1. the top: N tokens for every slot, a pool of C whole contexts, two cached states per slot, the
   configured chunk; with one slot (C = 1) and `--prefill-chunk` omitted, an MoE's chunk starts
   wider, where each routed expert takes 128 tokens of a chunk (at most 4096: Qwen3.6-35B-A3B
   4096, Gemma 4 26B-A4B 2048), and halves down to the configured one before anything else gives
   way (a wider chunk only makes an MoE's prefill faster; with more slots it would also pause the
   other slots' decode longer; a dense model's prefill does not grow past 1024);
2. the second cached state of each slot gives way, one at a time, down to one per slot;
3. the pool steps down to one context;
4. with a Host tier, the cached Device states step down to none (checkpoints are then captured to
   and restored from Host memory), before the pool where the context is asked for each slot
   (`--max-context`, `--max-context-cap`); without one, one per slot stays down to 8,192 tokens;
5. on Gemma 4 without shared keys (12B, 26B, 31B), once the context would go below 32,768 tokens:
   an omitted `--prefill-chunk` of the 12B or 31B goes to 512, which reads prompts as fast; then the
   requests share fewer pages of the sliding layers' rings (`--ring-pages`), from 1,088 tokens each
   down to 768, and down to 320 once the context is at 8,192;
6. the context steps down to 8,192 tokens (or the model's own, when smaller);
7. a configured `--prefill-chunk` wider than 1024 halves down to 1024 at 8,192 tokens. That is
   the floor quality: 8,192 tokens (or the asked `--max-context`), chunk 1024, a cached state per
   slot without a Host tier and none with one, the poorest plan served with the class reserve kept;
8. survival rungs, below the floor quality and without the class reserve: on a card that has one,
   first the floor quality itself, then the chunk halves down to 128 (a narrower chunk takes less
   workspace and, on a model with sliding-window layers such as Gemma 4, a smaller StateImage per
   state: window + chunk - 1 rows per layer), the remaining cached states go (down to one without
   a Host tier), then, with an automatic context, shorter contexts down to 1,024 tokens (the
   model's own when shorter) and no shorter: a model that does not fit there is refused, and an
   explicit `--max-context` below 1,024 still runs. A survival
   rung logs a warning and its label keeps its axis (`survival chunk`); a prompt longer than the
   context is refused with the usual HTTP 400.

Where the configuration choice narrowed an omitted `--prefill-chunk` to 512, 256 or 128 tokens
because the drafter had no room at 1024, or no quarter of the usual context fits each request there,
the top's context and pool are tried at the wider chunks first. The choice plans on an estimate of an idle card and the start on the memory it measures
beside the weights, so what an explicit `--kv-capacity` leaves there often brings the usual chunk
back. A wider chunk never costs context or pool; it may cost cached Device states, as the usual
chunk does. The log says so: `prefill | chunk 1,024 tokens (auto: the plan rung's; the choice had
narrowed it to 128 for the drafter or a longer request, ...)`.

Every step lowers one axis and keeps the others, so more free memory never selects less context,
pool or chunk, nor fewer cached states but for those a wider chunk took (the warm-up may then move
the rung by what it kept, never refusing a start that less free memory would serve).
`ninferno-serve` configures a Host tier by default on Linux, WSL 2
and native Windows (max(8, 2 x the private conversations) StateImages: 18, 24 and 32 at
`--max-concurrency` 1, 4 and 8, and 8 GiB of KV, scaled down to what the host can pin); not on a
GPU sharing the host's memory (GB10, Jetson), with `--no-prefix-reuse` or `--host-state-slots 0`.
The ladder follows the configured tier, not what the host can pin at the start.

With `--max-context` the context is pinned: the pool and the states step, then the survival
rungs halve the chunk and drop the states.

A rung no cheaper than one above it is no rung, so the bytes fall down the ladder. The same model,
options and card type give the same ladder; two starts that pick the same rung make the same plan
and have the same [decision fingerprint](../maintainer/deterministic-decisions.md#fingerprint)
(its plan section records the rung).

Beside a rung's bytes (KV, cached states, workspace, the CUDA Graph allowance, the Host tier's
pinning) the selection keeps:

- 32 MiB for the CUDA driver's own allocations (`--kv-auto-headroom-mib`; none with an explicit
  `--kv-capacity`);
- on a GPU Windows shares (native Windows, WSL 2), a class reserve for what Windows will add: an 8th
  of the card, at most 4 GiB, when it drives the display, else a 32nd, at most 1 GiB; on a GPU
  sharing the host's memory (GB10, Jetson) an 8th, at least 4 GiB. It is given up only by a
  survival rung (with a warning; the first is the floor quality itself), by a `warm_up` admission
  when nothing else fits, and by the options that keep none: it applies to an automatic pool only,
  so an explicit `--kv-capacity` keeps none, and so does an explicit `--max-context` with
  `--max-concurrency 1`, which makes the pool that context. When the reserve
  alone keeps the rung above out, a warning names it and the override (`the 1.00 GiB kept for the
  Windows desktop limits the context to <k>; --max-context <n> (or --kv-capacity <n>)
  gives it up, and the desktop may stall when Windows pages the card out`);
- what the kernel warm-up takes: 64 MiB for the kernels' code, and the stack of every thread the
  card can run, 512 bytes each (21 MiB on an RTX 3060, 96 on a 4090, 128 on a 5090) and less on an
  RTX 20 (128 bytes, 336 for a model with routed experts: 9 and 22 MiB on an RTX 2080 Ti). Once
  the warm-up has measured what they took, the rung is chosen again without them (`selected_rung` in
  `meta.plan` records the first choice, the one `--plan` names). A rung admitted only on the warm-up's
  measurement (`reserve warm_up`: nothing fits with the margins) keeps that admission: its graphs
  are measured, not bounded, and no reserve is added back.

The startup line names the rung, its sizes and how much more free memory the rung above and the top
would need:

```text
plan | rung 17 of 132: 142,912 tokens x 1 context (142,912 KV tokens), 0 cached states, chunk 1024 for 1 lane (step context, reserve kept) | free 5.21 GiB after 10.20 GiB of weights | 0.10 GiB more would serve rung 16, 4.07 GiB the top | planned in 180 ms; the rungs are declared, the free memory picks one
```

A warning follows when the rung is below what the options ask for (a pool below every slot's asked
`--max-context`, a survival rung, the class reserve not kept or limiting the plan, a rung the
warm-up moved down). It
names the shortfall in GiB and what gets more (a lower `--max-concurrency`, which the log lists
with the context it fits).

- An explicit `--max-context`, `--kv-capacity`, `--device-state-slots` or `--prefill-chunk` pins its
  axis in every rung; the others still step. When no rung fits, the refusal names the last rung's
  need and the free memory in GiB, the longest context that fits at this concurrency and at each
  lower one, and, for an explicit `--prefill-chunk` that fits nothing, the narrower chunk that does.
- `ninferno-serve --plan` prints the ladder (every rung's bytes and need), the rung the free memory
  picks now and the advice, then exits; `--plan --json` prints the same as JSON (`schema`
  `ninferno-plan/1`: `plan.ladder`, `plan.rung`, `plan.free_bytes`, `plan.weight_bytes`,
  `plan.advice`, `plan.workspace_regions` (the chosen rung's text prefill arena region by region,
  as the no-load plan's `workspace_regions`: Qwen 3.5 only, `[]` for the other families or when
  nothing fits); `plain`, plain decode's ladder, when `--spec auto` would leave the asked
  speculation: a start would try the profile's fit fallback, shallower drafts and the MTP head
  first, which the dry run does not plan). It uploads the weights to size the rungs and releases
  them; no tuner, warm-up or Program runs. A start runs the load-time route tuner before it reads
  the free memory and keeps the code of the kernels it launched, so `--plan` can read a little more
  free memory than the start, which may land a rung lower. When nothing fits, the advice is the
  refusal alone, and the exit code is 2.
- Qwen's drafters read a short output head that the conversion makes by a token ranking, which is
  installed beside the program (`share/ninferno/rankings`). A program copied alone does not find it:
  its drafters read the model's full head, which lengthens every round. The start's log warns of it.
  A plan says it below its `spec` line and as `plan.speculation.full_head` (the reason, else null);
  `plan.speculation.ranking_found` is false then, and null where no conversion needs the ranking.

Examples on a 16 GB card (RTX 5070 Ti, Linux, no display). "Measured start" is what a start fitted
before the plan ladder; "Ladder" is the ladder's byte arithmetic (`tests/test_plan_ladder.cpp`):

| Model | Measured start | Ladder |
|---|---|---|
| Qwen3.8-27B UD-IQ3_XXS, C=1 (5.21 GiB free) | 144,448 tokens | 142,912 (rung 17), no cached Device state (the Host tier keeps them) |
| same, C=4 | 126,720, 4 cached states | 131,072 (rung 57), none (the Host tier keeps them) |
| Qwen3.6-35B-A3B UD-IQ3_XXS, C=1 (3.15 GiB) | 262,144 | 262,144 (rung 1) |
| same, C=4 | 262,144, a pool of 270,336 | 262,144, a pool of 262,144 (rung 37), 4 cached states |

### The plan without the weights

`ninferno-serve <model> --plan --no-load [--json] [--plan-device NAME]` plans a start without loading
or downloading the weights and without a GPU. It builds the same plan ladder a start builds, from
the same options, with the same functions (`runtime/engine/plan_dry_run.h`: `plan_axes`,
`plan_ladder_inputs`, `plan_margins`, the ladder and its selection). The facts come from what the
model says about itself:

- **A hub id**: the repository listing (every file's size) and the header of one GGUF file (an HTTP
  range that ends with it: 11 MiB of a Qwen 3.8, nearly all of it the tokenizer), or `config.json`
  for safetensors weights. Without `--quant` the headers of the other quantizations too: the tokenizer
  is theirs as well, so 100 KiB of each. Nothing else is downloaded. What was read is kept beside the
  repository's conversions (`<cache>/models--org--name/ninferno/<commit>/gguf_headers.v1`, 13 MiB): a
  commit's files do not change, and the next plan asks the hub for nothing.
- **A local GGUF file, checkpoint or `.ninferno` artifact**: its header, `config.json` or text
  config.

The device is the CUDA device (`--device`), or, with `--plan-device`, a named board of the PCI-ID
table (`core/data/gpu_facts.json`). A named board is a what-if:

- `--plan-device "RTX 4090"`, `--plan-device 0x2684` (the PCI product id);
- optional facts after commas: `headless` or `display`, `linux` or `wddm`;
- by default the board has this host's driver model, and a display under WDDM.

Its memory is the marketed VRAM less what the driver keeps, 440 MiB or 1.8 %. The free memory is the device's now, less the weights,
when the device is real, read as a start reads it: with the CUDA stack limit at 0 when the plan
has an automatic axis (`plan_automatic_fit`: the driver's default per-thread stack reservation,
0.09-0.19 GiB on the lab's cards, returned first). On a named board, and in ninferno-ui, the dry run takes an idle card: the
memory less the CUDA context (88 MiB and 1.5 for each SM: 130 MiB on an RTX 3060, 343 on a 5090;
512 MiB on Windows and WSL 2 and on an architecture not measured), and less a desktop's share when
the card drives one (Linux 256 MiB, Windows and WSL 2 1.5 GiB). A headless Linux start on the lab's
ten cards finds 48 to 97 MiB more than the plan of its own card (DECISIONS 231).
With `--plan-idle` a real device's plan is the idle card's too, and the document's `now` (with
`device.free_now_bytes` and `device.fits_now`) is what a start right now would get at the free
memory: ninferno-ui runs `ninferno-serve <artifact> --plan --no-load --plan-idle --json` for a model
converted here, so its plan has the start's workspace (#843). It passes NVML's free memory too
(`--plan-free-now`): a card too busy to open a context still gets its `now` (#891).

**What is the start's, and what is estimated.** A rung's persistent bytes are the family planner's
own: the start and the dry run call the same function (`plan_persistent_layout` over a
`StateShape`, models/qwen3_5/program/planning/sequence_bytes.h, one per family: Qwen 3.5/3.6, the
dense and MoE decoders with gpt-oss, Gemma 4, NemotronH), with the shape the start builds from its
bound config and the dry run from the header or config:

- the paged KV, the MTP layer's pool, a DFlash drafter's paged KV, ring and features;
- the recurrent states with their replay records, the sliding rings;
- the Program's buffers and the CUDA Graph allowance;
- the host tier's pinned StateImages, and the advice when nothing fits (`plan_fits_instead`).

A CPU test (`ninferno_plan_bytes_test`) checks the two to the byte over 7,056 rungs of nine models.
`plan.estimate_basis` is `family_planner` then, or `approximate` with `estimate_reason` where the
facts do not name the state (a DFlash plan without its drafter's shape). What stays an estimate on
both bases is the workspace: a start sizes its Op scratch from the bound weights' kernel routes,
the dry run from the prefill chunk's activations and the decode logits. It is the remaining
difference (about one rung in our checks).

The weights are the GGUF tensor table's bytes when one file holds the whole model
(`weights_basis` `gguf_tensors`), else the listed file sizes (`file_size`: "estimated from file
size"), and an artifact's tensors (`artifact`). A GGUF's NextN (MTP) block and an artifact's own
drafter are counted only when the plan serves MTP or DFlash (a start uploads them only then), the
Vision encoder only under `--vision`, and a separate drafter's weights beside. The start stays the
authority.

Of a repository of GGUF files the plan and the start read the headers they need, one by one: of the
file they would take, of the next larger one, and, where the one they would take decodes without a
drafter, of the smaller ones from the top until one drafts. What a drafter brings to weights nobody
measured is priced from the file's own tensor table (`src/product/plan/plan_quants.h`,
`plan_quants_read`).

The documented exception is what the start measures and the dry run cannot:

- the load-time route tuner runs before the start reads the free memory, and whatever it leaves
  resident;
- the kernel warm-up, after which the start chooses its rung again, up or down, on what is left.

The CPU tests check that the dry run and a start build the same ladder inputs and margins from
the same options (`tests/test_plan_dry_run.cpp`).

**Speculation.** `--spec auto` is resolved as a start resolves it, with the same functions
(`product/speculation/speculation.h`, `SpeculationSubject`). For an artifact, the resolution is the
artifact's own. A model not yet converted gets the drafter manifest the converter would write. A
GGUF hub model gets it with its separate drafters planned as attached (a start attaches them
when the speculation it serves drafts with one), or, for a quantization converted here with its
drafters, from that conversion (`convert::cached_conversion_with_drafters`: the start reuses it);
their memory counts only for the speculation that drafts with them (`product::PlannedSubjects`, the
same for ninferno-ui's plan). The start's fallback order is then judged by the dry run
instead of an Engine build:

1. the profile's choice;
2. its fit fallback;
3. the deepest shallower depth that fits;
4. the model's own MTP head;
5. plain decode.

With an automatic pool at an explicit context, the pool rule follows. When the drafter leaves fewer
whole contexts than `--max-concurrency` and plain decode holds more, the rule has two branches
(DECISIONS 80):

- **Priced**: where the head's gain and the plain step's price at every number of active streams
  come from the facts (its load table and the round-cost facts of the card's architecture), the
  MTP head runs if its pool decodes the benchmark's mix at least as fast as plain decode's. The mix
  is DECISIONS 73's: 20 short requests (2048 + 512 tokens), a pool serving as many of them at once
  as its KV tokens hold (at least its whole contexts), and 6 long requests at the asked context
  (DECISIONS 73's long prompt, at most 24,576 tokens, and the answer: 25,088 tokens at 32K), held
  by KV tokens alike; the two are weighted 20 : 6. It is sent at every load the server runs
  (DECISIONS 116): from 1, 2, 4, ... clients below `--max-concurrency` and from `--max-concurrency`
  clients, each load weighing the same. A pool on a survival rung is priced as any other; the
  running drafter is priced the same way over its own pool. A joint
  verify of more than 8 rows is priced at the rows its tiles compute (16, 32 or 64; DECISIONS 81),
  up to 64 rows; on the RTX 4090 the price of the head is 1.11-1.12 of its measured speed at 4 and 8
  streams (0.55-0.67 before).
- **Unpriced**: where any part is not priced, the rule before #777 stays, a literal with no
  derivation: the MTP head runs if it keeps four fifths of plain decode's contexts; otherwise plain
  decode runs. Today that is Volta cards and the GTX 16 boards (Turing without tensor cores), which
  have no round-cost row (their rounds are the median of the Turing lab cards' rounds, or the
  one Turing card's profile, and stay unpriced; Volta's measured load tables, DECISIONS 111, bound
  the depth but give no step price), a lab card's own measured
  record, whose load table is a literal with no step prices (the RTX 5070 Ti), and any head whose
  load table is a literal.

**The largest quantization that fits** (`runtime/engine/quant_rule.h`). A hub GGUF repository
without `--quant` plans every listed quantization at the asked context and `--max-concurrency` on an
idle card of the device, and the rule picks one.

What is listed is decided from the names and sizes of the repository's files
(`convert::gguf_models`). A model is a split's parts or one file. Offered to the rule are the models
whose every part is there; of them those whose name ends with a quantization label, where one does;
of them those that are as large as the label says beside the others (a LoRA in F16 is a hundredth);
and one a label: the one nearest the top of the repository (a folder named by the label counts as the
top), then one with `mtp` in its name, then the one whose name adds the fewest words to the
repository's. The shape is read from the smallest of them, and from the next where that one's header
names none. The others are taken by name (`by_name` in the plan's JSON). `--quant LABEL` follows the
same order where several models carry the very label.

What "fits" means:

- **Own**: every stream holds the target context of its own. The target is an asked
  `--max-context`, or under an automatic context min(the model's own, 32,768), and never more than
  `--max-context-cap` (the rule's line then says "auto context (at most N)"): "own" is the longest
  context each stream gets, probed at pinned contexts 8K .. the model's own.
- **Shared**: it fits only as one pool the streams share (a rung with fewer whole contexts than
  streams). This is said in plain words, never shown as "× streams".
- **Desktop**: it fits only on a survival rung, which gives up the class reserve kept for the
  desktop. The server starts it with a warning; the screen may stutter.
- **No**, **unknown** (the shape could not be read: nothing is refused for it), **unsupported**.

The pick goes through these tiers in order, and within a tier takes the most bits per weight (the
bytes over the parameter count, Qwen4's engram in neither; the label's bits when the count is
unknown), then the more bytes,
then the label (a strict order; no published quality data is wired in, so there is no quality
tie-break):

1. own at the target, at or above 3.5 bits per weight;
2. under an automatic context, own at 16K, then 8K (the context steps down before the quality);
3. shared, at or above 3.5 bits: the largest whose pool holds the target for one request, then the
   largest that holds 16K, 8K, and halves of that (a larger file never wins with a pool too short to
   use);
4. own below 3.5 bits (at the same targets), then shared below 3.5 bits;
5. desktop, by the same steps.

A file that holds its step only over a rougher KV codec gives way to a smaller one there over a finer
one that is no less exact in all. One that holds 16K or 8K only at a narrower prompt chunk, or over a
KV codec the choice does not weigh on the card, does not outrank by the 3.5 bits: own at the target
below them comes first.

A quantization with no room for its drafter, which would leave a request less than half of what it
has without one, fits only plainly. It gives way to a smaller one that keeps its drafter beside 8K or
more and half of that request, at most one bit down by its label (Q4 to Q3; Q8 to Q6, there is no Q7)
and never from 3 bits per weight to less. So does one that keeps its drafter only beside a shorter
context for each request, or over a rougher KV cache. The line then names both, and how much slower
the larger one is or what it leaves each request (`rule_code` `largest_drafting`).

Where a larger quantization was passed over for a longer pool, the rule's line says which and what
it would hold (`; the larger UD-Q4_K_XL would hold 8,192`), and `rule_params` carries `larger` and
`larger_context`.

A pick under 3 bits per weight is marked low quality. Above 8 bits per weight, drafters and
sidecars are not served, nor NVFP4 weights on a card below compute capability 10.0. A safetensors
checkpoint is planned at the size the start's recipe converts it to
(`product::checkpoint_converted_bytes`: a recipe that keeps the published encodings keeps its
bytes; a Qwen3.5/3.6 MoE BF16 checkpoint takes `qwen3_6_35b_a3b`'s Q4/Q5 experts and Q8 rest), and
is "unknown" when that size is not known before the start.

Under an automatic context with several streams, an own pick whose served plan would share one
pool carries `launch_context`, the own context. Both launch what was planned: ninferno-ui passes it
as `--max-context-cap`, and `ninferno-serve` without `--max-context` sets it before the start
(`quant | --max-context-cap 49152: each of the 4 streams keeps 49152 tokens of its own`): the
context stays automatic under that ceiling, so a busy card steps down a rung as without it.

The ceiling keeps the 32,768 tokens each request is promised. A pick at a shorter step (own at 16K
or 8K) has none where the shared pool holds that much for every stream at once: one request may
then be as long as the pool allows, instead of being refused. The rule's line says both (`8,192 for
each stream at once, up to 131,072 for one`), and `rule_params` carries `longest_context`.

A start without `--quant` does the same before the download:

- it logs the rule's line (`quant | UD-Q4_K_XL: the largest that fits on this NVIDIA GeForce RTX
  4090 (24 GB) at auto context x 1 stream, 49,152`);
- a quantization of the repository already in the hub cache that fits the ask is kept (`quant |
  using the cached Q4_K_M; Q5_K_M would be larger`, or, for a cached one larger than the pick,
  `the rule's pick at this ask is ...`): other flags never download another file silently. Of several
  cached ones the rule picks;
- when nothing fits, it refuses before anything is downloaded and names what fits instead;
- when the hub cannot be reached, the cached quantizations are planned from their own headers and
  the rule picks among those that fit; when none fits it refuses (`can't reach the hub ...; pass
  --quant`); with none it can plan, the fetch's own default applies, as before;
- a separate drafter counts its weights (its listing's size) where the speculation drafts with it;
- when the shape cannot be read it does not refuse: the fetch's default order applies (`can't plan
  before download`).

The default order itself (convert/fetch.cpp `gguf_rank`) now puts BF16 and F16 last: NVFP4, MXFP4,
Q8_0, Q6_K, Q5, Q4, IQ4, Q3, Q2, then the full-precision files the engine does not serve.

The rule judges an idle card of the device (`device.free_basis` `idle_card`), so the same card type
and the same flags get the same file. `--plan --no-load` on a live GPU builds its quant table on the
idle card too, and reports the free memory now beside it (`device.free_now_bytes`, `fits_now`, and a
`now |` line when the pick would not start right now).

**The configuration choice.** The axes a start leaves automatic (`--kv-dtype auto`, no
`--activations`, no `--state-dtype`) are chosen for the model on this GPU by one rule
([Configuration choice](../maintainer/configuration-choice.md)): among the KV codecs and activation
modes that keep the asked context per stream, the one with the best worth `-ln(T) - 25 KLD`, T the
seconds of the benchmark's request mix (20 requests of 2048 prompt + 512 answer tokens and 6 of a
long prompt, min(24576, the context per stream − 512) + 512, as a weighted geometric mean; a
context of 2560 or less prices the short request alone) on the GPU generation's reference card,
KLD the measured deviation from the exact reference (DECISIONS 73). Where the generation has no
reference card on two lab cards (today: every one but Ada), the family's defaults stand. A start
logs it before the plan:

```text
choice | KV int8, activations fast, state f16 | 150.2 tok/s decode, 11845 prefill (2 tail calls), KLD 0.0044 (estimates) | Q4_K_M: every stream holds 32768 tokens; KV int8, activations fast: the best worth on the ada reference card (...)
```

The prefill rate prices the whole request: the prompt's tokens and attention. Qwen4, Nemotron-H and
Inkling 2 end a call at every execution boundary of the chat template's generation prompt; the line
then names those tail calls (`(2 tail calls)`), each a whole-model call of a few tokens priced as one
decode step. Pinned flags stay as given; the line then says what the choice kept. The plan printed
beside it
(its memory, context and KV codec) is of the storages the start takes from the choice for the axes
left automatic (KV codec, state, rings, activations, widest chunk), not of the family's automatic
codec: `--activations exact` may take a BF16 KV cache that holds less. `--plan --no-load` prints the
same line and adds `choice` to its JSON; ninferno-ui shows it with what each other value would
change.

**JSON** (`--plan --no-load --json`, ninferno-ui `/api/plan`), schema `ninferno-dry-plan/1`:

| Field | Content |
|---|---|
| `estimate` | always `true` |
| `model` | `source`, `kind` (`hub`, `gguf`, `checkpoint`, `artifact`), `architecture`, `family` (the artifact's model_type, `""` when no family serves it), `native_context`, `params`, `shape_known`, `weights_bytes`, `weights_basis`, `own_facts` (whether the file's own tensors were read; else a round is priced from the registry's record of the model, and what a start keeps in host memory counts as the GPU's: a plan that does not fit may fit), `kv_bytes_per_token` (`bf16`, `int8`, `fp8`, `nvfp4`, `k8v4`), `window`, `builtin_mtp` |
| `device` | `name`, `source` (`GPU n`, `named board ...`, `GPU (NVML)` where CUDA does not know the GPU), `total_bytes` (CUDA's totalGlobalMem, the server's own), `class_bytes`, `card_gb` (the memory as sold: the total rounded up to whole GiB), `compute_capability`, `pci_device_id`, `pci_subsystem_id` (only for a registered variant of the product id, named by `--plan-device` or read from the card: the board the plan priced), `wddm`, `display` (the kernel-run watchdog), `integrated`, `free_basis` (`measured` or `idle_card`), `free_bytes` (before the weights), `class_reserve_bytes` (the class reserve the selection keeps beside the free memory, for the growth of what Windows holds), `desktop_bytes` (the desktop's declared share an idle card's free memory lacks); `free_now_bytes` and `fits_now` beside a quant table built on the idle card of a live GPU |
| `ask` | `context` (`"auto"` or tokens), `concurrency`, `kv_dtype` (`"auto"` or the codec), `spec` (`auto`, `none`, `mtp:3`, ...) |
| `plan` | the plan of the chosen quantization (or of the model): PLAN with `ladder` |
| `quants` | one row per listed quantization: `quant`, `format`, `bits`, `bits_per_weight` (`weights_bytes` × 8 over the model's weights: a whole GGUF tensor table's elements, else the parameter count its geometry gives; Qwen4's engram in neither), `weights_bytes` (what the plan counts: the converted size for a checkpoint), `host_table_bytes` (of `weights_bytes`, the table a start keeps in host memory: Qwen4's engram; 0 for any other model), `weights_basis` (`gguf_tensors`, `file_size`, `artifact`, `converted`), `supported`, `unsupported_code` (`""`, `drafter_file`, `converted_size_unknown`, `above_8_bits`, `nvfp4_card`, `unreadable`: a GGUF tensor type this build does not know, `activations_not_run`: the `--activations` mode pinned is one the model's family does not run, `kv_not_run`: the `--kv-dtype` pinned is one the model does not take, `spec_not_run`: the explicit `--spec` is one its Engine family does not run, `expert_offload_not_run`: `--expert-offload` for a model whose experts stay on the GPU), `why_unsupported`, `state` (`own`, `shared`, `desktop`, `no`, `unknown`, `unsupported`), `own_context`, `launch_context` (what a launch passes as `--max-context`; 0 automatic), `below_floor` (< 3.5 bits per weight), `low_quality` (< 3), `drafter_bytes` (a separate drafter's weights counted), `fits` (`state == own`), `fits_shared` (`state == shared`), `largest` (the rule's pick), `quality_authority` (`direct`, `transfer`, `estimate`, `unknown`: whether its accuracy term may decide between quantizations; the trade weighs `direct` rows only), `plan` (PLAN without `ladder`, `null` when not planned), `estimate` (`null` when not planned, else the choice model's speeds at the plan's storages: `decode_tok_s` one stream of the asked ones at `depth` tokens in its window, a quarter of the asked context or of Auto's first step and the same for every row, `prefill_tok_s`, `request_seconds` of the request mix (a `prompt` + `answer` token request and, when `long_prompt` is not 0, a `long_prompt` + `answer` one, weighted 20 : 6 in the geometric mean), `transferred` true unless `speed_basis` is `own`, `speed_basis` as in ESTIMATES below: `own`, `transferred` or `lent_generation`, `speed_why` as in ESTIMATES below, present only where a rule names a reason); a single quantization's row when one was named; empty for a single model |
| `chosen` | the rule's quantization, `null` when none fits or there is no listing |
| `pick` | `null`, or `quant`, `tier` (`own`, `own_stepped`, `shared`, `own_below_floor`, `shared_below_floor`, `desktop`), `target_context` (the step reached: of each stream's own context, or of the longest request where they share a pool), `context` (what the launch gets), `concurrency`, `card_gb`, `below_floor`, `low_quality` |
| `rule` | the rule's line (English, for a terminal) |
| `choice` | CHOICE: the configuration choice at the chosen quantization's weights |
| `expert_offload_why` | without `--expert-offload`, where the plan is of a start that keeps the experts in system RAM by itself: why (DECISIONS 469); absent otherwise |
| `fits_offloaded` | only when the plan does not fit and the same request would under `--expert-offload auto`, with every routed expert in system RAM: `quant` (of a table without a fit, else empty), `context`, `concurrency`, `kv_tokens`, `prefill_chunk`, `expert_cache_mib`, `host_bytes` |
| `now` | what a start right now would get (`product::plan_now`): the same plan at the GPU's free memory now (another process's share counted), the choice's storages and drafter kept (they are the idle card's): `free_now_bytes`, `fits_now`, `context_now` (each stream's; 0 when it does not fit), `rung_now` of `rungs`, `private_contexts_now`, `survival_now`, `reason_now`, `reason_code_now`, `reason_params_now` (as `reason_params`; one code of its own, `card_refused` with `message`: the card takes no new process for another reason than memory, such as an exclusive compute mode another process holds, so `fits_now` is false at 0 free bytes. Two sources name it: serve's plan, where the card refused a new CUDA context and `message` / `reason_now` name the CUDA error; and ninferno-ui's in-process fallback, where NVML reports the compute mode (prohibited, or exclusive with a process on the card and no MPS server of this user) and `message` / `reason_now` give NVML's mode and the id of the process that holds the card). ninferno-ui computes it at each request from NVML's free bytes (≈ under WDDM); `--plan --no-load` for a hub table's pick. Absent when the free memory is not known |
| `rule_code`, `rule_params` | the same as data for a page to word: `largest_fits` (`quant`, `tier`, `planned_context`, `drafter_context` where the start keeps a drafter beside a shorter context of each stream's own, `below_floor`, `low_quality`), `largest_drafting` (the same and `plain_largest`: under `--spec auto`, the rule's largest decodes plainly at the asked streams, and `quant` is the largest of its tier and target context that drafts there and is at most one bit per weight below it, measured, bits above Q8_0's 8.5 counting as 8.5, and has 3 bits or more; the largest plain one stays where the drafting one is further below, where a row on the way down decodes plainly only by an unmeasured bound (a preliminary profile, a placeholder load table, a file whose header was not read: its speculation unknown; a drafter that does not fit beside the row's weights is known to be off), and where the worth weighed the rows, DECISIONS 113, #1437; or `plain_no_room`: the larger one has no room for its drafter, DECISIONS 216; or `plain_each`: it keeps its drafter with that many tokens for each request, 0: with as many, over a rougher KV cache; `plain_times_slower`: how much slower it is by the rows' estimates, where both are known), `best_worth` (the same and `largest`: on a GPU generation that decides, the configuration choice weighed the quantizations of the rule's tier by worth and took `quant` over the largest; and the trade, each at its own choice on the generation's reference card: `time_ratio` the largest's seconds per request over the pick's (above 1: the largest is slower), `kld_delta` the largest's KLD less the pick's (below 0: the largest is more accurate), `accuracy_weight` the lambda that priced them); where the worth would weigh them, `quality_estimates` (the supported quantizations whose accuracy is an estimate, not a measurement of their own files: they take no part in the trade, #368) and `quality_withheld` (the rule's own pick is one of them: no trade, the largest stands), `none_fits` (`smallest`, `reason_code`, `reason_params`, `fits_instead`), `none_served`; always `concurrency`, `card_gb`, `automatic`, `context` |
| `source_facts` | serve's document only (not ninferno-ui's in-process fallback): a subset of the model facts the plan stood on (`product::plan_facts_json`): `model_type`, `architecture`, `native_context`, the attention and recurrent geometry, `hidden`, `ffn_active`, `vocab`, `params`, `weight_bytes`, `weight_basis`, `shape`, `host_table_bytes` (only with a host table); not the family's state shape or the speculation, vision and workspace-query shares; [tests/fixtures/plan/bench_models.json](../../tests/fixtures/plan/bench_models.json) keeps them per bench recipe (`python3 tools/plan/bench_models.py`) |

PLAN:

| Field | Content |
|---|---|
| `planned` | the facts were enough to plan (else `reason`) |
| `fits` | a rung was selected |
| `rung`, `rungs` | the selected rung (1 is the top; 0 when none) and the ladder's length |
| `reserve`, `reserve_kept` | how the rung was admitted (`kept`, `soft`, `warm_up`) |
| `context`, `pool_contexts`, `private_contexts` | the rung's context, the whole contexts its pool holds, and whether every stream has one of its own (`false`: the streams share one pool) |
| `chosen` | the rung: `context`, `kv_tokens`, `cached_states`, `ring_tokens` (each request's in the sliding layers' rings where the requests share them, else 0), `prefill_chunk`, `step`, `survival`, `bytes` (`kv`, `states`, `rings`, `workspace`, `graphs`, `fixed`, `total`, `workspace_basis`: `start: <what sized it>` where the family sizes it with a start's own capacity functions over the facts (Gemma 4 without vision, #302: "start: no speculative round" or "start: the MTP round at window W, R row(s)"), else `formula` or `formula: <why the query did not answer>`), `needed_bytes` |
| `description` | the rung in words |
| `workspace_regions` | the chosen rung's text prefill arena region by region, where the family's planner records them (Qwen 3.5): `op` (`L03.gdn.output`, `output_head`, `sampling`), `offset` (from the prefill arena's base, not the whole workspace), `bytes`, `scratch` (an op's raw scratch, not a tensor); `[]` under the formula or when nothing fits |
| `kv_dtype`, `state_dtype` | the codecs the plan resolved (`auto` resolved for the family and the card) |
| `weights_bytes`, `free_bytes`, `free_after_weights_bytes`, `head_bound_bytes`, `class_reserve_bytes`, `base_margin_bytes`, `allowance_bytes`, `context_ceiling` | the selection's inputs; `head_bound_bytes` is what a start puts beside a BF16 output head so that a step or a speculative round leaves out most of its rows (0: nothing), already taken off `free_after_weights_bytes` |
| `estimate_basis`, `estimate_reason` | `family_planner` (the rung bytes are the start planner's but the workspace) or `approximate` and why |
| `reason`, `fits_instead` | when nothing fits: why, and `[{concurrency, context}]`, the longest automatic context each concurrency fits |
| `reason_code`, `reason_params` | the reason as data: `""` (fits), `shape_unknown`, `weights_too_big` (`weights_bytes`, `free_bytes`), `smallest_plan_short` (`weights_bytes`, `needed_bytes`, `free_after_weights_bytes`, `short_bytes`, `context`, `concurrency`), `survival_only` (`context`, `reserve_bytes`), `activations_not_run` (the `--activations` mode pinned is one the model's family does not run: `fits` is false whatever the memory holds, and a start refuses it before any weight loads with the same words), `kv_not_run` (the same for a `--kv-dtype` the model does not take), `spec_not_run` (the same for an explicit `--spec` backend or depth the model's Engine family does not run, e.g. any `--spec` on Inkling 2, DFlash on Gemma 4, MTP deeper than 5 on Qwen), `expert_offload_not_run` (the same for `--expert-offload` on a model whose experts stay on the GPU) |
| `ladder` | every rung, top first, as `chosen` |
| `speculation` | SPEC: the speculation the plan was made with |

CHOICE:

| Field | Content |
|---|---|
| `task` | `context` (the own context per stream the choice settled on), `contexts` (the steps tried), `concurrency`, `prompt`, `answer`, `long_prompt` (the long request of the mix; 0: none), `mix_short_requests`, `mix_long_requests` (20 and 6), `accuracy_weight` |
| `why` | the decision in one line (English) |
| `by_worth` | `true` when the worth decided; `false` when the quant rule and the family's defaults stood (no reference card for this generation, or a constant set still on one lab card: the `why` says which). Under it a KV codec whose read cost on the generation rests on fewer than two lab cards stays only as the default or a pin (its alternative's `why_code` is `default`) |
| `activations_by_worth` | `true` when the worth decided the activations too (the reference card's exact-route factor rests on two lab cards: Ada); `false` where the default (or the pinned) activations stood: on Blackwell (GB20x) the KV codec is decided and the activations keep `fast` (#851) |
| `why_code` | what kind of `why` it is, for a caller's own words (#618): `by_worth`, `defaults` (a gate is closed: `gate_code`), `no_fit`, `pin_refused` (`--activations exact` with a rounded state pinned), `activations_not_run`, `kv_not_run`, `spec_not_run`, `expert_offload_not_run` (a pin the model does not take: no choice was made) |
| `gate_code` | `open` where the worth decides the KV codec (and, where `activations_by_worth`, the activations; on Blackwell GB20x the activations keep the family's default with the gate open), else the first closed gate of `gates_closed` on the `switches` axis (the reason `why` gives in English), with `no_fit` too (nothing holds the context, the gate is reported all the same); `""` only where the choice was not run (`pin_refused`, `activations_not_run`, `kv_not_run`) |
| `gates_closed` | every closed gate, in the order the choice reads them: `axis` (`switches`: the KV codec and the activations; `quant`: the quantizations' trade, the quant table's), `code` (`lent_generation`: a compute capability with no generation row; `no_reference_card`; `reference_other_capability`: the card's compute capability is not its generation's lab cards' (the GB10, 12.1, under the RTX 50 cards' 12.0), so their rates give the estimate and decide nothing (#863); `reference_one_card`: its KV read factors rest on one lab card; `family_unmeasured`: no KLD terms on the family; `kv_terms_one_card`; `int8_unmeasured`, `int8_one_card`: the int8 activations' term on the generation; `accuracy_gate_closed`: a test switch; `quant_curve_unmeasured`, `quant_curve_one_card`: the family's quantization curve; `quant_switches_closed`: the curve rests on two cards but the trade waits on a closed gate of the switches, whose measurement opens both), `opens_with` (the measurement that would open it: `generation_row`, `capability_lab_cards` (the KV read factors on two lab cards of the card's own compute capability), `reference_factors` (the KV read factors on two lab cards of the generation; the activations also need the exact-route factor there), `family_kld_terms`, `kv_kld_second_card`, `int8_kld`, `quant_curve`; `""`: none), `generation`, `family` (`""` where not its), `cards` (the lab cards the constant rests on now). Empty where every gate is open |
| `decided_on` | the reference card the decision priced on, beside the board the estimates are for (an L4 decides as Ada's reference card and is estimated as itself): `generation`, `cards` (the lab cards it is the mean of; `""` when `lent`), `lent` (a compute capability with no generation row: priced on the board at the nearest generation's rates, deciding nothing), `decides` (its KV factors rest on two lab cards), `activations_decide` (the exact-route factor too), `sms`, `clock_mhz`, `dram_gb_s`. `null` without a reference card (nothing decided by worth) |
| `answer_scale` | what a quantization's KLD against Q8_0 means in answers: `calibrated` (`true` only for the one model calibrated, on its own measured files), `family`; where the family has a scale: `model` (`Qwen3.5-9B`), `benchmark` (`mmlu_pro`), `points_per_kld` (40: about 0.04 MMLU-Pro points per 0.001 KLD, [configuration choice](../maintainer/configuration-choice.md)), `applies_to` (`quant_kld_vs_q8_0`: the quantization's own term, not the switches'), `basis` (`models` 1, `quantizations` 2, `noise_points` 0.2: a run's mean reproduces within it); `why_code` where not calibrated (`family_not_calibrated`; `model_not_calibrated`: another model of the family, such as a 27B, its Q8_0 too, or files the curve did not measure, such as a local file opened by path without its digest; `no_choice`: nothing was chosen, so no quantization's files say) |
| `resolution` | the band of the best worth's speed estimate on the reference card, as a fraction (`resolution_basis` says what it rests on, `resolution_decides` whether it decides at that width, `resolution_floor` the width it is resolved at where it does not), set only where a reference card exists (today Ada and Blackwell GB20x, and a compute capability with no generation row, which runs on a lent generation's rows); 0 on every other board, whatever its generation. Each comparison of the resolution rule, the best worth against a candidate, is resolved at the width of its own band (by the wider of the two estimates' bases: the full band where it decides, else its floor), which is not always this one: a strictly more accurate candidate no slower than the best worth by more than that width is chosen over it (DECISIONS 75), and an alternative losing by less than its own comparison's width on a different speed is `within_resolution` (#301) |
| `resolution_basis` | what `resolution` rests on: the basis of the best worth's estimate. `none`: no reference card, resolution 0; this is what Blackwell GB100, Ampere (GA10x, GA100), Turing, Volta, Hopper and Thor boards report today, even where a measured error exists for the generation. `own`: it rests on the generation's own rows, their measured decode error (Ada three lab cards, GB20x two). `transferred`: on Ada, it reads a weight class or a row not measured on two Ada cards (an IQ3 quant, the exact route's prefill, the BF16-KV prompt kernel): no error of such a carry is measured, so `resolution` is the assumed worst case (the largest measured carry of Ada's rows onto an older generation); on GA10x, Turing and Volta the measured carry of Ada's rows onto the generation (one lab card each), served once such a generation has a reference card. `unmeasured`: a compute capability with no generation row; the same assumed worst case, a label, not a bound. Each comparison the rule weighs takes the band of the wider of its two estimates' bases: one with a `transferred` or lent estimate on either side does not decide and is resolved at `resolution_floor` |
| `resolution_decides` | `true` when the band may decide at its full width: an `own` band, its error measured on two or more lab cards. `false` otherwise: a `transferred` or `unmeasured` band rests on one lab card or on an assumption, so it never widens a decision: a comparison resting on it is resolved at `resolution_floor` only (the `why` says so). The worth itself still ranks the candidates by their point estimates |
| `resolution_floor` | the Own band the reported band widens, of two or more lab cards: the board generation's own (Ada's 0.0226, three cards), on a compute capability with no generation row the lent generation's (cc 13.0, priced from Blackwell's rows: 0.0170), else Ada's. The estimates are indistinguishable at least within it, so every comparison is resolved within it, a `transferred` or `unmeasured` one never beyond it; 0 without a reference card |
| `chunk_by_speed` | `true` when an MoE's prefill chunk was the fastest on the generation's reference card; `false` when the default (or the pinned) chunk stood |
| `chunk_basis` | what the chunk decision rests on: `own` (the generation the shares were measured on: it decides), `carried_curve` (another generation with two cards of MoE prefill rows: its saturated rate times the measured slope estimates the chunk, never decides it), `verified_curve` (such a generation whose carried curve a sweep on its own cards verified, today GB20x: it decides by speed on the generation's reference card, DECISIONS 88), `transferred` (neither), `none` (not an MoE, or the MoE chunk gate is closed) |
| `chunk_estimate` | with `carried_curve`: the chunk the carried curve predicts fastest on this board; an estimate for an A/B, the pick stays the default |
| `kv_options` | every `--kv-dtype` codec as a start of this model takes it: `codec`, `allowed`, `why_code` (`""`, `family_codec`: the family keeps BF16 or FP8 only, `head_width`: the Qwen paged pool's layout takes another head width, `shape_unknown`), `why` (English), `slow_on_card` (FP8 codes widened in software: no E4M3 instructions below sm_89; the codec runs, slower). The engine's own rules; ninferno-ui's KV buttons are drawn from it |
| `activations_allowed` | the `--activations` modes the model's family runs (`fast`, `exact`, and `int8` for Qwen), whatever is pinned: what ninferno-ui's selector offers |
| `drafter_load_price`, `drafter_default`, `drafter_default_by_load` | each drafter option's price over the loads the server runs (its speed over plain decode's on DECISIONS 73's mix at 1, 2, 4, ... and `--max-concurrency` requests, every request held, each at its own load table; `null`: not priced), the drafter that stands where the worth does not decide the axis, and whether that is another than the profile's own (DECISIONS 117, 334: the best priced option) |
| `chosen` | `null` when nothing fits (or a pinned `--activations` mode the family does not run: `why` says so); else `quant` (the quantization it was made at), `chunk` (the widest prefill chunk), `kv`, `ring`, `state`, `activations`, `depth` and `decode_tok_s_at_depth` (its decode at the quant table's depth), `drafter_gain` with a drafter (`one_request`: the gain one request measured; `at_concurrency`: the gain counted at the task's concurrency; `bounded_depth` and `depth_measured` where the load table bounds the depth there; `plain_from_streams` where it decodes plainly; `joint_verify_scale` where a computed price supplies the gain (the round cost's, not a measured loaded gain): R_1 / R_C at the count that supplies it, which is the task's own streams or, when `joint_priced_at_streams` is present, that smaller count the gain is held from (the field is that entry's scale, never a blend; absent where no price is counted: a single stream, plain decode (`plain_from_streams` reached), an unmeasured drafter, a bounded depth the profile did not measure (at the task's streams, or at the smaller count that would supply the price), a price above 1 (it would raise the gain), a count with no price at or below it); `note` under load: priced, held from a smaller count, or a ceiling where the joint verify is not priced), `quality_authority` (whether the quantization's accuracy term may decide between quantizations: `direct` (its own files measured), `transfer`, `estimate` (shown only), `unknown`), and ESTIMATES |
| `alternatives` | every other value of each axis with the others kept (and, under a pick moved by the resolution rule, the best worth once, under the first axis it differs on, its `value` naming each differing value joined by ` + `): `axis` (`kv`, `activations`, `drafter`, `chunk`, `state`, `ring`: the choice is made at one quantization, the quantization table's row), `value`, `why_code` (`no_fit`, `lower_worth`, `within_resolution` (it loses by no more than the smaller of its own comparison's width with the chosen (#618: the band of the wider of the two estimates' bases, the full `own` band where it decides, else that band's floor, so not the choice's `resolution` where the best worth is `transferred`) and the two's speed difference: indistinguishable, the point estimate decides; the one exception is the best worth passed over for a strictly more accurate candidate inside its comparison's width (or for one no slower and more accurate than such a candidate: the text says so), and any other candidate inside its band, with a positive `worth_delta`), `outside_resolution` (a higher worth than the chosen, but slower than the best worth by more than its comparison's width: the rule does not weigh it), `tie_context` (the same worth: the chosen keeps more context), `tie_order` (the same in every respect: the listing order), `default` (a gate is closed: the family's default, the default chunk or the speculation profile's drafter stands), `unmeasured` (a drafter's gain is not measured on this card: the profile's drafter stands), `coupled`: the ring and state follow the KV codec and the activations), `why_not` (English), `worth_delta`, and ESTIMATES |

ESTIMATES: `own_context`, `fits`, `decode_tok_s`, `prefill_tok_s` (on this board: estimates, not
measurements), `speed_transferred` (true unless `speed_basis` is `own`), `speed_basis` (`own`: the
card's generation's rows, each on two lab cards; `transferred`: a constant from another generation or
one lab card, or an MoE decode step whose kernel pair the op was not asked (no route query in the
program, or no answer for a layer kind), or one on assumed banks; `lent_generation`: the card's compute capability has no generation row of its own and
the nearest one's stand in, a rough estimate that decides nothing), `speed_why` (present only with
`speed_basis` `transferred` where a rule names a reason, one reason among any others: `MoE route not
queried`: the program registers no MoE route query (ninferno-ui), so the step takes the measured
kernel pair's share past one stream; `MoE route not answered`: the query gave no kernels for a
layer kind; `MoE banks assumed`: the file does not tell the format its routed banks are kept as
(Gemma 4's GGUF MXFP4 experts, a split MoE GGUF's parts), so the bytes priced and the pair asked
may not be what the start runs; at any stream count), `request_seconds`, `kld`, `kld_terms` (`[{axis, value, kld,
measured, transferred, source, evidence}]`: `measured` true only for `evidence` `measured`,
`transferred` for a term measured on another family; `evidence` what the term rests on: `measured` (a
quantization's own files, or the family's switch), `proxy` (the same quantization label measured on
other or unknown files), `interpolated` (the curve by bits per weight), `stand-in` (the axis's worst,
or another codec's term), `reference` (a Q8_0: 0 against itself)), `worth`, `decision_seconds` (the
request mix on the reference card, the price the worth reads; `null` without one), `decision_basis` (its
speed basis; `null` without one), `weighed_at` (the width the resolution rule weighed it at; 0: not
weighed), `band` (the errors of the numbers shown, never a decision's: `decode` by the board's
generation and the estimate's `speed_basis`: `basis` (`own`, `transferred`, `unmeasured`), `rms`
(ln of predicted / measured), `decides`, `floor`, as `resolution` above but for the board; `prefill`:
`kind` (`dense`, `moe`), `prompt` (the estimate's), `from_prompt`, `to_prompt` (3122 .. 21928: the
measured prompts the error is over), `rms` and `worst` only where the generation's measured error
holds for this estimate (`choice_constants.h` `kPrefillPredictionError`: the dense model's prefill on
the fast route against `tests/fixtures/choice/prefill_measured.json`, recomputed by
`ninferno_choice_test`, a row per generation of two or more lab cards), else `null` with `why_code`
(`short_prompt`, `long_prompt`: outside the measured prompts, the short request's 2K among them (a
request's fixed time is not modeled); `moe_unchecked`; `generation_unchecked`: no row of two cards;
`not_fast_route`: the exact or FP4 route; `transferred`: the estimate is not `own`), `stated_rms`,
`stated_worst`, `cards` (the generation's row whatever it holds; `null`, 0 without one)),
`answer_points_lost` (the MMLU-Pro points the quantization's KLD against Q8_0 stands for, lost against
Q8_0, by `answer_scale`; not the switches' terms; `null` where not calibrated, `answer_points_why_code`
says why).

SPEC:

| Field | Content |
|---|---|
| `ask` | `auto`, `none` or the explicit label |
| `served`, `backend`, `depth` | what the start would serve (`plain`, `mtp:3`, `dflash2:7`, ...) |
| `drafter`, `drafter_kind` | the drafter (`mtp`, `dflash`, `dflash2`, `gemma4_assistant`, `nemotron_h_mtp`) |
| `basis`, `source` | where the choice came from: `own` (this GPU's profile), `similar` (another GPU's standing in), `generic` (the `*` profile), `builtin` (the built-in drafter's untuned default), `measured` (the lab's measurement of this target's weights with its drafters: a registry pair, spec/pairs.h), `preliminary` (no pair measured these weights: another quantization of the same repository, at the same commit first, else at the commit measured last (said "at the repository's commit ..."), the one nearest in bits per weight within its bit class (`source` "registry sibling ..."), else the choice of its group, pairs of the same family, drafter kind and bit class on two or more lab cards), `measured_plain` (a profile whose choice is plain decode: measured faster without speculation here), `explicit`, `none` (no profile) |
| `depths`, `floor` | the depths the engine captures and the watchdog floor |
| `load`, `load_label`, `load_basis` | the profile's load table (`[{lanes, depth}]`, after the stand-in cap); `load_basis` is `measured` (the profile's own measured table), `facts` (derived from the card's facts and the measured gain), `literal` (a built-in table, or a table cut for a shallower or fallback depth it was not checked at) or `none` |
| `depth_at_concurrency` | the depth a step of `--max-concurrency` lanes runs at |
| `side_drafts` | the side drafts a launch gives each of its rows (`--side-drafts`), as `depth x rows: columns` (`5x1:10,5x2:4`); `none` without any |
| `sure_chains` | the launches whose chains stop themselves (`--stop-chains`), as `rows:most drafts@floor` (`1:5@0.63`); `none` without any |
| `side_price` | under `--spec auto`, what side drafts do to a round's price on this card: per configuration label and stream count, the price with 1, 2, ... of them a row over the chains' alone (`{"mtp:5": {"1": [1.004, 1.008, ...], ...}, ...}`). `side_drafts` takes the count whose rounds take the least time over the measured sections for it |
| `fallbacks` | the start's order as tried: `[{step, label, fits, served, note}]`, `step` one of `profile`, `explicit`, `fit_fallback`, `shallower`, `head`, `plain`, `pool_head`, `pool_plain`; `served` marks the one the start ends on |
| `notes` | the resolution's notes |
| `round_cost` | under `--spec auto`, what a round of each measured configuration costs in the resolved profile, in plain decode steps (`{"dflash:7": 1.9, ...}`): per corpus section a round's seconds over plain decode's seconds a token, the mean over the sections; the chains alone, as `spec-tune` times them, without the columns of side drafts. Where `source` says the rounds were priced from the weights' bytes it is the facts' R(k) for this card, otherwise the measuring card's; `{}` with no profile |
| `joint_scale` | under `--spec auto`, where `load_basis` is `facts` (the bounds come from the joint price on this card; `{}` otherwise): per configuration label and stream count, R_1 / R_C, the one-stream round's price over the joint verify's (`{"dflash:3": {"2": 0.93, ...}, ...}`). The bounds (`load`) take, at each count in turn, the depth whose gains times this ratio are all above 1 and greatest for the choice they serve worst (leximin over the overall, thinking and non-thinking choices), but keep that of the count before (at two requests the choices' own) while the best leads it by 1 % or less; plain decode where none is above 1. Where rounds choose their columns (`side_drafts`), R is the served round's price over what its columns add to the chain's tokens, each count with its own (DECISIONS 232) |
| `gains` | beside `joint_scale`: per label the one-request gain the bounds multiply for the overall choice: its own at its depth, the profile's measured gain over every section below it (`{"dflash:7": 1.92, ...}`); a label with no measured gain is absent. The thinking and non-thinking choices weigh their own sections' gains |
| `load_rule`, `section_gains` | beside `joint_scale` (`null` and `{}` otherwise): which table `load` is. `per_choice`: each choice the Engine runs at its own depth and sections, by the `gains` above (a per-request choice, `per_request`). `one_configuration`: without a per-request choice the Engine runs the served configuration for every request, so the bounds judge it on each group of sections its requests decode, and `section_gains` holds the gains they take: per group (`thinking` where the server thinks, `answer` for math, code and prose) and label, the measured gain over that group (`{"answer": {"dflash:3+head": 1.64, ...}, "thinking": {...}}`). A depth where any group's gain times R_1 / R_C is at most 1 is not run (DECISIONS 109) |
| `by_thinking` | the profile's choice for requests with thinking and without, where the plan serves the profile's own choice: `{thinking: {config, speedup}, non_thinking: {config, speedup}, per_request}`, each the entry for that flag of the menu the start serves (`plain` when it decodes plainly), `speedup` the decode the profile measured for that configuration against plain (1 for a plain decode it chose; 0: not measured), `per_request` whether each request runs its own (`--spec-select thinking` by the measurements); `null` elsewhere |

### KV capacity

- `--kv-capacity` fixes the shared Main Text KV pool used by active requests and retained prefixes.
- `auto` takes the plan rung's pool (every runtime byte counted: KV, cached StateImages,
  workspace, the CUDA Graph allowance; a drafter's weights are loaded before the free memory is
  measured). It leaves 32 MiB for the CUDA
  driver's own allocations (streams, events, kernel code loaded on first launch), measured at 9-20
  MiB while starting and nothing after it; the `--kv-auto-headroom-mib` default is the table value
  above. Omitted, `--kv-capacity` is `auto` with an automatic context.
- On a GPU Windows shares (native Windows under WDDM, WSL 2), `auto` also leaves Windows the class
  reserve: a 32nd of the card, at most 1 GiB, and an 8th, at most 4 GiB, on the card that drives
  the display; on a GPU sharing the host's memory (GB10, Jetson) an 8th, at least 4 GiB. Only a
  survival rung, a `warm_up` admission or an explicit `--kv-capacity` (or `--max-context` at one
  slot) gives it up. The desktop's memory grows while
  ninferno runs, and a full card makes Windows page the pool out, with the desktop frozen meanwhile
  (an RTX 5090 left with 0.55 GiB took 1.8 s to give another process 3 GiB; with 5.5 GiB left, 51
  ms).
- An explicit `--max-context` is each request's limit. With one slot the pool is exactly that many
  tokens. With several it is `auto`: the ladder's pool rungs, from `--max-concurrency` x
  `--max-context` (every slot's full context) down to one context. When the full pool does not fit,
  the startup log says how much it holds. A request then waits while the pool is full (8 slots of 4,096 tokens in a
  4,096-token pool ran 7 requests at a time with 512-token outputs).
- Capacity resolves once at startup. `/v1/models` reports the context as `max_model_len`.

### FP8 keys and values

- **Dense decoders** (dense_decoder and moe_decoder artifacts: gpt-oss, Llama, Muse Glimmer, ...)
  keep their full layers' keys and values in FP8 rows by default on sm_89 and newer
  (`--kv-dtype auto`). `--kv-dtype bf16` restores BF16. Below sm_89 `auto` stays BF16; there
  `--kv-dtype fp8` stores the rows as int8 codes (see the sm_75 to sm_88 item below). A dense_decoder's
  sliding rings follow its KV cache (FP8 under FP8 KV); a moe_decoder's (gpt-oss) stay BF16 unless
  `--sliding-kv-dtype fp8`.
- gpt-oss-20b at about 88K context decodes 157 -> 185 t/s (RTX 4090), 159 -> 192 (RTX 5080), and 316
  -> 350 at 48K (RTX 5090), with perplexity on a book unchanged within noise (windows 256 and 2048).
  Short requests are unchanged. The prefill of a long prompt costs 2-5 % more (the attention widens
  the FP8 tiles in shared memory).
- **Gemma 4** keeps its full layers' keys and values in FP8 by default on sm_89 and newer
  (`--kv-dtype bf16` restores BF16), and its sliding rings follow: FP8 under FP8 KV, BF16 with
  `--sliding-kv-dtype bf16` or under BF16 KV. The rings grow with every slot and cached state (31B: 0.78 MiB per ring row in BF16, window
  1024 + chunk - 1 rows each).
- **sm_75 to sm_88** (Turing, Ampere) convert no FP8 in hardware, so there `--kv-dtype fp8` stores
  the dense decoders' and Gemma 4's rows (full layers and rings) as int8 codes in the same layout:
  one byte per value and an FP32 scale per row, which the kernels widen natively. server_start
  records and the CLI metrics name it `int8-row256` (`fp8-e4m3-row256` where the codes are E4M3).
  The rows halve the KV bytes; their speed against BF16 depends on the card and the context:
  RTX 3090 gpt-oss-20b decode +6.5 / +12.6 / +16.1 % at 32K / 65K / 88K, prefill -1..-2 %;
  RTX 3090 Gemma 4 12B decode +0..+1.6 %, prefill -2.5..-4.6 %; RTX 2080 Ti Gemma 4 12B decode
  -1.7..-4.5 %, prefill -3.5..-6.8 % (the prefill attention runs about 19 % more instructions to
  widen the codes). `auto` keeps BF16 below sm_89; `fp8` there buys context and slots, not speed,
  except the long-context decode of the dense decoders on Ampere. The Qwen paged pool's `fp8` stays E4M3
  codes on every build (software conversion below sm_89).
- Measured with every layer in FP8 against BF16 (`ninferno-gemma4 score`, 32 chat windows of 2,047
  scored tokens, 65,504 in all): mean next-token NLL moves by -0.002 +- 0.018 and +0.007 +- 0.014
  (26B-A4B NVFP4, artifact / BF16-activation profile) and +0.009 +- 0.012 and +0.006 +- 0.007 (31B
  NVFP4). The +- is the standard error over the windows, of the same order as switching the model's
  own activation profile (+0.028 and -0.001). The top-1 token agrees with BF16 at 75-97 % of
  positions, so FP8 is neutral in NLL, not in bytes.

### Checkpoints and resource pressure

Each reusable checkpoint contains KV and complete continuation state. At admission, capture, and
finish boundaries, resource pressure may keep its KV on Device, move it to pinned Host memory, or
evict the checkpoint. The planner compares incoming-request work with the later recovery cost imposed
on retained checkpoints. The continuation states kept on Device are the ones used last: a request
that needs a place takes that of the state used longest ago, which moves to Host. Active requests
retain their state and completion reservations, and placement choices preserve model semantics. The
full policy and invariants are defined in
[Resource scheduling and context cache](../maintainer/resource-scheduling-and-context-cache.md).

### Prefix reuse

Compatible prefixes are reused for both text and multimodal histories unless the server starts with
`--no-prefix-reuse`.

- A multimodal hit additionally requires matching token types, three-axis MRoPE positions,
  encoded-media digest, grid, and consumer spans. Media wholly inside a matched prefix skips Vision
  execution, while new suffix media is encoded normally.
- Reuse validation covers KV, recurrent state, hidden state, selected-backend state, and the exact
  prompt frontier.
- With stable `preserve_thinking=true`, the auxiliary checkpoint rolls to the message frontier
  immediately before the current response's deterministic generation prologue. A normalized
  response, compact-summary instruction, or replacement user suffix therefore replays the small
  generation prologue and only the changed suffix, while retaining the complete stable conversation
  prefix.
- Stable `false` places the turn-closure checkpoint before the first assistant opener in the open
  turn, so closing that turn can recompute its opener and omit its reasoning without discarding the
  preceding conversation.
- `preserve_thinking` selects the capture frontier for newly created checkpoints. Existing exact
  checkpoints remain reusable across a mode change. If the desired boundary is behind the selected
  reuse frontier and has no snapshot, the Engine keeps the valid hit and defers the new checkpoint.
  A later request that diverges before every retained checkpoint starts from root. The JSONL
  completion record exposes the restored checkpoint as `prefix_reuse_path`.
- Reasoning-effort changes participate in rendered-token identity and exact-prefix selection.
- An appended mid-conversation system message is an ordinary prompt suffix, so an unchanged prior
  history remains eligible for `private_endpoint`. If the client modifies, removes, or moves a
  historical system message, the token prefix genuinely differs and a miss/reset is correct.
- Reuse starts at a checkpoint the engine records by itself: the previous request's end
  (`private_endpoint`), the end of a turn, the end of the prior assistant message, a shared
  stable prefix (the tools, the system prompt, a part marked `cache_control`), a replayed
  response, or a long anchor inside a long message. A request that grows the previous request's
  last user message inside that same message (RAG appending passages, an editor resending its
  buffer, a scratchpad kept in the last message) diverges after the last of these, so it reuses
  only up to the checkpoint before that message (nothing when it is the only message), even
  though most of its tokens are cached (#485). Put the growing part in a new message, or end the
  stable part with a message boundary, to keep it reusable. On models with recurrent or
  sliding-window layers (GDN, SWA) or a drafter (MTP, DFlash) this stays so: their state cannot
  be cut back to an arbitrary token.

### Finish reasons, tools and usage

- Output-limit and context-capacity finishes map to `length` / `max_tokens`. Ordinary model or
  string stops map to `stop` / `end_turn`. A turn with tool calls reports `tool_calls` /
  `tool_use`, unless the output was cut short (output limit, context capacity, the device's memory, a repetition loop):
  then it reports `length` / `max_tokens` (`model_context_window_exceeded` for the context) and
  still carries the calls that were complete, as Responses does with `incomplete`. A client that
  runs calls only on `tool_calls` / `tool_use` thus does not run a cut turn's calls and can retry
  with a larger limit. A repetition loop cuts like the limit does: the call it loops in is dropped
  (a Qwen call that is complete up to its `</parameter>` is not closed then, since more parameters
  may have followed). Responses reports a cut turn as `incomplete` with `incomplete_details.reason`
  always `max_output_tokens` (the protocol's only reason, also for the context and repetition),
  and the complete calls stay in the turn's output items and in the history a later request
  continues from (`previous_response_id`).
- Function tools are rendered into the model prompt and generated calls are parsed into protocol
  responses. NInferno does not execute tools. It enforces client JSON Schema through constrained
  decoding only where stated above (forced or `strict` tool calls and JSON `response_format`).
- Prompt-token usage includes chat-template and expanded media tokens. Generated-token usage comes
  from accepted output token IDs, including a stop token whose decoded text may be withheld.

## Error codes summary

| Status | Code | Cause |
|---|---|---|
| 400 | `vision_disabled` | media or media token count without `--vision` |
| 400 | `invalid_media`, `invalid_media_url` | bad media bytes/content; bad media URL |
| 400 | `remote_media_disabled` | a media URL on a server that does not fetch them (`--remote-media`) |
| 400 | `invalid_prompt` | failure in the normalized prompt contract |
| 400 | `context_length_exceeded` | expanded prompt beyond `--max-context` |
| 400 | `media_budget_exceeded` | media preprocessing resource rejection |
| 400 | `too_many_messages` | more than `--max-request-messages` |
| 400 | `thinking_budget_capacity_insufficient` | no room for the early-close suffix |
| 400 | `conflicting_template_option` | conflicting `enable_thinking` and effort, or thinking budgets |
| 400 | `unknown_parameter` | unknown top-level Responses field |
| 400 | `background_not_supported` | `POST /v1/responses/{id}/cancel` |
| 400 | (no code; `param` names the field) | a sampling value out of range: `temperature` [0,2] (Chat, Responses) or [0,1] (Messages), `top_p` and `min_p` [0,1], `top_k` [0,64], penalties [-2,2] |
| 401 | `invalid_api_key` | missing or wrong key with `--api-key` set (Anthropic shape on `/v1/messages`) |
| 400 | `invalid_assistant_history`, `invalid_tool_history` | unrepresentable Responses history |
| 400 | `previous_response_not_found` | `previous_response_id` names a Response the store no longer has (a restart, an eviction, a `DELETE`, or `store: false`), on Create and `input_tokens`; OpenAI clients then retry once with the full input |
| 400 | `response_store_capacity_exceeded` | the request's input and context are larger than the response store (an answer that outgrows it after generation is returned unstored) |
| 403 | `cross_origin_request` | request with `Origin` while `--cors` is off |
| 404 | `response_not_found` | unknown stored Response on `GET`, `DELETE` or `input_items` of `/v1/responses/{id}` |
| 404 | `not_found` | a path no endpoint serves (JSON body naming the endpoints) |
| 408 | `request_body_too_slow` | body arriving slower than `--request-body-min-kib-per-sec` |
| 413 | `request_too_large` | body above `--max-request-mib` |
| 415 | `unsupported_content_encoding` | compressed request body |
| 429 | `server_overloaded` | request capacity full (`Retry-After` 1 s) |
| 499 | `client_disconnected` | the client closed the connection before the response finished |
| 500 | `numerical_failure` | non-finite hidden state for one request |
| 502 / 504 | `media_fetch_failed` / `media_fetch_timeout` | remote media unreachable or 5xx / timed out |
| 503 | `request_queue_timeout` | admission deadline passed (`Retry-After` 5 s) |
| 503 | `service_unavailable` | the Engine reset its running requests (a CUDA failure, or another request's contained failure: retry, the server goes on) or the server is restarting; `Retry-After` set |
| 529 / 504 | (Anthropic) | local admission overload / queue and media timeouts |
| 200 + error event | (any code above) | a streamed request that fails after it left the queue and its headers were sent (an Engine failure): the event carries the code and message, the stream ends; a queue timeout comes before the headers and keeps its status |
| any | `compaction_not_supported` | `POST /v1/responses/compact` |
