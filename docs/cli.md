# NInferno CLI

`build/apps/ninferno` runs one request against one converted `.ninferno` model on one NVIDIA GPU
(Volta `sm_70` through Blackwell `sm_120`).

`ninferno` is a tool of a source build ([building](building.md)); the release ships `ninferno-serve`
and `ninferno-ui` instead ([serving](serving.md), [the local page](ui.md)). The choices below
(precision, KV cache, routes) are the same flags there.

Before you start:

1. Build NInferno ([project README](../README.md)).
2. Convert a model from its original Hugging Face checkpoint. Use
   `ninferno-serve <org/name> --prepare-only` ([serving guide](serving.md)) or `ninferno-convert`
   ([weight conversion](weight-conversion.md)). NInferno publishes no prebuilt model files.

The examples use Qwen3.8-27B NVFP4 with FP8 KV storage.

## Quick start

Text prompt with MTP speculation:

```bash
./build/apps/ninferno models/qwen3_8_27b_nvfp4.ninferno \
  --prompt "Summarize the difference between prefill and decode." \
  --max-context 32768 --max-new 8192 \
  --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 --lm-head-draft
```

Image input from a messages file (run from the repository root; media paths are relative to it):

```bash
./build/apps/ninferno models/qwen3_8_27b_nvfp4.ninferno \
  --messages examples/cli/messages/image_chart.json \
  --max-context 8192 --max-new 128 --kv-dtype fp8 --vision \
  --spec mtp --draft-tokens 3 --lm-head-draft
```

Save the answer and the log separately:

```bash
./build/apps/ninferno models/qwen3_8_27b_nvfp4.ninferno \
  --prompt "Return one sentence." --max-context 4096 --max-new 64 --kv-dtype fp8 \
  > answer.txt 2> run.log
```

Run `./build/apps/ninferno --help` for the exact option contract.

## Options

Exactly one of `--prompt` and `--messages` is required. The model path is the first argument.

### Input and output

| Option | Default | Meaning |
|---|---|---|
| `--version` | | Print the version and exit. |
| `--prompt TEXT` | none | Text prompt. |
| `--messages FILE` | none | JSON messages file ([format](#structured-messages)). |
| `--max-new N` | `128` | Output-token limit. Counts every committed token, including inserted control tokens. |
| `--stop-token-id N` | none | Extra stop token ID. Repeatable. |
| `--stop TEXT` | none | Extra stop string on the answer channel. Repeatable. |
| `--reasoning-stop TEXT` | none | Extra stop string on the reasoning channel. Repeatable. |
| `--raw-output` | off | Show the frontend's raw output stream. |
| `--print-token-ids` | off | Include generated token IDs in the diagnostics. |
| `--log-level trace\|debug\|info\|warning\|error\|critical\|off` | `info` | Log detail. `debug` shows every startup phase. `warn` and `fatal` are taken as `warning` and `critical`. |

### Context and memory

> **Changed: which GPU runs on a host with several.** The default GPU and `--device N` used to
> follow CUDA's enumeration, `FASTEST_FIRST` unless `CUDA_DEVICE_ORDER` said otherwise: on a host
> with an RTX 3060 on PCI bus 01 and an RTX 4090 on bus 02, GPU 0 was the 4090. Now both count
> GPUs in PCI bus order, as `nvidia-smi` does, so GPU 0 there is the 3060. To pin a card whatever
> the order, name it: `--device GPU-<uuid>` (from `nvidia-smi -L`) or
> `--device pci:0000:02:00.0`. At startup, a host with more than one GPU logs which one runs
> (`device | 2 GPUs visible; using 0000:01:00.0 ...`). MIG instances are not named by `--device`:
> choose one with `CUDA_VISIBLE_DEVICES=MIG-<uuid>`, and the process runs on it by default.

| Option | Default | Meaning |
|---|---|---|
| `--device N\|pci:BUSID\|GPU-UUID` | `0` | The GPU: N counts GPUs in PCI bus order, as nvidia-smi does (0 first); `pci:0000:01:00.0` or `GPU-<uuid>` (`nvidia-smi -L`) names one board. |
| `--max-context N` | `2048` | Per-sequence logical context ceiling. |
| `--kv-capacity N\|auto` | `--max-context` (`2048`) | Shared Main Text KV pool size. `auto` takes the plan ladder's pool rung the free GPU memory fits. Must be at least `--max-context`. |
| `--prefill-chunk N` | `1024` | Text-prefill chunk. Positive multiple of 128. |
| `--plan --no-load` | off | Print the plan these options give without loading the weights (the plan ladder, the step that fits, the speculation it would run), then exit; no `--prompt` needed. `--json` prints it as JSON (`ninferno-dry-plan/1`), `--plan-device NAME` plans for a named board (a name of the GPU table such as `"RTX 3060"`, or a PCI id such as `0x2684`, then optionally `,headless`/`,display` and `,linux`/`,wddm`; [rule](serving.md#start-the-server)). An estimate: the start decides ([reference](reference/serving.md#the-plan-without-the-weights)); a named board's free memory is 0.3-0.9 GiB below a real headless Linux start's, so such a start often holds a longer context ([#1435](https://github.com/Brontir/NInferno/issues/1435)). |
| `--kv-dtype auto\|bf16\|int8\|fp8\|nvfp4\|k8v4` | `auto` | KV storage. `auto`: the [configuration choice](maintainer/configuration-choice.md) for the model on this GPU, logged on a `choice \|` line (see [KV storage](#kv-storage-and-context)). |
| `--sliding-kv-dtype bf16\|fp8` | follows the KV cache | Storage of sliding-window KV: `fp8` under a narrower KV codec where the family's rings take it, else `bf16`. |
| `--state-dtype f32\|bf16\|f16` | one step finer than the KV cache | Recurrent-state storage: `f32` under a `bf16` KV cache and under `--activations exact`, else `f16` (Qwen 3.5). |
| `--activations exact\|fast\|int8` | chosen (`fast`) | Activation precision on quantized linears ([details](#activation-precision)); omitted, the configuration choice picks it. |
| `--rope-yarn-factor F` | `1` | Qwen 3.5/3.6: rotate with YaRN over the checkpoint's own context and admit `F` (`1..64`) times it. Other families refuse any other value. |
| `--vision` | off | Enable image input (Qwen, Gemma 4) and video input (Qwen), and load the Vision GPU allocations. A GGUF needs its `mmproj` file beside it. |
| `--no-cuda-graph` | graphs on | Disable CUDA Graph decode. |
| `--decode-steps auto\|N` | `auto` | Ordinary decode steps per round ([decode round pacing](#decode-round-pacing)). |
| `--decode-wait auto\|spin\|block` | `auto` | How the host waits for a round's end ([decode round pacing](#decode-round-pacing)). |
| `--cuda-sync spin\|blocking\|yield\|auto` | `spin` | CUDA device synchronization schedule ([CUDA synchronization](#cuda-synchronization)). |

Maintainers also have `--route-table FILE`, `--route-dir DIR`, `--drafter-registry FILE`,
`--debug-prefill-cuts P1,P2,...`, `--debug-poison BYTE`, `--debug-poison-skip SITE,...` and the
route pins below ([maintainer options](maintainer/environment.md)). No environment variable stands in for any of
them. The lab tuners (`--dense-tune`, `--moe-tune`, `--tune-cache`) time kernels on the machine,
so `ninferno` refuses them; they run in `ninferno-perplexity` (and the dense tuner in
`ninferno-dense` and `ninferno-gemma4`). The first start of a model on a GPU times some kernels
too, for four seconds at most, and keeps the faster ones for later starts: the few kernels of a
call that the ranking cannot tell apart ([the duel](maintainer/route-regret.md#the-duel)), and
whole rounds with the ring tile and without it where a kernel reads the weights ahead ([the
companion's tile](maintainer/route-regret.md#the-companions-tile-is-for-whole-rounds),
`--round-tiles auto|on|off`). `--start-timing off` leaves both out, `retune` times them again.
These options and `--cuda-sync` are
process-wide: an Engine built while another of the process is alive must ask for the same values, or
it is refused.

#### Route pins (maintainers)

Every automatic choice of a kernel family can also be made by hand, so that an A/B run can check
that the automatic one is the faster. These are test options: a pin other than `auto` is taint in
the decision fingerprint, and the startup log prints a `routes | pinned` warning for each.

| Option | Values | Pins |
|---|---|---|
| `--prefill-route` | `auto`, `a16`, `w4a8`, `i8`, `mmq`, `w4a4` | The projections of every prefill call, and of verify calls of 17 tokens or more: BF16 activations (the register MMA, tiled or staged tiles), the int8 W4A8 tiles, the Q4/Q5/Q6 G64 int8 tiles, ggml's int8 matrix kernel, or NVFP4 activations on NVFP4 weights. |
| `--decode-route` | `auto`, `a16`, `r8`, `vec`, `mmq` | The projections of decode and verify calls of 1..16 tokens: BF16 activations, the int8 R8 kernel (1..8 tokens), ggml's dp4a vector kernel (1..8 tokens), or ggml's matrix kernel (5..16 tokens). |
| `--moe-path` | `auto`, `fused`, `generic` | The routed experts: the family's fused MoE kernels (Qwen 3.5/3.6/4 SparseMoe, Gemma 4 NVFP4 experts) or the generic MoE Op. `auto` takes the fused kernels where they run; Qwen's NVFP4 experts only for the prompt and the wide rounds, the narrow ones run on the generic Op. |

`auto` is the release's selection, unchanged. A pinned family takes every call of its band it can
compute; a call it cannot (another format, a K or alignment its tiles do not take, a width past its
kernel, a policy without its activations) keeps the automatic route. A pin is refused at startup,
naming what can run instead, when this build and GPU hold no kernel of the family, when
`--activations` rules it out (`exact` takes no prefill or decode pin; `int8` no `w4a4`), when no
startup call of its band could take it, or (`--moe-path`) when no MoE layer of the model has the
choice. `ninferno`, `ninferno-serve` and the serve bench tools (`tools/bench/run_serve_corpus.py`,
`run_serve_concurrency.py`) take all three; `ninferno-perplexity` takes `--prefill-route` and
`--moe-path`. Details, and what each pin does not reach:
[route pins](maintainer/environment.md#route-pins).

`--route-policy relative|evidence|legacy|shortlist` selects the generic route policy.
The default, `relative`, ranks the kernels of decode and verify calls with a fit of measured
races on the build architecture's boards, from device and kernel facts, and takes the
evidence walk for every call the fit does not hold. It reports at startup when the fit is
inactive or was raced on earlier kernels. `evidence` is that walk alone, where the cost model
or rules decide wherever a route table entry was measured on another board. It was the
default before the ranking and is deprecated: it stays for comparisons and will be removed.
`legacy` keeps the first answering authority. `shortlist` is for maintainer comparisons. It requires a measured table in
`--route-dir` and refuses startup if the table's board class differs from the bound CUDA
device. Calls outside the table's coverage use `evidence`. Both options use existing data
without running a benchmark.
See [route policy](maintainer/environment.md#route-policy) for the applicable commands
and [scope and fallback](../tools/bench/shortlist/README.md#scope-and-fallback)
for the lab restrictions. A plan with `--no-load` cannot verify that a table loads.

### Speculative decoding

| Option | Default | Meaning |
|---|---|---|
| `--spec auto\|none\|mtp\|dflash\|dflash2` | `auto` | Backend (`off` is `none`). `auto` follows the speculation profile that came with the model for this GPU; when that does not fit the context it gives way as the server does (the profile's fit fallback, a shallower draft, the model's MTP head, plain decode), with a warning. `none` decodes plainly. |
| `--draft-tokens N` | unset | `1..15`, within the model's own ceiling ([Speculative decoding](#speculative-decoding)). Required with an explicit `--spec mtp\|dflash\|dflash2`, refused under `auto` (the server takes the profile's depth instead). |
| `--lm-head-draft` | off | Use the optimized proposal head. Needs an explicit `--spec mtp\|dflash\|dflash2`; Qwen models only. |
| `--ngram-draft-tokens N` | auto (`63` where rounds verify copies) | Copies from the context beside an MTP drafter (Qwen 3.5/3.6/3.8, Qwen4, Gemma 4) or a DFlash or DFlash2 one with side drafts: the tokens that followed an earlier occurrence of a request's last tokens are a second set of drafts, and a round verifies the likeliest of both. A copy goes on near the place an edit left, makes the edits the answer has made before, and leaves out the line numbers of a listing in the prompt, or moves them with the answer's. Where they promise more than the drafter's depth, a round of up to four requests verifies up to 15 of them, and where one request decodes and they promise much more, up to `N` (at most 63) of them alone, without the drafter: a file written again with a new name in it comes out two to five times as fast, a chat as fast as without. Muse Glimmer 1.5 with DFlash2 and gpt-oss with DFlash keep the latter rounds under `--side-drafts off` and `--activations exact`. How far they are believed follows what the request's own copies did. The model decides every token as without them: under `--activations exact` the text is the same (behind a DFlash or DFlash2 drafter Qwen has none then), in the default mode a round of another width may settle a near tie otherwise. `0` turns them off; a nonzero value is refused where no round verifies them. |
| `--ngram-min-match M` | `3` | Tokens that must recur before what followed them is a copy, at least 1. Behind an edit, near the place a copy left, two are enough. |
| `--stop-chains auto\|off` | `auto` | MTP chains that end where they stop being likely (Qwen 3.5/3.6/3.8, Qwen4, Gemma 4). Where one request decodes, the drafter goes on past the profile's depth, to 9 drafts or the model's deepest, while the chance it gives its own chain is high enough to pay for another draft, and ends sooner where it is not: plain text gets short chains, code and repeated structure long ones. The floor comes from the round's price on this card. The model decides every token as without it; in the default mode a round of another width may settle a near tie otherwise. `off`, an explicit `--draft-tokens`, several requests at once, and a request that names its own depth: chains as deep as the launch. The command line's explicit `--spec` always names its depth. |
| `--side-drafts auto\|off\|N` | `auto` | The columns a round verifies behind an MTP, DFlash or DFlash2 drafter (Qwen 3.5/3.6/3.8, Gemma 4 with MTP, the dense decoders and gpt-oss with DFlash or DFlash2). They go to the likeliest places of the drafted chain and beside it, where the drafter's next choices stand; where the chain breaks at one the target agrees with, the round goes on from it. The model decides every token as without them, and sampled output keeps its distribution; in the default mode a round of another width may settle a near tie otherwise. `N`: that many columns more than the chain has drafts. `auto` takes as many as the round's price pays for at each depth and number of requests, none more for a mixture of experts. `off`, and any setting under `--activations exact`: the whole chain and nothing beside it. Other families refuse a nonzero `N`. |
| `--acceptance-floor TOKENS_PER_ROUND` | profile's, or off without a profile | Watchdog floor, `0..1000`. |

### Thinking and templates

| Option | Default | Meaning |
|---|---|---|
| `--chat-template FILE` | artifact template | Local Jinja template. |
| `--no-thinking` | template default | Disable thinking. |
| `--reasoning-effort none\|minimal\|low\|medium\|high\|xhigh\|max` | template default | Effort passed to the template. `none` = `--no-thinking`; other values cannot be combined with it. |
| `--thinking-budget N` | unlimited | Positive cap on model-origin thinking tokens. Cannot be combined with `--no-thinking` or `--reasoning-effort none`; other efforts combine. |

### Sampling

Omitted flags take the registered preset of the loaded architecture and prompt mode
([presets](#sampling-presets)).

| Option | Default | Meaning |
|---|---|---|
| `--greedy` | off | Exact argmax decoding (temperature 0). |
| `--temperature F` | preset | Temperature, `0..2`. |
| `--top-p F` | preset | Nucleus threshold, `0..1`. |
| `--top-k N` | preset | `0..64`; `0` selects the top-64 cap. |
| `--min-p F` | preset | Min-p threshold, `0..1`. |
| `--presence-penalty F` | preset | Presence penalty, `-2..2`. |
| `--frequency-penalty F` | preset (`0`) | Frequency penalty, `-2..2`. |
| `--seed N` | `0` | Sampling seed, any unsigned 64-bit integer. |

## Output streams

- Answer content goes to stdout.
- Startup milestones, runtime errors, reasoning and the result report go to stderr, without
  timestamps. The report has timings, throughput, GPU memory, token IDs (if requested) and
  speculation statistics. So stdout can be redirected on its own.
- On a terminal, weight loading is one transient progress line, then a compact Engine-ready summary.
- Redirected stderr has persistent progress for long loads and no carriage returns or ANSI escapes.
- Option and local prompt/message input errors are direct command diagnostics.

## Structured messages

`--messages` takes a non-empty JSON message array, or an object with `messages` and an optional
`tools` array.

```json
[
  {"role": "system", "content": "Answer concisely."},
  {"role": "user", "content": [
    {"type": "image", "image": "examples/cli/media/visual_chart.png"},
    {"type": "text", "text": "Describe the chart."}
  ]}
]
```

Roles: `system`, `developer`, `user`, `assistant`, `tool`. The selected template formats them. The
maintained Qwen templates keep system/developer messages at their input positions.

Content is a string or an ordered array of parts:

| Content type | Source field | Accepted source |
|---|---|---|
| text | `text` | string |
| image / image_url | `image` or `image_url` | local path, HTTP(S) URL, or base64 data URI |
| video / video_url | `video` or `video_url` | local path, HTTP(S) URL, or base64 data URI |

`image_url` and `video_url` may be strings or objects with a string `url`. Assistant history may
include `reasoning_content` and `tool_calls`. A tool result uses role `tool` and `tool_call_id`.

Committed text, image, video, mixed-media, thinking, long-decode and long-context inputs are in
[`examples/cli/`](../examples/cli/).

## Thinking controls

- Omitted thinking and effort options use the template's defaults. The template interprets the
  effort.
- `--greedy` selects argmax decoding independently of thinking options.
- With `--thinking-budget N`, if the model has not emitted `</think>` after N accepted tokens in
  an open new-turn Qwen thinking block, Engine appends
  [Qwen's canonical early-close guidance](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md)
  and `</think>` to the same resident sequence without sampling. The guidance goes to the
  reasoning stream. Generation then continues from the updated context.
- A natural thinking close, stop condition, cancellation, or total output/context limit at the
  boundary takes priority and suppresses the insertion.
- `--max-new` must leave room for the full tokenizer-derived control suffix plus one post-close
  model token whenever the output capacity extends beyond the budget. An undersized request is
  rejected, not truncated.
- Inserted guidance appears on stderr as reasoning. `--print-token-ids` includes the inserted IDs.
  `--raw-output` keeps the raw control representation.

Example: at most 512 model-origin thinking tokens, with room for the suffix and the answer:

```bash
./build/apps/ninferno models/qwen3_8_27b_nvfp4.ninferno \
  --prompt "Explain speculative decoding, then give a concise conclusion." \
  --max-context 4096 --max-new 1024 --thinking-budget 512 \
  --kv-dtype fp8 --spec mtp --draft-tokens 3 --lm-head-draft
```

Override the template:

```bash
./build/apps/ninferno models/qwen3_8_27b_nvfp4.ninferno \
  --chat-template tools/chat_templates/qwen3_8.jinja --prompt "Hello"
```

## Activation precision

| Mode | Behavior |
|---|---|
| `exact` | 16-bit activations on every quantized linear: BF16, or, for the GGUF block formats the ring kernel reads, integers with one scale per 256 values. The answer does not depend on how the prompt is cut, on the other requests or on speculation. On Qwen models the Gated DeltaNet layers also prefill token by token, as decode runs them; the extra time grows linearly with the prompt: about 1.3 to 2 ms per such layer per 4096 prompt tokens on an RTX 5090 (35B-A3B and 27B head counts), more on older cards. |
| `fast` (default) | Encodes activations on wide calls (prefill, batched verify): 4 bits for the prefill of NVFP4 weights and 8 for their verify; 8 bits (int8, one scale per 32 values) for 4/5/6-bit integer formats that record `AllowA8` (GGUF Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS, Q4_K, Q5_K, Q6_K and u4 with zero points). On RTX 30, 40 and 50 a prefill call of more than 64 tokens keeps 16-bit activations for most GGUF block formats: the kernel that multiplies them so is the faster one there. NVFP4 matrices whose publisher marked them for 16-bit activations (W4A16) keep 16, in prompts too, unless 8 has been measured to be worth it: the attention of Muse Glimmer 1.5 takes int8 in prompts and keeps 16 bits in the answer. The start log says which holds. |
| `int8` | Eight bits: every quantized linear may take int8 activations (one scale per 32 values) where its route has one, and none takes four, whatever the artifact recorded; a head or embedding recorded BF16-only keeps BF16. This includes NVFP4 weights recorded for 4 bits with a calibrated input scale (a W4A4 checkpoint), which before ran their 4-bit route under int8 too. NVFP4 weights take int8 activations on every prefill call on every GPU but Volta (V100 multiplies NVFP4 with BF16 activations on its tiled route), including those `fast` runs at 4 bits (a W4A16 checkpoint such as nvidia/Qwen3.6-27B-NVFP4: `exact` 16, `int8` 8, `fast` 4 bits on RTX 50); on RTX 50 (FP4 tensor cores) decode keeps BF16, and so does speculative verify on the layers with native NVFP4 kernels (generic-path NVFP4 shapes, such as shared experts and shapes without a native kernel, take int8 on every call of 17 tokens or more, a wide verify included), while GPUs without FP4 tensor cores use int8 there too. Qwen models only; other families refuse it at startup. |

`fast` also uses int8 activations (one scale per 32 values) in decode and verify calls for the
routed experts of a mixture-of-experts model: the gate/up bank of every format of 2 to 8 bits but the
one-bit and ternary ones, FP8 and, on RTX 50, NVFP4; on Volta the down bank as well. A call of more
than eight tokens keeps 16-bit activations where each expert gets more than two and a half of its
tokens on average (four in Q4_K, Q5_K and Q5_1, one and a quarter in Q4_0). `--activations exact`
disables it.

## Startup memory profile

GPU residency is fixed when the Engine starts. The defaults give the smallest resident profile.

- No `--spec` (and no model profile): MTP/DFlash/DFlash2 weights, their state and the optimized
  proposal head are omitted.
- `--spec mtp`, `--spec dflash` and `--spec dflash2` (Qwen3.8-27B, Qwen4-35B-A3B) load only the
  selected backend.
- A backend used with the full proposal head omits the optimized proposal head.
- Vision is off by default: its weights and Vision-specific workspace extent are omitted.
  `--vision` loads the weights, expands the one Program workspace for Vision encode/handoff, and
  enables image/video input.
- The one-request CLI uses root-only context mode. It reserves no extra Device checkpoint
  StateImage and captures no continuation that no later request could use.

The complete `.ninferno` inventory is still validated. This is not lazy loading: an Engine started
without Vision rejects media and cannot enable Vision later. DFlash/DFlash2 and Vision may be
enabled together. The speculative backends apply to text decode after multimodal prefill; they do
not speed up Vision encode.

## Speculative decoding

Speculation follows `--spec` (see the options table). One backend per Engine.

- MTP: up to the model's own depth (five for Qwen3.5, seven for Nemotron-H, 15 for the Gemma 4
  assistant).
- DFlash (Qwen, and dense and MoE decoders such as gpt-oss with a paired drafter) and DFlash2
  (Qwen3.8-27B, Qwen4-35B-A3B, Muse Glimmer 1.5, Inkling 2 Mini): one to fifteen, or fewer where
  the drafter's block is narrower (gpt-oss's and Inkling 2's hold eight). Seven forms block length
  eight;
  fifteen gives the maximum block length sixteen.
- `--lm-head-draft` needs a selected backend.
- Qwen4-35B-A3B: its MTP block is part of the model, so MTP needs no separate download. The
  DFlash2 drafter (nxtlvltech/DBlaze-FT-Qwen4-35B-A3B, `--with-drafters` for a GGUF) is faster than
  MTP on tool calls (`--spec dflash2`), but on prose it loses 10 %, so the default `--spec auto`
  takes it only where memory is short. `auto` runs MTP with the ranked draft
  head, at depth 3 on unsloth's files of 2026-12-07 and depth 2 on the earlier ones
  ([#1438](https://github.com/Brontir/NInferno/issues/1438)).
- DFlash2 needs an artifact with the companion weights; without them, selecting it reports a
  missing DFlash2 component. `groupwise-int` and `nvfp4` artifacts use the same Engine route,
  including CUDA Graph, concurrent requests, sampling penalties and prefix reuse.
- Vision, MTP and DFlash follow the same rule: weights are required only when the component is
  enabled at startup.

```bash
# MTP, 35B-A3B
./build/apps/ninferno models/qwen3_6_35b_a3b.ninferno \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 --max-new 512 --kv-dtype fp8 \
  --spec mtp --draft-tokens 3 --lm-head-draft

# DFlash, 35B-A3B
./build/apps/ninferno models/qwen3_6_35b_a3b.ninferno \
  --prompt "Write a short explanation of speculative decoding." \
  --max-context 16384 --max-new 512 --kv-dtype fp8 \
  --spec dflash --draft-tokens 7 --lm-head-draft
```

### Choosing the backend and draft count

A greedy C=1 sweep over 40 prompts measured every backend and draft count, all with
`--lm-head-draft`. The prompts: 8 each of math, code, open prose, and math and code with thinking.
Outputs at most 512 tokens, context 4,096. Fastest settings:

| Artifact | Best overall | Math | Code | Prose | Thinking |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | `--spec dflash --draft-tokens 5`: 2.04×, 8 % over MTP K=3 | DFlash K=5 | DFlash K=11 | MTP K=2 | DFlash K=5 |
| Qwen3.8-27B `nvfp4` with DFlash2 | `--spec dflash2 --draft-tokens 15`: 4.36×, 63 % over MTP K=3; K=11 within 1.3 % | DFlash2 K=13 | DFlash2 K=15 | DFlash2 K=7 | DFlash2 K=15 |
| Qwen3.8-27B `nvfp4` without DFlash2 | `--spec mtp --draft-tokens 5`: 3.13×, 17 % over MTP K=3 | MTP K=5 | MTP K=5 | MTP K=3 | MTP K=5 |

- Speed-ups are over plain greedy decode of the same prompts.
- If 35B-A3B must use MTP, K=4 is 4.8 % faster than K=3.
- Long reasoning accepts fewer drafts, so the best K gets smaller.
- Under concurrency the server bounds these depths ([serving guide](serving.md)).
- Full tables, with acceptance and tokens per round: [performance matrix](performance/README.md).
  The recorded serving results used MTP K=3 and DFlash or DFlash2 K=7; those runs keep their
  configurations.

## KV storage and context

- The Qwen3.6/3.8 models in this guide have a native context limit of 262,144 tokens. Other
  families use the model's own limit. What fits on a GPU depends on free memory, model, media
  workload, output budget and KV type.
- The artifact describes its model configuration and weight representations. `--kv-dtype` chooses
  runtime KV storage independently.
- `--kv-dtype auto` takes the [configuration choice](maintainer/configuration-choice.md) on a GPU
  generation with lab constants (Ada: KV and activations; RTX 50: the KV codec), and the model
  family's choice elsewhere:
  - `int8` for Qwen 3.5/3.6/3.8;
  - `fp8` for the dense decoders (gpt-oss, Llama, Mistral, Granite, Muse Glimmer, ...) on GPUs that
    convert FP8 in hardware (`sm_89` and up: Ada, Hopper, Blackwell); `bf16` below that;
  - `fp8` for Gemma 4 on `sm_80` and up (on RTX 30 under `fast` only; `exact` keeps `bf16` there), `bf16`
    below that;
  - `bf16` for Nemotron-H.
- The configuration choice weighs a mix of 20 short requests (2,048-token prompts) and 6 long ones
  (a prompt of the context asked less the 512-token answer, at most 24K tokens); at a
  `--max-context` of 2,560 tokens or less that long prompt is not longer than the short one, and the
  choice prices the short request alone. Where its speed estimate cannot tell two codecs apart
  (within the estimate's resolution, about 2 %) it keeps the more accurate one. On Ada and RTX 50 it
  can therefore keep BF16 where a narrower KV decodes faster on long prompts (Qwen3-8B, Qwen3.5-9B).
  On an RTX 4070 Ti, Qwen3.5-9B Q4_K_M with `int8` KV (and an f16 state) against the BF16 that
  `auto` keeps: prefill +3.8 %, decode +3.3 % (six prompts of about 24K tokens, 512 tokens out, the
  two builds alternated A B B A, mean of each side's two runs)
  ([#1296](https://github.com/Brontir/NInferno/issues/1296)). For mostly long-context work pass the
  narrower codec yourself: `--kv-dtype int8` for Qwen 3.5/3.6/3.8, `--kv-dtype fp8` for the dense
  decoders and Gemma 4. The `choice |` line names what `auto` took and why.
- Gemma 4 takes `bf16` or `fp8`. With `fp8`, the full-attention layers' page pool holds one-byte codes
  (E4M3; int8 on `sm_75` to `sm_88`, below)
  with an FP32 scale per position and KV head (any head size). The sliding-window rings follow the
  KV cache: FP8 under `fp8` (`--sliding-kv-dtype bf16` keeps them BF16).
- On `sm_75` to `sm_88` (Turing, Ampere), which have no FP8 conversion in hardware, `fp8` stores the
  Gemma 4 and dense decoders' rows as int8 codes in the same layout (one byte per value and an FP32
  scale per row; reports name it `int8-row256`). It halves their KV bytes, so a longer context or
  more slots fit. Gemma 4 takes them by default on RTX 20 and 30 under `fast`: the attention multiplies
  the codes as they lie, three times (RTX 20: six) as fast as over `bf16` for a long prompt and up to
  2.6 times for an answer. Elsewhere the speed
  depends on the card: on an RTX 3090, gpt-oss-20b decodes 6-16 % faster at 32K-88K and prefills 1-2 %
  slower. So `auto`
  keeps `bf16` for those: choose `fp8` for the memory. The Qwen models' `fp8` pool keeps E4M3
  codes on every GPU (converted in software below `sm_89`).
- Accuracy of `fp8` on the full layers alone against BF16 keys and values, on chat answers: top-1
  agreement 0.98-0.99, ΔNLL within 0.004 (Gemma 4 12B QAT, and 26B-A4B with BF16 activations). With
  the rings in FP8 too, the default, NLL stays within noise and top-1 agreement is 75-97 % on
  Gemma 4 26B-A4B and 31B ([serving reference](reference/serving.md#fp8-keys-and-values)); 12B
  Q4_K_M answers agree at about 0.95 (#543). Under the default
  `--activations fast` the gap is larger on models whose prefill runs 4-bit activations (NVFP4,
  W4A4; Gemma 4 26B-A4B top-1 0.94), because that profile amplifies small cache changes. For
  maximum accuracy use `--activations exact`.
- The prepared prompt must fit `--max-context`. Generation stops at the remaining context capacity.
- `--kv-capacity N` sets the shared physical Main Text KV pool independently, rounded up to the
  64-token page size. The one-request CLI normally omits it so it follows `--max-context`; the
  distinction matters mainly for a concurrent Engine or server.
- `--kv-capacity auto` loads the weights, measures the remaining GPU memory once, and takes the
  first rung of the declared plan ladder that fits (the pool steps down from every request's full
  context by about 4.2 % a step; with an automatic context the context then steps the same way
  down to 8,192 tokens; a prefill chunk narrower than 1024 is a survival rung, served with a
  warning (the one-request CLI keeps no cached states); the rungs come
  from the model, the options and the planner's bytes for the whole enabled runtime layout:
  selected speculative backend, fixed sequence state, unified workspace and CUDA Graph allowance).
  Beside a rung it keeps 32 MiB for the CUDA driver's own allocations (streams, events) and what the
  kernels take: 64 MiB for their code and the card's stack (21 MiB on an RTX 3060, 128 on an RTX
  5090); under WDDM (native Windows and WSL 2),
  where Windows shares the card and pages it out to Host memory when full, a class reserve of a
  32nd of it, at most 1 GiB (an eighth, at most 4 GiB, on a card that also drives the display). On
  GPUs that share memory with the host (GB10, Jetson) the reserve is an eighth, at least 4 GiB, and
  the Host tiers are off. Only a survival rung or a plan that fits nothing else gives it up. The
  same model, options and card type give the same ladder
  ([plan levels](maintainer/deterministic-decisions.md#plan-levels)); the pool is not probed or
  resized at request time. `ninferno-serve --plan` prints the ladder.

### Workspace

At startup NInferno reserves model weights, persistent sequence state, one phase-reused Program
workspace, and a separate CUDA Graph driver allowance.

- With Vision, the workspace has a general execution prefix and a fixed item-output handoff region.
  Vision encode may reuse the full backing before producing output. Text/MTP/decode work stays in
  the general prefix while the handoff is live. Capacity is the maximum legal simultaneous extent,
  not the sum of Text, Vision scratch and Vision output.
- Text prefill uses `min(--prefill-chunk, --max-context)`. Vision keeps a 32,768-token aggregate
  prompt budget but plans Device execution for the registered 16,384-token maximum single item.
- Requests do no project-owned device allocation or growth.
- Context-cache capacity controls are absent from this one-request interface. The persistent
  Engine and server routes own cross-request reuse and optional Host backing.
- All allocations are released when the Engine is destroyed.

## Sampling presets

Used when a sampling flag is omitted. Frequency penalty is `0` in every preset. Task-specific
profiles (such as Qwen's precise-coding profile) use explicit overrides.

| Model | Prompt mode | Temperature | Top-p | Top-k | Min-p | Presence penalty |
|---|---|---:|---:|---:|---:|---:|
| Qwen3.6-27B | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.6-27B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.8-27B | thinking | `1.0` | `0.95` | `20` | `0` | `0` |
| Qwen3.8-27B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | thinking | `1.0` | `0.95` | `20` | `0` | `1.5` |
| Qwen3.6-35B-A3B | non-thinking | `0.7` | `0.80` | `20` | `0` | `1.5` |

Other families take the checkpoint's `generation_config.json` (temperature, top-p, top-k), the same
in both prompt modes with no presence penalty, and transformers' defaults (temperature 1, top-p 1,
top-k 50) where it names none.

## CUDA synchronization

`--cuda-sync` selects the CUDA device synchronization schedule at startup, for the CLI, the HTTP
server, `ninferno-perplexity`, `ninferno spec-tune` and the `ninferno-gemma4` lab tool
(`EngineOptions::pacing.cuda_sync`).

| Value | Behavior |
|---|---|
| `spin` (default) | Lowest synchronization latency; uses CPU while waiting for the GPU. |
| `blocking` | The waiting thread sleeps. The decode cost depends on the host. |
| `yield` | Yields the CPU while waiting. |
| `auto` | CUDA's scheduling heuristic, not an automatic performance benchmark. |

```bash
./build/apps/ninferno models/qwen3_8_27b_nvfp4.ninferno --cuda-sync blocking --prompt "Hello"
```

The Engine-ready log reports the mode. An unrecognized value, or a failure to apply the schedule,
fails startup. The setting controls device scheduling (including stream
synchronization); it does not override individual CUDA event creation flags.

## Decode round pacing

A container's CPU quota (CFS bandwidth limit) is shared by every thread of the cgroup, including
builds and other programs. Once it is used up, every thread that needs CPU stops for the rest of the
100 ms period, whatever its `nice` priority. A decode that waits for each step before submitting
the next loses the whole stall every time.

Engines with CUDA Graphs pace their decode rounds (rows without constrained decoding):

- **Run-ahead.** A round runs one step, or 16 when the process's CPU bandwidth quota is below
  min(4, logical cores) CPUs, feeding each step's sampled tokens to the next on the GPU, so the GPU
  keeps working while the host is stopped. The quota is the tightest along the process's cgroup
  and its parents (cgroup `cpu.max`, or `cpu.cfs_quota_us` / `cpu.cfs_period_us` under cgroup v1,
  read once at startup; none on Windows). Four CPUs cover the threads the engine keeps busy while
  decoding, and a quota at or above the logical cores can never run out.
  `--decode-steps N` replaces that default. The count is never chosen from timings: it
  decides which requests share each step's batch. The startup log reports it on the
  `engine ready` line (`decode N step(s) per round`, then `CPU quota ... CPUs` when there is one).
  - Nothing measures the host. On a contended host the rule does not see (other processes use the
    CPU without a quota, or a quota of 4 CPUs or more that a busy cgroup still runs out of), or
    where 16 steps do not hide the stall, set `--decode-steps N`: about 100 ms divided by
    the step time, at most 32. Both thresholds await calibration on lab containers.
  - Tokens reach the stream in groups of that size. A request that stops mid-round has its
    remaining steps discarded.
  - Applies to Gemma 4 and dense-decoder models. Models with recurrent state (Qwen 3.5/3.6,
    Nemotron-H) and speculative engines (MTP, DFlash) run one step (one verify) per round.
- **Wait mode.** A quiet host spins on the end of each round. The wait follows timings, but it
  cannot change a round's output or the next round's batch.
  - **Every core busy.** Other programs that use every core also take turns on the core of the
    thread that spins, and the next round waits for it. Linux says how long the thread was ready
    without a core: above 2 % of a quarter of a second it sleeps until the GPU is done (a
    blocking-sync CUDA event), in every model and for prompts too. It spins again after two seconds
    below 0.2 %. This is not done under a CPU quota, on Windows, or with a `--decode-wait` or
    `--cuda-sync` other than the default.
  - **Rounds that lag for another reason.** When rounds lag (wall time exceeds GPU time by more than
    2 ms, twice within a second), until five seconds after the last lag, the host waits by spinning,
    or by blocking where that decodes faster. It tries both for a second each (at least 8 rounds, at
    most 3 seconds). It spins first when the first lag begins, and tries the kept wait first
    afterwards.
  - It blocks for the next 30 seconds only if it ran at least 3 % more steps per second while
    blocking (a speculative round counts as one step, however many drafts are accepted).
  - It tries again at once if the kept wait's rate halves or grows by half (the load changed).
    The choice holds while the lag pauses and returns.
  - Blocking spends almost none of the quota and usually wins. Under a load heavy enough that the
    quota runs out early in every period, a blocked host can wake too late for any of it, and
    spinning does better.

A request that arrives during a run-ahead round starts after it, so its time to first token can grow
by up to one round. Greedy outputs do not depend on the step
count at concurrency 1. With several requests, they stay identical only where the kernels give the
same result at every batch size: a run-ahead round keeps its batch for all its steps, while one step
per round admits and retires requests between steps.

| Option | Values | Default | Meaning |
|---|---|---|---|
| `--decode-steps` | `auto`, or integer `1..32` | `auto`: 16 under a CPU quota below min(4, cores) CPUs, else 1 | `N` runs N steps in every round that can; `1` disables run-ahead. An engine that cannot run ahead says so once at startup and runs one step per round. |
| `--decode-wait` | `auto`, `spin`, `block` | `auto` | `auto` chooses as above. `spin` never blocks (the CUDA synchronization schedule alone). `block` blocks in every round. |

Both are `ninferno` and `ninferno-serve` options (`EngineOptions::pacing`); other values are
refused. `ninferno spec-tune` waits as a quiet host does (`--decode-wait spin`) unless its own
`--decode-wait` says otherwise, and records the wait in its settings (`--load --resume` takes only
cells measured with the same wait).

## Measuring speculation profiles (maintainers)

`ninferno spec-tune <model.ninferno>` measures which speculation configuration decodes fastest on
this GPU over the built-in corpus and writes a profile; `ninferno spec-reselect <profile.json>`
selects again over a saved tune's measurements with this build's rules, without measuring. Both
take `--key value` pairs and refuse unknown keys. The full rules are in `apps/cli/spec_tune.cpp`.
The corpus is 32 requests of the kinds people send (code, mathematics, prose, thinking), 256 tokens
an answer. Half of each kind is asked greedily, half with the model's own sampling. Plain decode
writes 64 tokens of an answer: it yields a token a step whatever the text is.

When the driver reports a thermal slowdown, `spec-tune` retries the affected request after a rest
and a warm-up. This includes `ninferno-gemma4`. With `--load` it retries the affected pass, warming
up with two prompts per lane. Each measurement gets up to four attempts. All measurements share
five minutes of rest, excluded from `--budget-seconds`. If either limit prevents another retry,
the command exits with an error before choosing or publishing a profile. Any previous profile and
`--publish` file stay in place. With `--load --out FILE`, completed cells are checkpointed as usual.
Use `--resume FILE` with the same settings after the board cools. Drivers without thermal reporting
continue to run the tune without retries.

Older tune files whose settings record a positive count of requests slowed by heat are
refused when loading, reselecting or importing a measured pair. Rerun the tune to replace them.
Published entries that have already lost those settings cannot be checked this way.

| Option | Default | Meaning |
|---|---|---|
| `--configs LIST` | every configuration the artifact supports | Comma-separated labels to measure (`mtp:3,dflash:5,...`). |
| `--budget-seconds S` | `900` | Stop starting new configurations after `S` seconds. |
| `--repeat R` | `1` | Corpus passes per configuration. |
| `--kv-dtype`, `--max-context N`, `--prefill-chunk N` | `bf16`, `4096`, `1024` | The engine settings measured with. |
| `--corpus FILE` | built in | Prompt corpus (`src/spec/data/spec_corpus.json` shows its form; `"greedy": false` asks a prompt with the model's own sampling). |
| `--decode-wait auto\|spin\|block` | `spin` | How the tune's engines wait for their rounds ([decode round pacing](#decode-round-pacing)). |
| `--cuda-sync MODE`, `--route-table FILE`, `--route-dir DIR`, `--drafter-registry FILE` | `spin`, the shipped tables, the compiled-in registry | The CUDA synchronization schedule, the route tables the tune's engines run (a lab tunes against tables under test) and the drafter registry; recorded in the settings when given, the files by content (one that cannot be read is refused). |
| `--weight-walk auto\|on\|off`, `--start-timing on\|off\|retune` | `auto`, `on` | As a server takes them ([route selection](maintainer/environment.md#route-tables-and-lab-tuners)): the tune's engines start as a server does, with the companion of the rounds and the first start's timing. Recorded in the settings when given. |
| `--device N\|pci:BUSID\|GPU-UUID` | `0` | The GPU, as `ninferno` takes it: N counts GPUs in PCI bus order. |
| `--out PROFILE` | `<model>.ninferno.spec_profile.json` | Where the profile goes. Serving reads it only when named: `ninferno-serve ... --spec-profile PROFILE` (likewise `ninferno` and the Gemma 4 app); a named tune that does not serve (unreadable, or another artifact, GPU class or drafters) refuses start-up. |
| `--profile PROFILE` | `<model>.ninferno.spec_profile.json` | With `--load`: the tune whose choices the load bounds are measured for. |
| `--publish FILE --applies-to REPO,... --measured-on TEXT [--gpu-class CLASS] [--requires LIST]` | none | Also write a registry entry (`tools/spec/registry_add.py` adds it). |
| `--load C,...` | none | Measure the bound per concurrency instead (`2..8`, default set `2,4,8`), with `--load-depths`, `--temperature` (default `0`), `--top-p`, `--thinking on\|off\|corpus` (default `off`), `--tolerance` (default `0`: the fastest bound per load), `--passes` (default `2`: timed corpus passes a cell pools; a load whose fastest bound leads by no more than their spread is reported as unclear), `--min-gain`, `--max-tokens`, `--draft-width` and `--resume FILE`. The table's depth never rises with load: choices that do are replaced by the non-increasing ones with the least summed loss, and the tune says so. At an unclear load a bound within the passes' spread of the fastest costs nothing, so the table keeps the depth of the load before rather than step down on noise; among equal losses the table with the fewest depth changes wins. |

`spec-reselect` needs `--publish`, `--gpu-class`, `--gpu`, `--applies-to` and `--measured-on`, and
takes `--engine MODEL_TYPE` and `--out PROFILE`.

## Replaying a start's routes on a CPU (maintainers)

`ninferno-serve replay-routes --board BOARD --log FILE` asks a start's route lines again on a CPU,
against a board's class built from its row of the facts table (no GPU is read), and prints the lines
that moved (#612 step 10). `FILE` is a start's request log (`--request-log-jsonl`); its last
`server_start` record supplies the route lines (`decision.routes`) and the start's canonical text
(the route policy, the build, the facts and the taint). `BOARD` is a PCI id (`0x2B85`) or a row name
(`rtx5090`). The binary must be a build of the same set as the start's (every build key but the
version, the commit and the runtime).

| exit | meaning |
|---|---|
| `0` | no route line moved: the registry row gives the start's routes |
| `1` | some lines moved: each is printed with the start's and the replay's value |
| `2` | a usage or input error, or a refusal: a start whose selection a maintainer overrode (taint `maintainer`, `user_tune_cache`), a start of another build, a start on another PCI id than `BOARD`, a start whose options record no route policy (before #614 F1) |

Other taints (`foreign_route_table`: the nearest board's table where the board has none,
`borrowed_routes`, `clocks`, `carried_context_cost`, the speculation ones) belong to the release
selection, which the replay's own lookup repeats: they are printed as notes and the start is
replayed. The start's `sources.route_table` lines are printed too: a binary with other route tables
reports their change as moved lines.
