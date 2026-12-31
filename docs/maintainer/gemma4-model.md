# Gemma 4 model reference

This reference describes the Gemma 4 text mathematics implemented by NInferno's Gemma 4 family: the
26B-A4B MoE and 31B Dense targets, Google's MTP drafter and z-lab's DFlash drafter. The family lives
in [`src/models/gemma4/`](../../src/models/gemma4/) beside Qwen3.5 and runs through
`ninferno-gemma4`; it is not registered with the Engine and has no frontend or serving route.

[Qwen3.5 model](qwen3_5-model.md) describes the neighbouring family;
[artifact container](artifact-container.md) defines stored objects and bindings;
[Op development](op-development.md) owns numerical qualification.

## A family, not a variant

Gemma 4 differs from Qwen3.5 at every point of the layer schedule: sandwich norms around both
blocks, two attention geometries in one model, K reused as V on the full layers, a dense MLP beside
the expert bank, a per-layer output scalar, a soft-capped tied head, and no recurrent state. The
family therefore owns its config interpretation, binding, prepared parameters, KV pools and
execution explicitly, and shares only Ops, the artifact reader and core types. There is no family
base class and no shared model graph.

## Source units

| Unit | Responsibility |
|---|---|
| `config.h`, `config.cpp` | `Config`, `DrafterConfig`, `DFlashConfig`: the converter's text configs, validated |
| `weights.h` | Prepared parameters: every projection as its Op consumes it (`Projection`), norms as device vectors |
| `model.h` | Immutable `Model`, `Drafter`, `DFlashDrafter`; `ActivationProfile` |
| `load.h`, `load*.cpp` | One loading skeleton (`open_text_component`, `Demands`, `Prepare`, `ArtifactBacking`) and one loader per model |
| `target.h`, `target.cu` | The target forward: KV pools, every layer over T columns, soft-capped and uncapped heads, workspace sizing |
| `mtp_round.h`, `mtp_round.cu` | The draft phase of a round with the MTP drafter |
| `dflash_round.h`, `dflash_round.cu` | The draft phase of a round with the DFlash drafter, its context cache and prefill hook |
| `speculation.h`, `speculation.cu` | Greedy speculative decoding: draft, verify, accept, one CUDA graph for its draft depth |
| `session.h`, `session.cu` | `Session`: chunked prefill, teacher-forced scoring, graph-captured decode, the public speculation entry |
| `gemma4.h` | The applications' single include |

Each loader follows the same skeleton: read the text component's config and check its pairing,
declare every parameter demand while the Binder is alive (a Use's policy and activation divisor
cannot be read after `finish()`), materialize, then prepare. Rows of one parent become one packed
projection only when they cover the parent completely, because the NVFP4 native Weight addresses
whole parents.

## Configuration

[`config.cpp`](../../src/models/gemma4/config.cpp) defines the exact fields. The target requires
`model_type = gemma4_text`, a tied head, one `layer_types` entry per layer with a full-attention
last layer, and sliding layers that rotate every pair. Per-kind `attention_geometry` and
`rope_parameters` give each kind its own head dimension, KV heads, theta and rotary pairs.

| Quantity | 26B-A4B | 31B |
|---|---:|---:|
| Hidden width H | 2816 | 5376 |
| Layers (full at every sixth, from 5) | 30 | 60 |
| Query heads | 16 | 32 |
| Sliding: KV heads × D, theta, rotated pairs | 8 × 256, 1e4, 128 | 16 × 256, 1e4, 128 |
| Full: KV heads × D, theta, rotated pairs | 2 × 512, 1e6, 64 | 4 × 512, 1e6, 64 |
| Sliding window | 1024 | 1024 |
| Dense GeGLU width | 2112 | 21504 |
| Experts / per token / width | 128 / 8 / 704 | — |
| Vocabulary, soft cap | 262144, 30 | 262144, 30 |

Both use `attention_k_eq_v` and `attention_scale = 1`. The drafters' configs are checked against
the target they are loaded for; each check is a pairing the attention or head call would otherwise
get wrong in silence:

- MTP (`gemma4_assistant`): backbone width, vocabulary, sliding window and both attention
  geometries equal the target's; the query heads are the drafter's own (E4B's has 4 over the 2 KV
  heads its target reads with 8). Every drafter has 4 layers, of width 1024, for E2B and E4B 256;
  an optional `head_rows` shortlist restricts its head, with `text/head_token_ids` naming each
  row's token. The checkpoints of E2B and E4B carry an index of clusters over the head's rows
  (`masked_embedding`), by which a phone scores 4,096 of them: it is left out here, a GPU reads
  the head's shortlist in one matrix product.
- DFlash (`gemma4_dflash`): width, vocabulary and `num_target_layers` equal the target's, and every
  tapped layer lies inside it. Five D128 grouped-query layers, block 16, sliding window 2048.

## Layer mathematics

`norm(x, w) = w * x / sqrt(mean(x^2) + eps)`; `v_norm(x)` is the same without a weight. Every
target layer computes, per token column:

```text
h = norm(x, input_norm)
q, k, v = query(h), key(h), value(h)          # full layers under k_eq_v: v = k, before any norm
q = rope(norm(q, query_norm)); k = rope(norm(k, key_norm)); v = v_norm(v)
x = x + norm(output(attention(q, k, v)), post_attention_norm)

d = down(gelu_tanh(gate(f)) * up(f)),  f = norm(x, pre_ffn_norm)
MoE: d = norm(d, post_mlp_norm) + norm(experts(router(x), norm(x, pre_moe_norm)), post_moe_norm)
x = (x + norm(d, post_ffn_norm)) * output_scale
```

Sliding layers attend over the last `sliding_window` positions with RoPE over the whole head.
Full layers use proportional RoPE: 64 of 256 pairs rotate, with the frequency ladder still taken
over D = 512. The attention scale is folded into `query_norm`. The router reads the residual stream
after the attention update; the expert contract is in
[`gemma4_moe.h`](../../include/ninferno/ops/gemma4_moe.h).

The embedding table is stored pre-scaled by `sqrt(H)` by the official NVFP4 recipes, whose head, tied
to the same source, is its own Q6 matrix. `gemma4_published` keeps one unscaled matrix for both and
the rows are scaled as they are read (`embedding_scale_at_run_time`, decision 365). Logits are `softcap * tanh(z / softcap)`. The cap is monotonic, so
callers that only take an argmax (verify, greedy acceptance) use the uncapped head.

## KV pools

The target keeps `[D, capacity, kv_heads]` K and V planes per layer, in BF16 or one-byte rows, in two pools:

- a sliding layer keeps a ring of `window + 64` slots, 17 pages of 64 rows read through a block
  table (the session target: `window + 65` slots in one plane): the first query of a call reaches
  `window - 1` keys back, so the ring holds every key any query of a call of up to 65 columns can
  see. The pages come out of one pool for all the state images (`StateImageStore`), and an image has
  those of its positions, up to 17: a checkpoint of 300 tokens keeps five. On a tight card the pool
  has fewer than 17 for each request (the plan ladder's rings axis, DECISIONS 294); requests then
  take pages as they grow, and leave their lane when there are none, as under a short KV pool. A
  call that runs over a capture of the prompt leaves up to 255 columns past it; three pages beside
  the pool, lent to one lane at a time, hold them. A wider prefill call writes its keys and values into the
  workspace, one place for all lanes and layers; the attention reads them there and the window
  before them in the ring, and `gemma4_kv_copy` then takes the call's last rows into the ring. A
  model whose layers read another layer's keys (E2B, E4B) keeps `window + prefill_chunk` slots
  instead, for a reader would miss the rows of the call its source no longer holds;
- a full layer keeps a plane of `max_context` slots.

Three kernels read them. A decode or verify call (up to 16 tokens) and a prompt's call have their
own; with one-byte rows on `sm_80` and up a prompt under `fast` takes a third, which works on the
stored codes: E4M3 from `sm_89` on (`gemma4/prompt.cuh`, DECISIONS 139), int8 on RTX 30
(`gemma4/prompt_int8.cuh`, DECISIONS 144), where the keys are stored in the Walsh-Hadamard basis. It
rounds the attention weights to a byte, so the exact profile keeps the second. Each of the prompt
kernels gives a token the same bits wherever the prompt is cut, for a call of one token as for one
of thousands (DECISIONS 155). On RTX 30 a decode or verify call over int8 rows runs on the third
too, its keys cut into splits and their sums joined as in the first.

A prompt's call reads few of its outputs: the last token's, and those before the captures it runs
over. Behind the attention of the last layer with keys and values of its own the call therefore goes
on with those tokens alone (`KvBindings::outputs`, DECISIONS 277), one of them or a batch of
one-token rows. On E2B and E4B that leaves out 20 of 35 and 18 of 42 layers, on the others the last
feed-forward.

Under `k_eq_v` the full layers still store both planes: V is the unweighted, unrotated norm of the
same projection. The MTP drafter owns no keys or values; it attends over the target's last sliding
and last full layer caches. The DFlash drafter owns one cache per drafter layer (rings for its
sliding layers). A `Session` owns every pool and one workspace sized for the target's chunk plus the
DFlash drafter's share.

## Fused operations

Norms are folded into the launches around them so that the decode step is not a chain of small
norm kernels:

- `gemma4_qkv_prepare` applies the Q/K norms, RoPE and `v_norm` in one launch and writes K and V
  straight into the layer's cache slots.
- `gemma4_residual_norm` performs a residual update and emits the normalized inputs of whatever reads
  the updated stream: after attention, the feed-forward (and expert) inputs; after the
  feed-forward, the next layer's `input_norm` (or `final_norm`). Outputs are normalized from the
  stored BF16 residual, so the fusion changes no rounding the unfused schedule had.
- The expert bank runs on a side stream, a parallel branch of the captured graph, beside the dense
  MLP. Its output and workspace are carved before the fork, so the branches share no arena bytes.

Their contracts and FP64 oracles are in [`gemma4_fused.h`](../../include/ninferno/ops/gemma4_fused.h).
Decode is one captured CUDA graph per step whose token and position live on the device.

## Activation profiles and the verify rule

| Profile | CLI | Dense projections | 26B-A4B expert bank, calls of more than 16 tokens |
|---|---|---|---|
| `Artifact` | none | Each Use's recorded policy (W4A4 where the NVFP4 checkpoint was calibrated for it) | W4A4, each expert's input encoded against its checkpoint divisor |
| `A16` | `--a16` | BF16 activations | W4A4, as `Artifact`: on 26B-A4B this profile is mixed |
| `A16Full` | `--a16-full` | BF16 activations | W4A16: BF16 activations against the decoded NVFP4 weights |

On 31B, which has no expert bank, `A16Full` equals `A16`. The expert bank's decode (T = 1) and
small-T (T ≤ 16) routes keep BF16 activations under every profile. `Layer::moe_activations`
carries the choice to `ops::gemma4_moe`. Under all three profiles a token's prefill bytes do not
depend on the chunk it shares for calls of 17 tokens or more. The Op and linear token-invariance
tests check both expert tiers and the A16 dense shapes.

**A speculative verify pass runs every projection and the head under the policy plain decode
runs, capped at A8 (`ops::verify_linear_policy`).** It must compute what k+1 single-token decode
steps would. Plain decode never takes a W4A4 route, but from eight columns the 26B's packed Q/K/V
projection would, and the round would accept drafts against a coarser model than the one decode
runs. The draft depth is bounded so that the verify width stays on routes plain decode also runs,
the expert bank's small-T route included: at most 15 MTP drafts, and at most
`min(block_size, 16) - 1` DFlash drafts. The profile still reaches speculation through the prompt's
prefill, which writes the context that verify attends over and that DFlash reads.

The measured best draft configuration per model and GPU is the model's profile in the
[drafter registry](../../src/spec/data/drafter_registry.json), which `--spec auto` runs. The executable defaults
(`--draft 4` for MTP, `block_size - 1` for DFlash) are not those recommendations.

Speculation is greedy: a round accepts the longest drafted prefix the target's argmax agrees with.
The verify pass runs the projections under the verify policy (`Activations::Verify`). Whether its
stream equals plain greedy decode depends on the profile:

- **exact (`--a16-full`)** is invariant: decode and verify run the same A16 routes, and speculation
  reproduces plain decode byte for byte (Gemma 4 31B UD-IQ3_XXS + MTP Q8_0, K = 4/6, four chat
  prompts, 256/256 tokens each).
- **fast (the artifact's recorded policies)** guarantees quality and run-to-run determinism, not
  spec = plain. Plain decode takes the int8 R8 route at T = 1; verify takes R8 where it is not
  slower (`r8_verify_widest`: Q8 to eight tokens, the formats `r8_verify_takes` names to four),
  ggml's dp4a vector kernel at two to four tokens for the K-quants, and the register MMA above, so
  the greedy stream may leave plain decode at a near-tie in the tail. Until 27.10 verify ran
  everything at A16: on Gemma 4 12B Q4_K_M + MTP (RTX 5070 Ti, hard50) a round of one draft cost
  1.16 decode steps, now 1.10 (mtp:2 1.29 -> 1.23; deeper drafts, verifying on the register MMA
  either way, unchanged). An earlier trial that forced R8 at every verify width cost 27-63 % of
  speculative throughput (R8's dp4a work grows with T); the width rule keeps R8 where it is not.

### The published NVFP4 scheme

RedHatAI's NVFP4 files mark every matrix of the text model, attention included, for 4-bit activations, and on RTX 50 boards a prompt runs them so. On 1,787 tokens of the 12B's own answers (RTX 5090) such a prompt lies at a KL divergence of 0.11 from the 16-bit one and puts another token first at one place in ten. That is the file's scheme, not an error of the kernels:

- *A matrix at a time.* `tools/bench/nvfp4_reference.py matrices` recomputes q, o_proj and the MLP of the 48 layers over the engine's own inputs by the scheme in plain FP32 (FP4 values in groups of 16, a group's scale rounded to FP8, one global scale a matrix). The engine's outputs lie 0.002 from it, which is the rounding to BF16 its 16-bit path shows as well. Four bits themselves cost 0.047 (q), 0.059 (o_proj) and 0.067 (MLP). The keys and values are not dumped, so only the next check covers them.
- *The whole model.* `nvfp4_reference.py model` runs transformers' code over the same scheme. Four bits from sixteen: 0.111 here, 0.140 in the reference, 0.131 in the reference with its outputs rounded to BF16 (standard errors 0.007 to 0.012: one text, heavy tails). Sixteen bits here from the reference's: 0.0017.
- *Two correct 4-bit runs differ as much as four bits cost*: the engine from the reference by 0.17, the reference from itself by 0.146 once its outputs are rounded to BF16.

Over 84,159 tokens of such answers a prompt with eight bits in every matrix lies at 0.0075 for 0.130 with four, and takes 4 to 4.8 times as long (a lab build). The script's header says how to repeat both checks.

## MTP drafter

A round from the pending token at position P takes k single-token steps. Step i reads
`[target_embedding(token_i); carried]`, where `carried` is the target's final-normed state behind the
pending token for the first step and the drafter's post-projected state afterwards:

```text
x = pre_projection([embedding; carried])       # 2 * backbone -> H
x = layers(x)                                   # query-only; K/V from the target's caches at P
h = norm(x, final_norm)
token_(i+1) = draft_choices(head(h))            # mapped through head_token_ids when shortlisted
carried = post_projection(h)                    # H -> backbone
```

The drafter's layers follow the target's sandwich schedule without an expert branch. The prefill
writes the first carried state; every accepted round writes the state behind its new pending token.

### Chains that stop themselves

As [the Qwen family's](qwen3_5-model.md#chains-that-stop-themselves), to nine drafts.

### Side drafts

A round ends where the target takes another token than the chain's. In 33 to 40 % of those breaks it
is the drafter's second choice for that place, in 13 to 17 % its third (12B, five drafts, 6,000
rounds). A side draft (`--side-drafts`) is such a choice, verified in the same round beside the
chain. Where the chain breaks at its parent and the target's token is the side draft, the round goes
on from it and yields the token after it too: it is mended.

- **Columns.** `[anchor, d1..dp, s1..sm]`, at most 16, where `p` is at most the chain's `k` drafts: a
  round need not verify the whole chain. A side draft whose parent is column `q` stands
  at place `base + q + 1` of the text, for RoPE and the sliding window. Its keys and values are
  written past the chain, at `base +` its column. It sees the chain up to its parent and itself, and
  no other column sees it (`gemma4_attention`'s `places`, one more compare in the mask).
- **Accept.** The chain is accepted as without side drafts. If it broke at column `n`, the first side
  draft of parent `n` that holds the target's token there is accepted, and the target's token of its
  column becomes the next anchor (`ops::SpeculativeSideDrafts`). A sampled request draws both tokens
  from the same distributions as a chain would.
- **State.** The accepted side draft's keys and values move to place `base + n + 1` in every layer
  that owns them, one launch for all (`ops::gemma4_kv_move`). The round's hidden column is the side
  draft's.
- **Which places.** A drafter step returns its eight likeliest tokens with their probabilities `p` in
  the launch that picks its draft (`ops::draft_choices`). A choice `c` holds at a place the round
  reaches with the chance `0.93 p_c^0.7 / sum of p_j^0.7`, one law for every drafter (DECISIONS 156),
  a sampled row's `p` weighed with the noise of the target's draw first, as in every round of the
  drafter, with side drafts or without (DECISIONS 288, 359),
  and the round reaches a place with the product of the chain's chances before it. The columns go to
  the largest products, a draft of the chain and a side draft alike, so an unlikely tail of the
  chain gives its columns to the second choices of its first places
  (`choose_draft_columns`, `models/qwen3_5/program/planning/side_drafts.h`).
- **How many.** For every depth and number of rows the count whose rounds take the least time over
  the sections the pair was measured on: the tokens it adds to a section's round against the price
  of a round with that many more columns (`spec::priced_side_drafts`, DECISIONS 127 and 156). The
  depth under load stays the one the whole chain's price chooses (`spec::facts_load`). Each count has
  a launch window of its own, so a batch's graph has exactly the columns it runs. None on the
  26B-A4B, which chooses among as many places as its chain has drafts: a further column decodes
  experts of its own, which the price does not know.
- **Without them.** The first round after a prefill (no drafter step ran yet), a request with a token
  mask or a draft depth of its own, and `--activations exact`.

## DFlash drafter

The drafter conditions on the target's residual stream after the tapped layers (the layer output
with its scalar applied). Every forward that commits tokens, each prefill chunk and each verify
pass, captures those columns; the drafter then appends their keys and values to its own cache:

```text
c = norm(feature_projection(concat(taps)), context_norm)
k_l, v_l = rows of one packed context_kv projection of c, per drafter layer l
k_l = rope(norm(k_l, key_norm_l))                # appended at the tokens' positions
```

A round drafts the block `[pending, mask × 15]` at positions P..P+15 in one pass through the five
layers over the committed context, then scores columns 1.. with the target's head. The first k
drafts are verified. The block's own keys and values occupy the slots where the committed rows of
P.. will be written; the next context append overwrites them before any round reads them as
context.

Two readings of the published sources were ambiguous and are settled by an FP32 reference of the
drafter run on the target's own residual stream, whose acceptance was highest with these choices:

- The drafter embeds with the target's rows scaled by `sqrt(H)`: as stored where the conversion folded
  the scale into the table, scaled after the gather where the table is kept as published.
- The sliding layers are causal inside the block; the full layer sees the whole block.

The engine's round-by-round acceptance length matches that reference.

## Programmatic dependent launch and `__restrict__`

Kernels chained with programmatic dependent launch (PDL) start while their producer runs and call
`griddepcontrol.wait` before reading its output. A `const __restrict__` pointer makes each load
through it an invariant load, which the compiler may schedule above the wait. The small-T expert
route did exactly that: it read the expert count before the grouping kernel had written it, got
whatever the arena held, and speculation diverged from plain greedy decode.

Any pointer through which a PDL consumer reads producer output must therefore be a plain pointer.
`__restrict__` remains on weights and on call inputs that are complete before the chain starts.
A test must replay a graph that clears the workspace before the call; a warm workspace returns the
previous call's identical values from an early read and hides the hazard.

## Not shared with Qwen3.5

These stay separate because their mathematics differs or sharing would cost more than it saves:
the DFlash context of Qwen (fixed geometry and FP16 V) against the Gemma one, the two MTP drafters,
attention and RoPE (two geometries, K = V, block mask, frequency ladder over D), sandwich norms and
the soft-capped head, and Qwen's Program machinery (paged KV, state images) for a single-sequence
session.
