# Qwen4-35B-A3B

Qwen4-35B-A3B (llama.cpp's `qwen4exp`, Hugging Face `qwen4_moe`) is the Qwen 3.6 MoE trunk (40
layers, hidden 2048, GatedDeltaNet on three of four layers, gated attention 16/2 x 256 with
interleaved MRoPE on every fourth, 256 experts x 8 plus a shared expert, one MTP block) with three
additions: hyper-connections in place of every layer norm, QSA sparse attention, and a PLE n-gram
embedding ("engram") on layer 1. The reference mathematics is llama.cpp master
`src/models/qwen4exp.cpp`, `llama-memory-hybrid-idx.{h,cpp}`, `lightning-indexer.cu`,
`top-k-mask.cu` (merged 2026-12-03). The family is `qwen4_moe_text` (StateFamily::Qwen4): it
converts, plans and serves, with MTP or DFlash2 speculation, since 0.1.0-beta.2. Text only: the
Vision tower is not converted.

## Architecture

Per token the residual is `hc` = 4 streams of `hidden` values, FP32 (`hc x hidden`).
A prompt of `--activations fast` keeps it in FP16 from the first combine behind the PLE, where the
mixers run in int8 (`ops::qwen4_hc_half_residual`).

**Hyper-connection mixer** (`build_hc_mix`), before each of the 82 sublayers (attention or GDN,
then MoE, per block; the MTP block's two too) and before the head:

1. `xn[s] = rmsnorm(res[s]) * gamma[s]` for each stream s (grouped RMSNorm, eps rms_norm_eps;
   gamma `[hc x hidden]` is the multiplier as stored: llama.cpp folds 1 + w);
2. `lo_inject = down_inject . xn / hc` (`[low_rank + hc, hc x hidden]`: rows 0..255 the low rank,
   rows 256..259 one inject weight a stream); the head's mixer has `down` alone (no inject rows);
3. `lo = silu(lo)`; `gate = up . lo` (`[hc x hidden, low_rank]`);
4. `mixed = (1/hc) sum_s xn[s] * sigmoid(gate[s])` (`hidden` values): the sublayer's input.

After the sublayer: `res[s] += 2 * sigmoid(inject[s]) * out`. There is no input, post-attention
or final norm; the head reads the head mixer's `mixed`.

**GatedDeltaNet**: Qwen 3.5's, except the output norm's gate is `sigmoid(z)` (config
`linear_output_gate`, Qwen 3.5: SiLU). In the GGUF, q/k/v and z are one tensor
(`attn_qkv_gate`) and beta/alpha one (`ssm_beta_alpha`); the converter keeps each as stored and
splits it by rows (value heads regrouped, as `map_qwen35`).

**QSA attention** (10 trunk layers and the MTP block): Qwen 3.5's gated attention over the cells a
lightning indexer selects. Indexer: `q = q_proj(x)` (4 heads x 128), `k = k_proj(x)` (128), each
RMSNorm'd (`query_norm`, `key_norm`); keys pool by blocks of `compress_ratio` = 4 cells (mean of the
raw keys, then norm and RoPE at the block's first position); a query scores a pooled block
`sum_h relu(q_h . k_pool) / sqrt(128)` and keeps the top `index_topk / compress_ratio` = 512
blocks plus the unfinished tail (< 4 cells). Up to 2051 cells every cell is kept: dense attention.

**PLE** (layer 1, a GDN layer): 16 table rows a token (2- and 3-grams x 8 heads):
`mixed = XOR_j (t[p - j] * multiplier[j])` (uint64 wrap), `row = mixed % vocab[h] + offset[h]`; an
EOS cuts the window; a missing predecessor reads `missing_token` (the image token, else EOS). The
gathered 16 x 128 = 2048 values (times the table scale, an FP8 table) feed `key = ple_key` (2048 ->
8192) and `value = ple_value` (2048 -> 2048); a gate from the grouped norms of key and of the
residual (query); `gated = value * gate`; a grouped norm, a depthwise causal convolution (4 taps,
dilation `ngram_size` = 3, history 9 tokens x 8192 FP32 a sequence), SiLU; `res += gated + conv`.

**MTP**: `eh_proj([enorm(emb) ; hnorm(h_s)])` for every stream s (`hidden_norm` is a stream's own
gammas, `[hc x hidden]`), then one QSA attention block (its own hyper-connection mixers and MoE)
and its own head mixer (`mtp/hc_head`). A prompt's columns before the last leave it their keys and
values and their indexer keys (`TextContext::qwen4_mtp_append`: `eh_proj`, the first mixer and the
key slices of the projections); the last one goes through all of it, as a decode step's token does.
`eh_proj` sees four columns a token, so a chunk goes through it and the first mixer in parts of 512
tokens (`kQwen4StemTokens`): 55 MB of workspace and not the 436 MB of a whole chunk of 4096.

## Files and conversion

unsloth/Qwen4-35B-A3B-GGUF: every quant is two (BF16: three) split files; the last holds only
`per_layer_token_embd.weight` [rows 160003584, 128] (IQ4_NL up to UD-Q4_K_XL, Q5_1 for UD-Q5_*,
Q8_0 for UD-Q6_K and up). `engram/*.gguf_file` hold the same table at other precisions:
`ninferno-convert --ple FILE` reads one in place of the quant's own (its table part may then be
missing), as llama.cpp `--ple`. The MTP block is block 40 of the main file; `MTP/mtp-*.gguf` holds
the same block alone and is refused (convert the main file). `ninferno-serve
unsloth/Qwen4-35B-A3B-GGUF --quant UD-IQ3_XXS` fetches both parts.

Qwen/Qwen4-35B-A3B-FP8 (Hugging Face, `Qwen4MoeForConditionalGeneration`, model_type
`qwen4_moe`): BF16 except the routed experts (FP8 E4M3, 128 x 128 block scales
`weight_scale_inv`) and the engram table (128 FP8 shards
`layers.1.ple.ple_embedding.ngram_embedding.shard_K.weight` [1250028, 128] under one BF16
`weight_scale`). The converter reads it as llama.cpp's conversion/qwen4exp.py does: every
norm's gamma + 1 except `linear_attn.norm` (hc_norm, q/k_norm, the indexer's q/k_layernorm, the PLE
norms, the MTP pre-fc norms); `input_mix_weight_down` with `block_inject_weight` below it is
`down_inject`; `index_qk_proj` splits into the query (first 512 rows) and key rows; the MTP's
`fc_embedding | fc_hidden` (by columns) is `input_projection`; the int64 hash constants
(`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`) become config keys; the
tokenizer is `tokenizer-compat/` (the top-level one is tiktoken's). The Vision tower is not
converted.

Recipes (convert/qwen4.cpp). The HF checkpoint converts by default with `qwen4_q4`, NInferno's
own quantization for a 24-32 GB card (recorded as `--maintainer-quantize`; the FP8 expert decode
is declared): routed experts q4_g64_fp16, every other projection and the token embedding
q6_g64_fp16 (Q8 where K is not whole groups of 64), the hyper-connection mixers Q8 (the fused
mixer kernels read Q8_0, BF16 or K-quants), the head Q6, the routers and GDN a/b BF16, the engram
table q8_g32_fp16 - about 19.3 GB on the Device and 21.8 GB of table. `qwen4_q4_q8`
keeps the rest Q8 (~19.9 GB), `qwen4_nvfp4` takes round-to-nearest NVFP4 experts (one divisor a
layer's bank, BF16 activations) and Q8 rest. The plan prices the HF repository as `qwen4_q4`.

Recipe `qwen4_published` (the GGUF's default): every tensor in its stored encoding (k-/i-quants and Q8_0 as published,
the FP8 experts with their block scales, BF16, the vectors FP32); the checkpoint's FP8 engram
table as q8_g32_fp16 (its scale folded in, no `text/ple_table_scale`).

**DFlash2 drafter** nxtlvltech/DBlaze-FT-Qwen4-35B-A3B (decision 305; RadixArk/Qwen4-35B-A3B-Dflash2
trained further, of the same shape: 5 layers, taps 19/23/27/31/35, block 8): the
registry's `qwen4-35b-a3b` entry (engine `qwen4`), converted as Qwen 3.5's `dflash2` component
(convert/qwen3_5.cpp add_qwen_drafter). Its feature of target layer i is the row layer i + 1
reads: the output of that layer's attention hyper-connection mix (of the head mix after the last
layer), as in SGLang, where the drafter is served. llama.cpp hands it the mean of the 4 streams, and
the target keeps 1.3 to 2 times fewer of its drafts (decision 273).

## Parameters

Artifact names (convert/qwen4.cpp; `bind_qwen4_weights` in models/qwen3_5/qwen4_weights.cpp
resolves them). `hc` = 8192, `lr` = 256, `h` = 2048. Norm weights are stored as the multiplier
(1 + w folded), never offset at run time.

| name | shape | storage |
|---|---|---|
| `text/token_embedding` | [248320, h] | as published (GGUF Q5_K ...) |
| `text/output_head` | [248320, h] | as published |
| `text/hc_head/norm` | [hc] | FP32 |
| `text/hc_head/down` | [lr, hc] | as published |
| `text/hc_head/up` | [hc, lr] | as published |
| `text/ple_table` | [160003584, 128] | as published: ggml_iq4_nl / ggml_q5_1 / q8_g32_fp16 / BF16 |
| `text/ple_table_scale` | [1] | FP32, only beside a GGUF FP8 table (none from the HF checkpoint) |
| `L/hc_attention/{norm,down_inject,up}` | [hc], [lr + 4, hc], [hc, lr] | FP32, published, published |
| `L/hc_ffn/{norm,down_inject,up}` | as hc_attention | |
| `L/attention/{query,gate}` | [16 x 256, h] each | rows of q_proj (query/gate interleaved per head) |
| `L/attention/{key,value}` | [2 x 256, h] | published |
| `L/attention/{query_norm,key_norm}` | [256] | FP32 |
| `L/attention/output` | [h, 4096] | published |
| `L/indexer/{query,key}` | [512, h], [128, h] | BF16 (GGUF) |
| `L/indexer/{query_norm,key_norm}` | [128] | FP32 |
| `L/gdn/{query,key,value,z}` | [2048], [2048], [4096], [4096] x h | rows of the merged qkvz |
| `L/gdn/{b_projection,a_projection}` | [32, h] each | rows of beta/alpha (beta first) |
| `L/gdn/convolution` | [4, 8192] | FP32 |
| `L/gdn/{a_log,dt_bias}` | [32] | FP32 (A_log read back from -exp(A_log)) |
| `L/gdn/norm` | [128] | FP32 |
| `L/gdn/output` | [h, 4096] | published (tiled value-head columns when the config says so) |
| `text/layers/1/ple/{key,value}` | [hc, h], [h, h] | BF16 (GGUF) |
| `text/layers/1/ple/{norm_key,norm_query,norm_conv}` | [hc] | FP32 |
| `text/layers/1/ple/convolution` | [4, hc] | FP32 |
| `L/moe/{router,shared_score}` | [256, h], [1, h] | BF16 |
| `L/moe/experts/E/{gate,up,down}`, `L/moe/shared/{gate,up,down}` | Qwen 3.6's | published |
| `mtp/input_projection` | [h, 2h] | published |
| `mtp/embedding_norm`, `mtp/hidden_norm` | [h], [hc] | FP32 |
| `mtp/hc_head/{norm,down,up}` | as text/hc_head | |
| `mtp/layers/0/...` | an attention block | |

`L` = `text/layers/<i>/`. The config is the text component's (`qwen4_moe_text`): Qwen 3.6 MoE's
keys plus `linear_output_gate`, `hc_count`, `hc_low_rank`, `index_n_heads`, `index_head_dim`,
`index_topk`, `compress_ratios` (trunk and MTP blocks), `ple_layers` (0-based), `ple_ngram_size`,
`ple_heads_per_ngram`, `ple_conv_kernel`, `ple_eos_token_id`, `ple_image_token_id`, `ple_dim`,
`ple_layer_multipliers`, `ple_head_offsets`, `ple_head_vocab_sizes`, `ple_table_rows`
(models/qwen3_5/config.cpp checks them: Qwen4TextConfig).

## State and memory

- Qwen 3.6's paged KV of the attention layers and of the MTP layer, GDN states and replay records.
- **Indexer cache**: one BF16 plane a layer in the same pages holding the **pooled** keys only:
  128 values a pool of `compress_ratio` = 4 cells, i.e. 32 values a cell
  (DecoderStateSpec::indexer_width = 32; PagedKVCache::indexer_pages(layer) is the pooled plane,
  [128, pools a page] contiguous per page), the MTP layer's too. 8x smaller than keeping a raw and
  a pooled key a cell. A pool slot holds a key only for a committed, complete pool.
- **Open-pool tail**: the raw indexer keys of the unfinished pool (at most 4 x 128) and its RoPE
  position, one tail a KV table row and layer (11 layers with MTP), in runtime state the execution
  allocates (not in the pages).
- **PLE convolution history**: FP32 `[8192, 9]` a StateImage slot (HistoryPlaneSpec), carried by
  every slot copy, snapshot and Host image like the GDN convolution state.
- **HC residual**: FP32 `[hc x hidden, widest call, 2]` (a ping-pong pair; widest call = the
  prefill chunk or every lane's round), in the workspace arena (workspace_plan.cpp), not a
  persistent buffer. What a Qwen4 projection or mixer takes there for scratch is asked of its own
  weight, never a constant (#1764).
- **Program hidden**: the whole residual, `hc x hidden` = 8192 BF16 a column (prefill and round
  hidden buffers, the StateImage continuation hidden: the MTP head reads every stream);
  StateShape::hidden is that width in the plan and at the start.
- **N-gram predecessors**: two tokens a slot in the execution's own device buffer, rewritten from
  the host tokens at every prefill chunk end (no StateImage plane).
- **Engram table**: in pinned host memory mapped into the Device (TablePlacement::MappedHost;
  materializer.cpp's pinned host mapping): 16 rows a token read over PCIe cost 0.3 % of decode
  and 1.2 % of prefill against the Device placement (RTX 5090, UD-IQ3_XXS), whose bytes go to
  the KV instead. The Device holds it under `--host-table device`. A host that cannot pin the
  table now (PlanDeviceFacts::host_pin_limit, core pinned_host_limit) reads it from the
  artifact's file under Auto (`--host-table disk`, Residency::File): before every call the host
  hashes each column's n-gram context to its rows (ops::qwen4_ple_hash_rows), gathers them
  through a RAM row cache (artifact::TableRowReader: CLOCK over
  `--host-table-cache` percent of the rows, direct 4 KiB reads, 64 in flight) into a pinned
  staging table, and the call copies them to a Device table of the same encoding and gathers
  them by index (execution/qwen4_engram.h). Prefill chunks read on the stage's own thread while
  the chunk before computes, and the next chunk's rows are read into the cache ahead; MTP
  rounds and plain steps (one a round) read after the host waited for the round before. DFlash
  is refused there (it drafts inside the round). Outputs equal the RAM placement's to the byte
  (RTX 3090, greedy); decode costs ~3 % there, at a cold cache. A forced `host` the host
  cannot pin is refused (`refused_code` host_ram_short, #1373).
  `--plan --no-load --json` prints `host_table: {placement, host_bytes, ram_short,
  pin_limit_bytes}`.

## State contract (speculation and prefix reuse)

A verify round runs T rows (1..8, up to 32) on a tree of drafts; only accepted rows commit.

1. **Pooled keys**: a pool gets its slot in the pooled plane only once all `compress_ratio` cells
   of it are committed; until then its raw keys live in the row's open-pool tail. Inside a round,
   a pool that a row's own drafts complete is pooled into that row's scratch, read only by that
   row (from the tail's committed raw keys plus its ancestors' and its own), and discarded after
   the round; at commit the accepted cells extend the tail, and a pool they complete is pooled
   from the tail into its slot and the tail restarts.
2. **Selection**: a row selects among committed pooled blocks plus its own scratch pools; the tail
   (< compress_ratio cells) is the row's ancestors' unfinished block. Ties at the top-k threshold
   break deterministically (lower block index first); the gate is KLD against llama.cpp, not set
   equality (ReLU scores tie at 0).
3. **PLE convolution**: a row reads its 9-token history along its own branch: the committed
   history for positions before the round, its ancestor rows (parent indices, as the GDN
   convolution's tree path) for positions inside it. The history plane advances only at commit,
   with the accepted rows' gated values.
4. **N-gram predecessors**: the host gives each row its (t-1, t-2) tokens along its branch (from
   the committed tokens and the row's ancestors); an EOS in the window cuts it; position 0 reads
   `missing_token`. No device ring except for the MTP chain's own drafts.
5. **Snapshots**: a StateImage holds the GDN states, the continuation hidden and the PLE history;
   the committed pooled keys live in the KV pages and follow them. A prefix snapshot at a position
   inside a pool needs that row's open-pool tail too (its raw keys and position), or is taken at
   a pool boundary only (truncation to a multiple of `compress_ratio`).
6. **Truncation** (prefix reuse at position p): KV and the pooled keys of pools wholly before p
   stay; the pool holding p is rebuilt in the tail from the snapshot's tail (or p is rounded down
   to a pool boundary); the PLE history and GDN state come from the snapshot at p.

## Verified

- Against llama.cpp on the same UD-IQ3_XXS GGUF (RTX 3090): per-layer outputs from layer 0 on
  (relative error 0.004-0.05 through layer 7, growing with the quantization noise), KLD 0.012
  short and 0.012 at 4914 tokens (QSA past 2051 keys), top-1 95 %, PPL ratio 1.00 (BF16 or INT8
  KV, exact or fast activations alike).
- MTP acceptance equals llama.cpp's `draft-mtp` on the same prompts (about 50 % a token at K=3,
  75 % at K=1).
- Layout contracts: every new multi-dimensional direct tensor (the PLE conv, channel-major
  `conv[k + 4 c]`) is pinned by the op's shape check and the synthetic convert test.

## Not done

- No profile of the DFlash2 drafter ships: at one request it is 10 to 19 % faster than MTP on tool
  calls and 10 % slower on prose, and its record waits for a choice judged on the whole mix
  (decision 305, #1367). `--spec auto` serves MTP
  through the ranked draft head (#1364): on unsloth's files of 2026-12-07 (400b9113, an updated
  MTP layer) mtp:3+head from the registry pairs measured on GA102, AD102, AD103, GB202 and GB203
  (#1438, DECISIONS 112); on the earlier files (85a51187) mtp:2+head from their pairs. Other
  checkpoints take the profiles measured on GA102, AD102 and GB202 and the `*` fallback.
- The engram placement is built: `EngineOptions::host_table` / `LoadOptions::host_table`
  (`--host-table`); ninferno-serve resolves `auto` with the dry run before the load
  (product::plan_host_table), and the loader binds Device -> Residency::Device, Host / Auto ->
  mapped pinned host memory. The host gather where pinning fails (kernel-proposals.md AD) is not:
  a host that cannot pin the table refuses the start.
