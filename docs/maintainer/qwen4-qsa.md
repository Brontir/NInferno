# Qwen4 sparse attention (QSA)

Qwen4-35B-A3B (GGUF arch `qwen4exp`) runs Qwen Sparse Attention in its 11 attention layers: the
10 trunk layers 3, 7, ..., 39 and the MTP block. This page states the exact key set a query row
attends, as llama.cpp master defines it (`src/models/qwen4exp.cpp` `build_qsa_sel` /
`build_attn_qsa`, `src/llama-memory-hybrid-idx.cpp` `kpool_layout_update` / `set_input_kpool`,
the `lightning_indexer`, `top_k` and `top_k_mask` ops), and how the NInferno Ops in
[`qwen4_qsa.h`](../../include/ninferno/ops/qwen4_qsa.h) keep the state it needs. The FP64 oracle
of this page is `tests/ops/qwen4_qsa_oracle.h`.

## 1. Constants

| name | value | source |
|---|---:|---|
| indexer heads `H_i` | 4 | `attention.indexer.head_count` |
| indexer head size `d_i` | 128 | `attention.indexer.key_length` |
| pool size (compress ratio) `P` | 4 | `attention.compress_ratios` (one ratio for every QSA layer) |
| top-k budget | 2048 keys = 512 pools | `attention.indexer.top_k` / `P` |
| attention | D 256, 16 query / 2 KV heads, scale 1/16 | as Qwen3.5 |

## 2. Ranks

llama.cpp runs the qwen4exp memory in *order mode* (`indexer_kpool_by_order = true`): a sequence's
cells, sorted by position, are numbered by their **rank** r = 0, 1, 2, ... and pools are made of
consecutive ranks, whatever the positions are (an image's tokens can share an M-RoPE position).
NInferno's paged KV is addressed by the autoregressive cache ordinal, which is that rank. Below,
r is the rank (the KV row) and `pos(r)` its RoPE position (equal to r for plain text, M-RoPE axes
for images).

## 3. The pooled keys

Every token r has a **raw indexer key** `kr(r) = k_proj(x_r)` (128 values; the indexer's k_proj
output, before any norm or rotation). Pool j holds ranks 4j .. 4j+3 and exists once all four are
in the sequence. Its pooled key is

```
m_j  = (kr(4j) + kr(4j+1) + kr(4j+2) + kr(4j+3)) / 4
n_j  = m_j / sqrt(mean(m_j^2) + eps) * k_norm             (rmsnorm over the 128 values)
kp_j = rope(n_j, pos(4j))                                 (rotated at the FIRST member's position)
```

The query of row r, per indexer head h = 0..3:

```
q_h(r) = rope(rmsnorm(q_proj_h(x_r)) * q_norm, pos(r))
```

`rope` is the attention's IMRoPE (`build_rope(.., il)`): NeoX pairs (i, i + 32) over the first
64 of the 128 dimensions, frequency theta^(-2i/64), axis i % 3 of an M-RoPE position; dimensions
64..127 are not rotated. (Assumed from `build_rope` using the model's `n_rot` = 64; the dumps
`indexer_q-<il>` and `indexer_pool_k_new-<il>` of llama-eval-callback settle it.)

The score of pool j for row r is the lightning indexer with every head weight 1/sqrt(128):

```
s(r, j) = sum_h relu(q_h(r) . kp_j) / sqrt(128)   >= 0 for every visible pool
```

## 4. The visible key set J(r)

For a row at rank r:

- **visible pools**: the pools whose four members are all at or before r,
  `V(r) = { j : 4j + 3 <= r }`, i.e. pools 0 .. nv(r) - 1 with **nv(r) = floor((r + 1) / 4)**
  (`set_input_kpool`: `nv = min(pools, (rank + 1) / kpool)`). Pools of other sequences and pools
  ending after r get score -inf from `pool_mask`.
- **selected pools**: if nv(r) <= 512, all of V(r). Otherwise the 512 pools of V(r) with the
  largest s(r, j) (`ggml_top_k`).
- **tail**: the ranks after the last complete visible pool, `n_t = (r + 1) % 4` of them:
  `Tail(r) = { 4 nv(r), ..., r }` (`tail_idxs`). It is empty when r completes a pool.

```
J(r) = { 4j, 4j+1, 4j+2, 4j+3 : j in Sel(r) }  U  Tail(r)          |J(r)| <= 2048 + 3
```

and the attention of row r is the plain softmax attention (scale 1/16, GQA 8:1) over the K/V
rows J(r) of its own sequence. Consequences:

1. **Up to 2051 keys it is dense.** A row with r + 1 <= 2051 has nv <= 512, selects every pool
   and keeps its tail: J(r) = [0, r]. The first row that selects is r = 2051 (context 2052),
   with nv = 513.
2. **The pool a row completes is scored, not tail.** When (r + 1) % 4 == 0 the row's own pool
   j = nv - 1 is visible and competes in the top-k; the tail is empty. Beyond 2051 keys such a
   row attends itself only if its own pool is selected.
3. **Fewer than 512 visible pools.** `top_k` still returns 512 indices; the invisible ones
   (-inf) are dropped (`score > -inf` in `top_k_mask`, the live factor in the unfused path).
   Visible scores are finite and >= 0, so a visible pool with score 0 is kept.
4. **Ties.** relu makes many scores exactly 0, so ties at the 512th place are common (a row
   whose positive scores are fewer than 512 picks among zeros). llama.cpp leaves the order of
   equal scores unspecified (CPU `std::partial_sort`, CUDA top-k). NInferno's rule is
   deterministic: **the larger score first; among equal scores the lower pool index**. The
   selected sets can therefore differ from llama.cpp's only in exactly tied pools, and pools whose
   scores differ by less than the BF16/F16 storage rounding of the pooled keys; the quality gate
   against llama.cpp is KLD and per-layer difference, not set equality.
5. **Verify rows of one round.** Rows r1 < r2 of the same sequence in one call see each other
   only causally: r2's pools include every pool completed at or before r2, also pools completed
   by r1 or by r2 itself in this call (they are pooled from this call's raw keys), and r1 can be
   in r2's tail. r1 never sees anything after r1. Each row's top-k is its own.

## 5. NInferno state

Per QSA layer and sequence (`Qwen4QsaIndexCache`):

- **Pooled keys**: BF16 [128] per pool, in the KV pages: page g of the attention KV holds the
  pooled keys of its 16 pools (64 tokens / 4), plane `pooled [128, 16, Nphysical]` addressed by
  the KV's block table (pool j: logical page j / 16, row j % 16). 64 B per token per layer.
- **Tail**: per KV table row, the raw keys of the committed tokens of the last token's pool (BF16
  [128, 4], slot r % 4) and the RoPE position of that pool's first member. A whole pool stays until
  the next token.

A call (a decode/verify round of W rows per sequence, or a prefill chunk) runs:

1. `qwen4_qsa_index_prepare`: the rows' indexer queries (norm + rope), and the pools the call's
   rows complete, written to their pooled slots. A pool's members come from the tail (committed
   ranks) and from this call's raw keys.
2. `qwen4_qsa_index_select`: the scores of every visible pool for every row (the pooled keys are
   read once for all rows of a sequence; from sm_80 on BF16 products on the tensor cores), the
   per-row top 512 and the selection as a per-row bitmap over 4-key blocks.
3. attention: `qwen4_qsa_sparse_attention` (decode and verify, W <= 16) or
   `qwen4_qsa_masked_attention` (any W, prefill). Over INT8 KV both run the row kernel, in which
   every row reads its own blocks; over BF16 and FP8 the first runs the union-sparse kernel, which
   forms the union of the rows' blocks itself.
4. after acceptance, `qwen4_qsa_commit` (one launch for every QSA layer): the tail becomes the
   committed tokens of the new last token's pool.

**The state contract.** A pooled slot is meaningful only for pools whose four members are
committed, exactly like the KV rows below the committed frontier: a round writes the pools its
rows complete into their slots (beyond the frontier, as it appends its K/V rows there), the rows
of that round read them, and a rejected row leaves a slot that no later read reaches before a
later round completes that pool again and rewrites it. Persistent state that a rejection must not
touch is only the tail, and it changes only in `qwen4_qsa_commit`. That commit runs inside the round
by what the device accepted. When the request ends inside those tokens (a stop token with accepted
drafts behind it), the host keeps fewer, and the round's tail commits again from the slot as the round
found it (`qwen4_recommit_round`: the PLE histories, the trunk's tails and the MTP block's,
[decision 299](decisions.md)). A prefix-cache snapshot carries
the tail with it (as the GDN and conv states); a restored sequence rewrites the pool its next round
completes.

**The MTP block at a resume.** Its key of a token is made of the token after it as well, so a prompt
that goes on from a snapshot at L makes the block's row L - 1 again (`MtpBridgeMode`). That call
begins at a committed rank, which no call of the target does, and needs two things more. Where L is
a multiple of 4 it completes the pool of L - 4 .. L - 1 again, hence the whole pool in the tail. And
it writes the tail, so the snapshot is copied into the sequence's own image first
(`ModelTraits::heads_write_image`), not in the prompt's next call (DECISIONS 212).

## 6. Ops and budgets

See the header for exact shapes. Per QSA layer and sequence at context N (n_pool = N / 4):

| stage | bytes read | bytes written | launches |
|---|---|---|---|
| prepare | W x (1 KB q + 256 B k) + completed pools x 1 KB | W x 2 KB + pools x 256 B | 1 |
| score | n_pool x 256 B pooled keys per row group (2.1 MB at 32K) + W x 2 KB | W x n_pool x 4 B | 1 |
| select | W x n_pool x 4 B x (<= 4 passes, L2) | W x n_pool / 8 B + n_pool x 4 B | 1 |
| row attention (INT8 KV) | W x 513 x 4 x 2 x 528 B | partials (few rows) | 1 or 2 (+1 append) |
| union-sparse attention | U x 4 x 2 x 1 KB (BF16 KV), U = union of selected blocks <= min(N/4, W x 513) | partials | 2 (+1 append) |
| commit | <= 3 x 256 B | <= 3 x 256 B | 1 for all layers |

On the sm_120 build a warp stages one page for a short score tile. At 1 to 8 rows the CTA
takes pairs of rows, or groups of four or eight to avoid reading the keys again. A split
into smaller groups is allowed while the split grid fits two CTAs per SM. A taller score
tile keeps the 16-row groups and two-stage key pipeline. Other builds retain their previous schedules. Other builds retain their previous schedules.

Dense attention reads N x 2 x 1 KB = 64 MB at 32K (BF16 KV); the selected set of one row is
2051 keys, 4.2 MB.

Measured on RTX 4070 Ti (sm_89), B = 1, cold L2 (128 MB flush before each call), CUDA Graph
timing, microseconds. "QSA chain" = prepare + select + sparse attention (with append); "dense" =
`causal_softmax_attention` over all N keys.

| INT8 KV | T = 1 QSA / dense | T = 4 | T = 8 |
|---|---|---|---|
| 4K | 30.6 / 30.5 | 35.3 / 35.5 | 42.1 / 51.8 |
| 8K | 31.8 / 42.4 | 37.4 / 47.8 | 43.7 / 64.8 |
| 32K | 38.1 / 116.7 | 43.9 / 120.1 | 52.7 / 135.8 |

| BF16 KV | T = 1 QSA / dense | T = 4 | T = 8 |
|---|---|---|---|
| 4K | 42.0 / 34.7 | 42.4 / 39.1 | 49.6 / 45.5 |
| 8K | 41.5 / 59.3 | 44.1 / 63.4 | 51.2 / 69.1 |
| 32K | 49.8 / 206.7 | 53.0 / 211.6 | 65.3 / 217.4 |

FP8 KV at 32K: 53 / 119 (T = 1), 71 / 135 (T = 8). At 4K the chain is latency-bound (four
launches, about 8 us each at least); the integrator may keep the dense attention there (section
7: the QSA set is dense up to 2051 keys; above it the selection must run).

Prefill of a 24K-token prompt in 2048-row chunks, per QSA layer (same board, sum over the 12
chunks; "spread" is the noise of the rows' indexer queries around a shared base: 1.0 makes the
rows' selections nearly independent, 0.1 strongly overlapping):

| path | spread 1.0 | 0.3 | 0.1 |
|---|---|---|---|
| indexer (prepare + score + select) | 7.2 ms | 7.2 | 7.2 |
| INT8 KV (by a row's place: the dense prompt kernel to key 2051, the row kernel past it; with the cheaper of the two for a chunk, before DECISIONS 163, 19.3 to 19.5) | 20.4 | 20.6 | 20.6 |
| masked attention, BF16 KV (dense kernels + key mask) | 86.0 | 86.0 | 86.0 |
| masked attention, FP8 KV (the rule of section 7: the dense prompt kernel + key mask for the first eight chunks, the union-sparse kernel for the last four) | 68.7 | 52.4 | 44.6 |
| FP8 KV, the dense prompt kernel + key mask on every chunk (the rule before) | 61.9 | 61.9* | 61.9* |
| FP8 KV forced to the union-sparse kernel (8-row groups) | 86.6 | 55.0 | |
| plain dense causal attention: BF16 / INT8 / FP8 (not QSA) | 70.6 / 43.3 / 55.4 | | |

\* measured at spread 1.0; the masked dense kernels do not depend on the selections.

Per 2048-row chunk the dense prompt kernels with the key mask cost 1.1-1.2x their unmasked time
whatever the selections (a warp skips a tile only when none of its 16 rows admits a block of it).
The union-sparse kernel is tensor-core bound on the union of a group's blocks (BF16/F16 MMA, FP32
accumulation): it wins with overlapping selections and loses with independent ones. FP8's rule of
section 7 takes it from 17.6K keys on for a 2048-row chunk: at 24K keys such a chunk takes 3.7 ms at
spread 0.1, 5.8 at 0.3 and 10.1 at 1.0, on the dense kernel 8.8 at any. Real text is on the side of
the overlapping rows: whole prompts of 28 672 tokens are read 5 to 10 % faster than with the dense
kernel kept to 30K keys (Qwen4-35B-A3B, RTX 4060 Ti and 3090).
The row kernel multiplies a row's own 2052 keys alone, by the INT8 kernels' cheap MMA, so its time
follows neither the context nor the overlap.

## 7. Integration notes

- The pooled plane is one more page-major plane of the Main Text KV pool: BF16, leading extent
  32, one head (16 pools x 128 values = 64 tokens x 32), 64 B per token and QSA layer. It shares
  the K/V page groups, so prefix pages carry their pools.
- The tail (BF16 [128, 4] and I32 [A] per table row and QSA layer) is lane state like the conv
  states: snapshot and restore it with them, at every length.
- Per round and QSA layer: indexer q_proj / k_proj through the linear routes, then
  `qwen4_qsa_index_prepare`, `qwen4_qsa_index_select`, and the attention (q/k from the usual
  rmsnorm + IMRoPE path). After acceptance, one `qwen4_qsa_commit` for all 11 layers with the
  rows' raw keys of each layer (kept from k_proj until the commit).
- Workspace: `qwen4_qsa_selection_bytes` (the selection must live until the attention ran),
  plus `qwen4_qsa_sparse_attention_workspace_bytes` or
  `qwen4_qsa_masked_attention_workspace_bytes`.
- KV storage per path: both Ops take BFloat16, Fp8E4M3Row256 and Int8Group64. A sparse kernel
  serves each: INT8 from sm_80 on the row kernel (`row_attention.cuh`), the others the union-sparse
  kernel (`sparse_attention.cu`; for W > 16 in one launch over groups of 8 rows, each group reading
  the union of its rows' blocks once). `qwen4_qsa_masked_attention` may run the dense kernels with
  the bitmap as a key mask instead. BF16 and FP8 follow the rules below for 16 heads.
- For BF16 KV on sm_80 and up, a single sequence of W >= 512 rows with N - W/2 >= 49,248 keys, N the
  envelope's maximum, runs the [pair kernel (AQ)](kernel-proposals.md). One CTA takes the 16
  queries of two adjacent rows for one KV head. It reads the union of their blocks and masks
  each row separately, then writes both outputs without partials. Other BF16 calls of this Op
  with 16 heads use dense attention. A different prompt cut can change the reduction order in
  BF16 and FP8, including when a prefix is reused.
- The FP8 choice is a fixed rule of the call's shape (`dense_masked_takes` in
  `masked_attention.cu`), never of the data, for 16 heads, sm_80 on, outside the invariant route
  profile. With N the envelope's max visible keys it takes the dense kernel while its products of a
  row and a key, max(W, 64) x (N - W / 2), are at most 1.5 times the union-sparse kernel's, W in
  groups of 8 rows x N (1 - (1 - min(N, 2052) / N)^8) for rows that choose independently: never up
  to 40 rows, to 8.6K keys at 48 and to 16K from 57 rows on (17.6K at 2048).
- The scratch is planned for the widest call. A narrower one, as a prompt's last chunk is, is cut
  into more splits and may ask for more than that: it takes as many splits as the arena holds
  (`splits_in`), and over BF16 KV the tiled kernel, which needs no scratch (#2353). FP8 and BF16
  bytes follow the call anyway.
- Rows with r + 1 <= 2051 select every key, and the plain `causal_softmax_attention` serves them
  with any storage. Over INT8 keys a prompt's call that passes that length is cut there in the
  attention alone (`TextContext::qwen4_dense_rows`): a row's kernel follows its place in the
  context, not the call that carries it ([decision 163](decisions.md)).
- The selection's `max_keys` bounds r + 1 of every live row (the envelope's max visible keys).
- `qwen4_qsa_masked_attention` with BFloat16 storage refuses the invariant route profile.
- Under the invariant route profile (`--activations exact`) FP8 and INT8 take their sparse kernel
  at every width and context: the dense kernels' envelope is the call's. The row kernel reads every
  row by itself anyway. The union-sparse kernel then takes each row as a group of its own, its
  blocks in at most 16 splits whatever the call and the card (`kInvariantSplits`): grouped rows
  share their tiles, so a row's sums would follow its neighbours' selections.
