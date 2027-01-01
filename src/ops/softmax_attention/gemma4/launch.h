#pragma once

#include "core/tensor.h"
#include "ops/softmax_attention/gemma4/kv_address.h"
#include "ops/softmax_attention/gemma4/prompt_cut.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <string_view>

namespace ninferno::ops::detail {

// Largest T served by the split-K decode route; wider calls take the prefill route.
inline constexpr std::int32_t kGemma4DecodeMaxTokens = kGemma4DecodeColumns;
// Narrowest heads whose decode calls take columns beside the chain (gemma4_attention's places), at
// 128 in a kernel of their own (side_decode.h).
inline constexpr std::int32_t kGemma4PlacesHeadDim = 128;
// Largest GQA group (query heads per KV head): a prefill row block must hold at least two tokens.
inline constexpr std::int32_t kGemma4MaxGroup = 16;

// Launch facts of the decode route for one exact T. Everything here is a function of geometry,
// the window and T only: never of device positions, nor of the envelope's key capacity.
struct Gemma4DecodePlan {
    std::int32_t rows       = 0; // query rows of one KV head: T * (Hq / Hkv)
    std::int32_t warp_rows  = 0; // WR: 16-row warp rows per CTA
    std::int32_t row_groups = 0; // CTAs sharing one key chunk
    std::int32_t splits     = 0; // key chunks per KV head (grid capacity; live count is on device)
    bool line               = false; // the CTAs are lines of stages (gemma4_step_plan)
};

[[nodiscard]] Gemma4DecodePlan
gemma4_attention_decode_plan(std::int32_t head_dim, std::int32_t q_heads, std::int32_t kv_heads,
                             std::int32_t window, std::int32_t tokens);

struct Gemma4AttentionLaunch {
    const Tensor& q;
    const Tensor& positions;
    const Tensor& cache_k;
    const Tensor& cache_v;
    Gemma4KvAddress address;
    std::int32_t window;
    float scale;
    bool block; // Gemma4AttentionMask::Block: every column sees keys up to positions[T-1]
    Tensor& out;
    const Tensor* sinks   = nullptr; // optional FP32 [Hq] sink logits
    const Tensor* k_scale = nullptr; // FP8 planes: FP32 row scales (Gemma4KvLayer)
    const Tensor* v_scale = nullptr;
    const Tensor* places  = nullptr; // optional: columns beside the chain (gemma4_attention)
    // Optional, prefill: the rows of the call's own positions (gemma4_attention), slot storage.
    const Gemma4KvLayer* call_rows = nullptr;
};

// Which prefill tile a 512-wide call of group 8 or 16 takes: 32 rows on 2 x 4 warps of 128 columns
// (Narrow), 64 rows on 4 x 2 warps of 256 columns (Wide), or the device's choice (Auto); and which
// tall tile a prompt call of 64- or 128-wide heads, 128 rows (Narrow) or 256 (Wide;
// fp16_prompt.h). Both give the same bytes; the override is for tests and benchmarks.
enum class Gemma4PrefillSlices : std::uint8_t { Auto, Narrow, Wide };
void gemma4_attention_set_prefill_slices(Gemma4PrefillSlices slices) noexcept;
// Whether a prefill call of this shape takes the wide tile in this build under the current
// override: a narrow-vs-wide comparison proves something only where it does (a build whose shared
// memory does not hold the wide tile, or FP8 planes without FP8 hardware, runs the narrow one
// either way).
[[nodiscard]] bool gemma4_attention_prefill_wide(std::int32_t head_dim, std::int32_t q_heads,
                                                 std::int32_t kv_heads, std::int32_t window,
                                                 std::int32_t tokens, bool fp8);

// Whether a prefill call of a full causal layer runs chained (spans of key tiles handed between
// CTAs, gemma4_attention_kernel) when its workspace fits: Auto and On do, Off never. Both give the
// same bytes; the override is for tests and benchmarks.
enum class Gemma4PrefillChain : std::uint8_t { Auto, Off, On };
void gemma4_attention_set_prefill_chain(Gemma4PrefillChain chain) noexcept;

// Workspace of a chained prefill call: 0 when the call runs plain (a sliding layer, the Block
// mask, a row block wider than a key tile, a decode-sized call, or the override is Off).
[[nodiscard]] std::size_t gemma4_attention_chain_bytes(std::int32_t head_dim, std::int32_t q_heads,
                                                       std::int32_t kv_heads, std::int32_t window,
                                                       bool block, bool fp8, std::int32_t tokens);
// Whether a kernel-facts snapshot label names a build whose tiles this build holds
// (with_tile_arch's list in launch.cu): every committed snapshot's label must (#1115), or its
// boards' plans throw.
[[nodiscard]] bool gemma4_tile_arch_known(std::string_view label);
// The most any prefill call of up to max_tokens takes (either prefill tile, BF16 or FP8 planes).
[[nodiscard]] std::size_t gemma4_attention_chain_bound(std::int32_t head_dim, std::int32_t q_heads,
                                                       std::int32_t kv_heads, std::int32_t window,
                                                       std::int32_t max_tokens);

// A batched call (batch > 1) runs its rows one after another, each the single-row call over its
// own slice of q, positions and out and its own binding.
// chain: workspace for a chained call, or null to run plain; chain_capacity: its bytes. The call
// runs chained only where its plan's bytes fit them: a buffer sized for another build's tile
// (#1112) runs plain, the same values at the plain speed.
void gemma4_attention_prefill_launch(const Gemma4AttentionLaunch& launch, std::int32_t batch,
                                     void* chain, std::size_t chain_capacity, cudaStream_t stream);

// The batch rows whose partials fit the arena's free bytes, 1 to `batch`: a decode launch's rows.
[[nodiscard]] std::int32_t gemma4_rows_per_launch(const WorkspaceArena& workspace,
                                                  const Gemma4DecodePlan& plan,
                                                  std::int32_t head_dim, std::int32_t kv_heads,
                                                  std::int32_t batch);

// A batched decode call runs its rows in launches of up to rows_per_launch rows (partials hold
// that many rows' splits); every row does the single-row call's work, so its bytes do not depend
// on rows_per_launch.
void gemma4_attention_decode_launch(const Gemma4AttentionLaunch& launch,
                                    const Gemma4DecodePlan& plan, std::int32_t batch,
                                    std::int32_t rows_per_launch, Tensor& partial_acc,
                                    Tensor& partial_m, Tensor& partial_l, cudaStream_t stream);

void gemma4_kv_append_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                             const Gemma4KvLayer& cache, const Gemma4KvBinding& binding,
                             cudaStream_t stream);

// One layer of gemma4_kv_move with its validated binding.
struct Gemma4KvMove {
    const Gemma4KvLayer* cache = nullptr;
    Gemma4KvBinding binding;
    std::int32_t kv_heads = 0;
};

void gemma4_kv_move_launch(std::span<const Gemma4KvMove> layers, const Tensor& from,
                           const Tensor& to, cudaStream_t stream);

void gemma4_kv_copy_launch(const Gemma4KvMove& from, const Gemma4KvMove& to,
                           const Tensor& positions, std::int32_t rows, cudaStream_t stream);

} // namespace ninferno::ops::detail
