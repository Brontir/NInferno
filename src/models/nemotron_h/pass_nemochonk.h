#pragma once
// NemoChonk's forward pieces (pass_nemochonk.cu, #1608).

#include "models/nemotron_h/pass.h"

#include "ninferno/ops/gdn_replay.h"

#include <cstddef>
#include <span>

namespace ninferno::models::nemotron_h {

void wide_init(const Tensor& embedded, Tensor& streams, cudaStream_t stream);
void relu2_inplace(Tensor& x, float clamp, cudaStream_t stream);
void add_inplace(Tensor& x, const Tensor& y, cudaStream_t stream);

// One read port of the streams: its logits, its RMSNorm weight and its BF16 output [H, T].
struct WideRead {
    const Tensor* logit;
    const Tensor* norm;
    Tensor* out;
};

// An optional write of `u` through `port` (both null: none), then read `a` and optionally `b` of
// the written streams, one launch (the decode round's write -> read pairs).
void wide_step(Tensor& streams, const WidePort* port, const Tensor* u, float max_forget,
               const WideRead& a, const WideRead* b, float eps, cudaStream_t stream);
void gdp_block(DeviceArena& work, const Config& c, const Layer& layer, const Tensor& input,
               const Bindings& state, Tensor& u, DeviceContext& device);
void shortcut_moe(DeviceArena& work, const Config& c, const ShortcutMoe& m, const Tensor& routed_in,
                  const Tensor& shared_in, Tensor& u, cudaStream_t stream, bool pdl);
// The shortcut MoE's halves: the routed one (router, latent down, experts, latent norm and up)
// into `out`, and the shared one added into it (waiting on `join`, when given, before the add).
void shortcut_routed(DeviceArena& work, const Config& c, const ShortcutMoe& m,
                     const Tensor& routed_in, Tensor& out, cudaStream_t stream, bool pdl);
void shortcut_shared_add(DeviceArena& work, const Config& c, const ShortcutMoe& m,
                         const Tensor& shared_in, Tensor& out, cudaStream_t stream,
                         const CudaCompletionEvent* join);
// The routed half's bytes on its own arena (the side branch beside the mixer).
[[nodiscard]] std::size_t shortcut_routed_bytes(const Config& c, const ShortcutMoe& m,
                                                std::int32_t tokens);
// A prefill call of one request wider than this runs its mixers, MLP and shared half in
// sub-chunks of this many tokens and its routed half over every token (segment prefill under
// expert offload: a layer's missed experts cross the bus once a call, not once a chunk). The MoE
// op's own tile (ops/moe kMoeTileTokens).
constexpr std::int32_t kNemochonkSubTokens = 4096;
// The widest call whose routed half runs beside the mixer (wider: in order, before it).
constexpr std::int32_t kShortcutOverlapRows = 64;
// The experts a prefetch takes per token: the next MoE layer's top-16 of its router on the
// streams one sublayer early cover 85 % of its real top-10 (oracle, 28 layers; top-10: 73 %).
// kPrefetchTopK bounds the buffers; the default takes 6: v5a (RTX 5090, PCIe5, plain) k 0 / 6 /
// 10 / 16 -> 141 / 143 / 140 / 121 tok/s mean, the wrong guesses' copies cost the main stream.
// 3090 49.8 / 51.4, 4090 +6.5 % at 6 (19.12, #1608).
constexpr std::int32_t kPrefetchTopK     = 16;
constexpr std::int32_t kPrefetchDefaultK = 6;
static_assert(kPrefetchDefaultK > 0 && kPrefetchDefaultK <= kPrefetchTopK);
// The prefetch's router scratch (the widest gate's linear workspace).
[[nodiscard]] std::size_t nemochonk_prefetch_scratch_bytes(const Model& model, std::int32_t tokens);
// Each token's k largest sigmoid(logit) + bias (the router's selection) into ids [T][k].
void route_topk(const Tensor& logits, const Tensor& bias, std::int32_t k, int* ids,
                cudaStream_t stream);
// The activations and Op capacities NemoChonk's forward adds to Pass::workspace_bytes.
[[nodiscard]] std::size_t nemochonk_workspace_bytes(const Model& model, std::int32_t tokens);
// The GDP layers' commit of a speculative verify (replay_fold): for every row with a positive
// commit, its conv window and recurrent state advanced over its accepted columns from the source
// slot into the destination slot (gdp_block's records). Rows are passed by value (eager).
[[nodiscard]] std::size_t gdp_fold_scratch_bytes(const Config& c, std::int32_t width);
void gdp_verify_fold(const Config& c, const GdpWeights& m, const GdnReplayRecordLayer& rec,
                     std::int32_t width, std::span<const ops::GdnReplayFoldRow> rows,
                     LinearAttentionStatePool& pool, std::uint32_t layer, DeviceSpan scratch,
                     DeviceExecutionView exec);
// Embeds, runs every block, returns final_norm(readout(streams)) carved from `work`.
Tensor forward_nemochonk(const Pass& pass, const Model& model, DeviceArena& work, const Tensor& ids,
                         const Tensor& pos, const Bindings& state,
                         ops::Gemma4AttentionEnvelope envelope, DeviceContext& device);

} // namespace ninferno::models::nemotron_h
