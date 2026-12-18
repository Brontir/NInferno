#pragma once
// NemoChonk's forward pieces (pass_nemochonk.cu, #1608).

#include "models/nemotron_h/pass.h"

#include "ninferno/ops/gdn_replay.h"

#include <cstddef>
#include <span>

namespace ninferno::models::nemotron_h {

void wide_read_norm(const Tensor& streams, const Tensor& logit, const Tensor& norm, float eps,
                    Tensor& out, cudaStream_t stream);
void wide_write(Tensor& streams, const WidePort& port, float max_forget, const Tensor& u,
                cudaStream_t stream);
void wide_init(const Tensor& embedded, Tensor& streams, cudaStream_t stream);
void relu2_inplace(Tensor& x, float clamp, cudaStream_t stream);
void add_inplace(Tensor& x, const Tensor& y, cudaStream_t stream);
void gdp_block(DeviceArena& work, const Config& c, const Layer& layer, const Tensor& input,
               const Bindings& state, Tensor& u, DeviceContext& device);
void shortcut_moe(DeviceArena& work, const Config& c, const ShortcutMoe& m, const Tensor& routed_in,
                  const Tensor& shared_in, Tensor& u, cudaStream_t stream, bool pdl);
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
