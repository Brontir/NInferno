#pragma once
// NemoChonk's forward pieces (pass_nemochonk.cu, #1608).

#include "models/nemotron_h/pass.h"

#include <cstddef>

namespace ninferno::models::nemotron_h {

void wide_read_norm(const Tensor& streams, const Tensor& logit, const Tensor& norm, float eps,
                    Tensor& out, cudaStream_t stream);
void wide_write(Tensor& streams, const WidePort& port, float max_forget, const Tensor& u,
                cudaStream_t stream);
void wide_init(const Tensor& embedded, Tensor& streams, cudaStream_t stream);
void relu2_inplace(Tensor& x, float clamp, cudaStream_t stream);
void gdp_block(DeviceArena& work, const Config& c, const Layer& layer, const Tensor& input,
               const Bindings& state, Tensor& u, DeviceContext& device);
void shortcut_moe(DeviceArena& work, const Config& c, const ShortcutMoe& m, const Tensor& routed_in,
                  const Tensor& shared_in, Tensor& u, cudaStream_t stream, bool pdl);
// The activations and Op capacities NemoChonk's forward adds to Pass::workspace_bytes.
[[nodiscard]] std::size_t nemochonk_workspace_bytes(const Model& model, std::int32_t tokens);
// Embeds, runs every block, returns final_norm(readout(streams)) carved from `work`.
Tensor forward_nemochonk(const Pass& pass, const Model& model, DeviceArena& work, const Tensor& ids,
                         const Tensor& pos, const Bindings& state,
                         ops::Gemma4AttentionEnvelope envelope, DeviceContext& device);

} // namespace ninferno::models::nemotron_h
