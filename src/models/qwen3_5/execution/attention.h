#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/execution/parameter_types.h"

namespace ninferno::models::qwen3_5::execution {

[[nodiscard]] std::size_t
attention_projection_workspace_bytes(const AttentionParameters& parameters, std::int32_t first,
                                     std::int32_t last);
void attention_projection(const Tensor& hidden, const AttentionParameters& parameters,
                          Tensor& query, Tensor& gate, Tensor& key, Tensor& value,
                          WorkspaceArena& workspace, cudaStream_t stream);

// The keys and values alone, of columns whose queries nobody asks: the two published matrices where
// the projection keeps them apart, else the whole of it, its queries and gates into scratch.
[[nodiscard]] std::size_t
attention_kv_projection_workspace_bytes(const AttentionParameters& parameters,
                                        const AttentionConfig& attention, std::int32_t columns);
void attention_kv_projection(const Tensor& hidden, const AttentionParameters& parameters,
                             const AttentionConfig& attention, Tensor& key, Tensor& value,
                             WorkspaceArena& workspace, cudaStream_t stream);

void text_rope(const Tensor& positions, const RopeConfig& config, Tensor& query,
               DeviceExecutionView execution);
void text_rope(const Tensor& positions, const RopeConfig& config, Tensor& query, Tensor& key,
               DeviceExecutionView execution);

[[nodiscard]] bool fused_text_qk_norm_rope(const Tensor& positions, const RopeConfig& rope,
                                           const AttentionConfig& attention, float rms_norm_eps,
                                           std::int32_t tokens);

[[nodiscard]] bool supports_text_plane_rope(const Tensor& positions, const RopeConfig& rope,
                                            float eps);

void text_plane_norm_rope(const Tensor& positions, const RopeConfig& rope, float eps,
                          const Tensor& gain, const Tensor& input, Tensor& out,
                          DeviceExecutionView execution);

// Normalize q and k and rotate them. Where the fused Op covers the geometry this is one graph node
// instead of three; everywhere else it is the three calls it replaces, which are the same
// arithmetic bit for bit. It chooses a schedule, not a result.
void text_qk_norm_rope(const Tensor& positions, const RopeConfig& rope,
                       const AttentionConfig& attention, float rms_norm_eps,
                       const Tensor& q_norm_weight, const Tensor& k_norm_weight,
                       const Tensor& query, const Tensor& key, Tensor& normalized_query,
                       Tensor& normalized_key, DeviceExecutionView execution);

} // namespace ninferno::models::qwen3_5::execution
