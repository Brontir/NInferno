#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/execution/parameter_types.h"

namespace ninferno::models::qwen3_5::execution {

[[nodiscard]] std::size_t mtp_projection_workspace_bytes(const MtpProjectionParameters& parameters,
                                                         const AttentionConfig& config,
                                                         std::int32_t first, std::int32_t last);
[[nodiscard]] std::size_t mtp_kv_workspace_bytes(const MtpProjectionParameters& parameters,
                                                 const AttentionConfig& config, std::int32_t first,
                                                 std::int32_t last);
[[nodiscard]] std::size_t mtp_query_gate_workspace_bytes(const MtpProjectionParameters& parameters,
                                                         const AttentionConfig& config,
                                                         std::int32_t first, std::int32_t last);

struct MtpTextNormalization {
    const Tensor& positions;
    const RopeConfig& rope;
    const Tensor& query_gain;
    const Tensor& key_gain;
    float eps;
};

// True if the packed projection also wrote the normalized and rotated
// Q/K requested by norm. False leaves ordinary projected Q/K.
bool mtp_projection(const Tensor& hidden, const MtpProjectionParameters& parameters,
                    const AttentionConfig& config, Tensor& query, Tensor& gate, Tensor& key,
                    Tensor& value, WorkspaceArena& workspace, cudaStream_t stream,
                    const MtpTextNormalization* norm = nullptr);
// True if the requested K normalization and rotation have run.
bool mtp_kv_projection(const Tensor& hidden, const MtpProjectionParameters& parameters,
                       const AttentionConfig& config, Tensor& key, Tensor& value,
                       WorkspaceArena& workspace, cudaStream_t stream,
                       const MtpTextNormalization* norm = nullptr);
void mtp_query_gate_projection(const Tensor& hidden, const MtpProjectionParameters& parameters,
                               const AttentionConfig& config, Tensor& query, Tensor& gate,
                               WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninferno::models::qwen3_5::execution
