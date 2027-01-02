#pragma once

#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "ninferno/ops/gated_delta_net.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace ninferno::ops::detail::gated_delta_net {

struct alignas(16) GdnReplayFoldKernelRow {
    std::int32_t source_state_slot;
    std::int32_t destination_state_slot;
    std::int32_t commit_columns;
    std::int32_t last_column = 0; // GdnReplayFoldRow
};

struct alignas(16) GdnReplayFoldKernelRows {
    GdnReplayFoldKernelRow row[8];
};

void launch_recurrent(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                      const Tensor& beta, float scale, bool normalize_qk, Tensor& ssm_state,
                      Tensor& out, cudaStream_t stream);

// state_loads_early: the state loads may go out under the previous kernel's tail (PDL); false
// when that kernel writes the state.
void launch_recurrent_inout(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                            const Tensor& beta, float scale, bool normalize_qk,
                            const Tensor& ssm_state_in, Tensor& ssm_state_out, Tensor& out,
                            cudaStream_t stream, bool state_loads_early = true);

void launch_recurrent_batch_update(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   bool normalize_qk, Tensor& ssm_states,
                                   const Tensor& source_state_slots,
                                   const Tensor& destination_state_slots, Tensor& out,
                                   cudaStream_t stream, bool state_loads_early = true);

void launch_mix_record(const GdnMixRecord& record, WorkspaceArena& workspace, cudaStream_t stream);

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                        cudaStream_t stream);

// The slot's state folded from what it owes: `columns` transitions kept at `place`.
void launch_owed_fold(const GdnReplayRecords& owed, LinearAttentionStateAllLayersView states,
                      std::int32_t slot, std::int32_t place, std::int32_t columns,
                      cudaStream_t stream);

// GdnOwedFolds::owe. `owed` has the places' planes (and no convolution rows), `words` the slots'.
void launch_owe(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                const GdnReplayFoldKernelRows& rows, const std::int32_t (&places)[8],
                std::int32_t active_rows, const GdnReplayRecords& owed, const Tensor& words,
                cudaStream_t stream);

void launch_gdp_decode(const GdpPlanes& in, Tensor& states, const Tensor& slots, Tensor& out,
                       cudaStream_t stream);

void launch_gdp_prefill(const GdpPlanes& in, Tensor& states, const Tensor& slots, int steps,
                        Tensor& out, cudaStream_t stream);

void launch_gdp_verify(const GdpPlanes& in, const Tensor& states, const Tensor& slots, int steps,
                       int value_dim, Tensor& out, cudaStream_t stream);

void launch_gdp_commit(const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& beta,
                       const Tensor& source, Tensor& destination, cudaStream_t stream);

} // namespace ninferno::ops::detail::gated_delta_net
