#pragma once

// The two forms of ops::qwen4_hc_mix (ninferno/ops/qwen4_hc.h), for the bench that measures one
// against the other. The Op takes the form qwen4_hc_form names for the call's width.

#include "ninferno/ops/qwen4_hc.h"

#include <cstdint>

namespace ninferno::ops::detail {

// Fused: the entry, norm and down projection in one kernel, the up projection and the gate in
// another. Unfused: the entry and norm kernel, linear() for down and up, and the two elementwise
// kernels. Both take any T.
enum class Qwen4HcForm : std::uint8_t { Fused, Unfused };

[[nodiscard]] Qwen4HcForm qwen4_hc_form(std::int32_t tokens);

// The fused kernels' weights: rank 256 (kQwen4HcRank) with the inject rows (if any) merged into
// down. Others take the unfused form.
[[nodiscard]] bool qwen4_hc_fusable(const Qwen4HcMixWeights& weights) noexcept;

void qwen4_hc_mix_form(Qwen4HcForm form, const Qwen4HcEntryInputs& entry,
                       const Qwen4HcMixWeights& weights, float eps, LinearPolicy policy,
                       Qwen4HcMixOutputs& out, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninferno::ops::detail
