#pragma once

// The forms of ops::qwen4_hc_mix (ninferno/ops/qwen4_hc.h), for the bench that measures one against
// another. The Op takes the form qwen4_hc_form names for the call.

#include "ninferno/ops/qwen4_hc.h"

#include <cstdint>

namespace ninferno::ops::detail {

// Fused: the entry, norm and down projection in one kernel, the up projection and the gate in
// another, FP32. Int8: the same split on int8 tiles, BF16 ones for BF16 weights (int8_mix.h).
// Unfused: the entry and norm kernel, linear() for down and up, and the two elementwise kernels.
// Each takes any T.
enum class Qwen4HcForm : std::uint8_t { Fused, Int8, Unfused };

[[nodiscard]] Qwen4HcForm qwen4_hc_form(const Qwen4HcMixWeights& weights, LinearPolicy policy,
                                        std::int32_t tokens);

// The weights the form's kernels take. Fused and Int8: rank 256 (kQwen4HcRank) with the inject rows
// (if any) merged into down; Int8 also a Q8_0 or BF16 down, on a board whose tensor cores take the
// weights' formats.
[[nodiscard]] bool qwen4_hc_takes(Qwen4HcForm form, const Qwen4HcMixWeights& weights);

// Of a call of the form of at most max_tokens columns.
[[nodiscard]] std::size_t qwen4_hc_form_workspace_bytes(Qwen4HcForm form, std::int32_t hidden,
                                                        const Qwen4HcMixWeights& weights,
                                                        LinearPolicy policy,
                                                        std::int32_t max_tokens);

void qwen4_hc_mix_form(Qwen4HcForm form, const Qwen4HcEntryInputs& entry,
                       const Qwen4HcMixWeights& weights, float eps, LinearPolicy policy,
                       Qwen4HcMixOutputs& out, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace ninferno::ops::detail
