#pragma once

// FP8 E4M3 weights times E4M3 activations on the E4M3 MMA, a prefill call's route where the chip
// has it: 128x128-block-scaled weights with activations scaled per token and 128 values
// (generic_fp8_block.cu, #1254), and weights with one multiplier a row with activations scaled per
// token (generic_fp8_row.cu).

#include "core/arena.h"
#include "ops/generic/generic_gemm.h"
#include "ninferno/ops/linear.h"

#include "core/cuda_stream.h"

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic {

// A K tile (a block-scaled weight's scale block), and the weight rows of the family's narrow tile
// (SwiGLU: half of them gate, half up).
inline constexpr int kFp8BlockK    = 128;
inline constexpr int kFp8BlockRows = 128;

// Whether FP8 weights of this format have one multiplier a row, and the family's tile for them.
[[nodiscard]] constexpr bool fp8_row_scaled(QType qtype) noexcept {
    return qtype == QType::FP8_E4M3FN_ROW_BF16 || qtype == QType::FP8_E4M3FN_ROW_F32;
}

// Whether a call under this policy may read a row-scaled weight's activations in E4M3 here: where
// the policy allows four bits, on a build and board that run W4A4. A model whose NVFP4 matrices
// read their activations in four bits hands its FP8 ones that policy (qwen3_5/model.cpp). Beside
// that step this one is small: it adds 3 % to the divergence of Qwen3.6-35B-A3B NVFP4 from its
// exact mode on an RTX 5090, and 56 % on an RTX 4090, which has no W4A4 (decision 335).
[[nodiscard]] bool fp8_row_a8_policy(LinearPolicy policy);

// A call of this format, policy, K and token count can take the route (Fp8BlockMma): FP8 under a
// policy that allows int8/FP8 activations (a row-scaled weight: fp8_row_a8_policy), a chip with the
// E4M3 MMA (DeviceFeatures::mma_fp8), no route probe forcing A16, outside the invariant profile, K
// whole 128-value blocks and a prefill-band width (kPrefillBandMinTokens). The selector's rule adds
// the prefill profile (route_authorities.cpp fp8_block_rule) and resolve_route the call's layout.
[[nodiscard]] bool fp8_block_a8_admits(QType qtype, LinearPolicy policy, std::int32_t k,
                                       std::int32_t tokens);

// The workspace of one call of `tokens` tokens and K = k: the activation codes and the scales of a
// block-scaled weight's call (a row-scaled one's has fewer).
[[nodiscard]] std::size_t fp8_block_a8_workspace_bytes(std::int32_t k, std::int32_t tokens);

// The call's shape fits the kernel's tiles: K whole 128-value blocks, rows in whole tiles (128;
// SwiGLU 64 gate rows), a 128-aligned (SwiGLU 64) first row and up offset, an 8-byte aligned
// activation with a token stride of whole 4-value runs.
[[nodiscard]] bool fp8_block_a8_shape(const GemmArgs& args, Epilogue epilogue);

// The calls that took the route since the process started (tests: the route ran, not the A16 one).
[[nodiscard]] std::uint64_t fp8_block_a8_call_count() noexcept;
void note_fp8_block_a8_call() noexcept;

// Quantizes the activation into `workspace` and runs the tile kernel (Store, AddResidual, SwiGlu).
// Under a kernel describe (kernel_describe_target) it only describes the tile: no workspace then.
void launch_fp8_block_a8(Epilogue epilogue, const GemmArgs& args, WorkspaceArena* workspace,
                         cudaStream_t stream);

// The same for a weight with one multiplier a row, FP32 (`f32_scales`) or BF16.
void launch_fp8_row_a8(int schedule, Epilogue epilogue, const GemmArgs& args, bool f32_scales,
                       WorkspaceArena* workspace, cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
