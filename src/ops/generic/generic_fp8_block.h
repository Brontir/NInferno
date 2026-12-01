#pragma once

// FP8 E4M3 128x128-block-scaled weights times E4M3 activations scaled per token and 128 values on
// the E4M3 MMA (generic_fp8_block.cu, #1254): a prefill call's route where the chip has the MMA.

#include "core/arena.h"
#include "ops/generic/generic_gemm.h"
#include "ninferno/ops/linear.h"

#include "core/cuda_stream.h"

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic {

// One scale block of K, and the weight rows of one tile (SwiGLU: half of them gate, half up).
inline constexpr int kFp8BlockK    = 128;
inline constexpr int kFp8BlockRows = 128;

// A call of this format, policy, K and token count can take the route (Fp8BlockMma): block-scaled
// FP8 under a policy that allows int8/FP8 activations, a chip with the E4M3 MMA
// (DeviceFeatures::mma_fp8), no route probe forcing A16, outside the invariant profile, K whole
// 128-value blocks and a prefill-band width (kPrefillBandMinTokens). The selector's rule adds the
// prefill profile (route_authorities.cpp fp8_block_rule) and resolve_route the call's layout.
[[nodiscard]] bool fp8_block_a8_admits(QType qtype, LinearPolicy policy, std::int32_t k,
                                       std::int32_t tokens);

// The workspace of one call of `tokens` tokens and K = k: the activation codes and scales.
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

} // namespace ninferno::ops::detail::generic
