#pragma once

// The wide tile of the prefill calls (Family::WideMma, generic_wide.cuh): which weights it takes,
// the workspace of a call, its launch. wide_refusal, its admission of a weight, is declared with
// the other families' (generic_gemm.h).

#include "core/arena.h"
#include "core/cuda_stream.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_wide_shape.h"

#include <cstddef>
#include <cstdint>

// X(CODEC, TYPE): the codecs the tile is compiled for. CODEC is a WeightCodec enumerator, TYPE its
// codec in generic_wide_codecs.cuh, spelled only where a launch file expands the list.
#define NINFERNO_WIDE_CODECS(X)                                                                    \
    X(GgmlQ4K, wide::Q45K<4>)                                                                      \
    X(GgmlQ5K, wide::Q45K<5>)                                                                      \
    X(GgmlQ6K, wide::Q6K)                                                                          \
    X(GgmlQ3K, wide::Q3K)                                                                          \
    X(GgmlQ2K, wide::Q2K)                                                                          \
    X(Q8, wide::Q8)                                                                                \
    X(GgmlQ40, wide::Q40)                                                                          \
    X(GgmlIq4Nl, wide::Iq4Nl)                                                                      \
    X(GgmlIq4Xs, wide::Iq4Xs)                                                                      \
    X(GgmlIq3Xxs, wide::Iq3Xxs)                                                                    \
    X(GgmlIq3S, wide::Iq3S)

namespace ninferno::ops::detail::generic {

// Whether a weight format has a wide codec (NINFERNO_WIDE_CODECS).
[[nodiscard]] bool wide_supports(QType qtype);
[[nodiscard]] bool wide_compiled(WeightCodec codec) noexcept;

// The most tokens of a launch: a call of more runs a pass at a time, so that its activation does
// not grow the workspace with it. A token's bytes are the same in any pass.
inline constexpr std::int32_t kWidePassTokens = 1024;

// The launch of `tokens` tokens (a pass at most) into `rows` output rows on the current device.
// SwiGLU's gate and up rows are both the grid's, interleaved in eights, so one lane holds the two
// factors of an output.
[[nodiscard]] WideGrid wide_launch_grid(std::int32_t k, std::int32_t rows, Epilogue epilogue,
                                        std::int32_t tokens);

// What a call of `tokens` tokens takes of the workspace, in bytes: its widest pass.
[[nodiscard]] std::size_t wide_workspace_bytes(std::int32_t k, std::int32_t rows, Epilogue epilogue,
                                               std::int32_t tokens);
// The most a call of up to `max_tokens` takes where the prefill profile gives it the tile
// (wide_prefill_route); 0 where it gives none (`weight` null: the format and K decide).
[[nodiscard]] std::size_t wide_capacity_bytes(const Problem& problem, const Weight* weight,
                                              std::int32_t max_tokens);

// The tile for a call of the prefill profile, where it takes the weight. The ring tile's rule comes
// first (ring_prefill_route) and takes the calls one pass of it holds; `tokens` is what the profile
// asks for, kPrefillBandMinTokens at least.
[[nodiscard]] std::optional<Route> wide_prefill_route(const Problem& problem, const Weight& weight,
                                                      std::int32_t tokens);

// Runs the tile: the launch that prepares the activation in `workspace`, then the tile's own. Under
// a kernel describe (kernel_describe_target) it describes the first pass's tile and reads no
// workspace.
void launch_wide(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                 WorkspaceArena* workspace, cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
