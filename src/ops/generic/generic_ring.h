#pragma once

// The int8 ring tile of the speculative-verify widths (Family::RingMma, generic_ring.cuh): which
// calls take it, the workspace a call reads, and its launch. ring_refusal, its admission of a
// weight, is declared with the other families' (generic_gemm.h).

#include "core/arena.h"
#include "core/cuda_stream.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring_shape.h"

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic {

// The narrowest call the tile is a candidate for, past the four tokens R8 and the vector kernel
// verify. The widest is one pass over the weight, kRingMaxColumns tokens; a launch takes any width,
// that many tokens at a time.
inline constexpr std::int32_t kRingMinTokens = kMmqMinTokens;

// Whether a weight format has a ring codec (NINFERNO_RING_CODECS, compiled_codecs.h).
[[nodiscard]] bool ring_supports(QType qtype);

// The launch of `tokens` tokens (kRingMaxColumns at most) on the current device: ring_shape of its
// board, the tiles of the grid of weight rows (SwiGLU's gate and up rows interleaved in eights, so
// one lane holds both factors of an output) and the token columns.
struct RingLaunch {
    RingShape shape;
    int tiles   = 0;
    int columns = 0;
};

[[nodiscard]] RingLaunch ring_launch(std::int32_t k, std::int32_t rows, Epilogue epilogue,
                                     std::int32_t tokens);

// The planes a launch takes from the workspace (ring::Activation), in bytes and in the order it
// allocates them, each 256-aligned. The sums are counted for every format: a sixteenth of the
// codes. The parts' sums and flags are 0 where K is not split.
struct RingPlanes {
    std::size_t codes = 0, scales = 0, sums = 0, parts = 0, flags = 0;
};

[[nodiscard]] RingPlanes ring_planes(const RingLaunch& launch, std::int32_t k);
// Their bytes for a call of any width.
[[nodiscard]] std::size_t ring_workspace_bytes(std::int32_t k, std::int32_t rows, Epilogue epilogue,
                                               std::int32_t tokens);
// The most a call of [min_tokens, max_tokens] takes at the tile's own widths; 0 where the tile
// takes none of them (`weight` null: the format, policy and K decide).
[[nodiscard]] std::size_t ring_capacity_bytes(const Problem& problem, const Weight* weight,
                                              std::int32_t min_tokens, std::int32_t max_tokens);

// Quantizes the activation into `workspace` and runs the tile. Under a kernel describe
// (kernel_describe_target) it describes the first slice's tile and reads no workspace.
void launch_ring(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                 WorkspaceArena* workspace, cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
