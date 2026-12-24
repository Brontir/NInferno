#pragma once

// The narrow calls of the invariant route profile (narrow.cuh): which calls take its two kernels,
// what they keep in the workspace, their launch. Every other call of the profile, and one whose
// arena is short of room, runs on the prefill kernel: the same bytes.

#include "core/arena.h"
#include "ops/softmax_attention/gemma4/launch.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops {

// The most batch rows a launch takes.
inline constexpr int kGemma4NarrowBatch = 16;

// The first kernel's CTA: `Tiles` key tiles of 32 rows, a warp each, their row scales, and two sets
// of largest scores: the CTA's tiles' and those of the chunks before, sixteen rows a warp.
template <int D, bool Fp8>
struct Gemma4WeighTile {
    static constexpr int KeyBytes = 32 * D * (Fp8 ? 1 : 2);
    static constexpr int Tiles    = KeyBytes > 16384 ? 2 : 4;
    static constexpr int Threads  = Tiles * 32;
    static constexpr int ScalesAt = Tiles * KeyBytes;
    static constexpr int PeaksAt  = ScalesAt + (Fp8 ? Tiles * 32 * 4 : 0);
    static constexpr int Bytes    = PeaksAt + 2 * 2 * Tiles * 16 * 4;
};

// The second kernel's CTA: `Dims` head dims of a KV head, eight a chain warp, and a ring of
// `Stages` steps of four key tiles: their values, row scales and weight records.
template <bool Fp8, int Stages>
struct Gemma4StreamTile {
    static constexpr int Dims        = 32;
    static constexpr int Tiles       = 4; // a step, a helper warp each
    static constexpr int Threads     = (Tiles + Dims / 8) * 32;
    static constexpr int RowBytes    = Dims * (Fp8 ? 1 : 2);
    static constexpr int KeyBytes    = 32 * RowBytes; // a key tile's values
    static constexpr int RecordBytes = 3 * 32 * 16;   // and its weights (Gemma4NarrowMemory)
    static constexpr int WeightsAt   = Tiles * KeyBytes;
    static constexpr int ScalesAt    = WeightsAt + Tiles * RecordBytes;
    static constexpr int StageBytes  = ScalesAt + (Fp8 ? Tiles * 32 * 4 : 0);
    static constexpr int Bytes       = Stages * StageBytes;
    static constexpr int Chunks      = RowBytes / 16; // of a key's values
    static_assert(Chunks == 2 || Chunks == 4);
};

namespace detail {

// Whether a call of `tokens` tokens is one of theirs: a causal layer of head width 256 or 512, its
// KV heads and their group a power of two, without sinks, in a build of sm_80 or newer.
[[nodiscard]] bool gemma4_narrow_takes(std::int32_t head_dim, std::int32_t q_heads,
                                       std::int32_t kv_heads, std::int32_t tokens, bool block,
                                       bool sinks);

// The workspace of a launch of `batch` batch rows of such calls, whose positions stay below
// `visible_keys`: with room for their signals, which an arena may lack in its page
// (gemma4_narrow_signal_bytes of them).
[[nodiscard]] std::size_t gemma4_narrow_bytes(std::int32_t head_dim, std::int32_t q_heads,
                                              std::int32_t kv_heads, std::int32_t window,
                                              std::int32_t visible_keys, std::int32_t tokens,
                                              std::int32_t batch = 1);
[[nodiscard]] std::size_t gemma4_narrow_signal_bytes(std::int32_t head_dim, std::int32_t q_heads,
                                                     std::int32_t kv_heads, std::int32_t window,
                                                     std::int32_t visible_keys, std::int32_t tokens,
                                                     std::int32_t batch = 1);

// Runs the call, as many batch rows a launch as the workspace holds; false, and nothing run, where
// it does not hold one or the keys are too few for two kernels.
[[nodiscard]] bool gemma4_narrow_launch(const Gemma4AttentionLaunch& launch, std::int32_t batch,
                                        std::int32_t visible_keys, WorkspaceArena& workspace,
                                        cudaStream_t stream);

} // namespace detail
} // namespace ninferno::ops
