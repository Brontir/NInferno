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
    X(GgmlIq3S, wide::Iq3S)                                                                        \
    X(GgmlIq2S, wide::Iq2S)                                                                        \
    X(GgmlIq2Xs, wide::Iq2Xs)                                                                      \
    X(GgmlIq2Xxs, wide::Iq2Xxs)                                                                    \
    X(GgmlIq1S, wide::Iq1S)                                                                        \
    X(GgmlIq1M, wide::Iq1M)                                                                        \
    X(U4Zp, wide::U4Zp<128>)                                                                       \
    X(U4ZpG64, wide::U4Zp<64>)                                                                     \
    X(U4ZpG32, wide::U4Zp<32>)                                                                     \
    X(Nvfp4, wide::Nvfp4<false>)                                                                   \
    X(Bf16, wide::Bf16<false>)                                                                     \
    X(Fp8, wide::Fp8RowBf16)                                                                       \
    X(Fp8RowF32, wide::Fp8RowF32)                                                                  \
    X(Fp8B128, wide::Fp8Block128)

namespace ninferno::ops::detail::generic {

// Whether a weight format has a wide codec (NINFERNO_WIDE_CODECS).
[[nodiscard]] bool wide_supports(QType qtype);
[[nodiscard]] bool wide_compiled(WeightCodec codec) noexcept;

// Whether the tile takes a codec's rows that end inside a superblock, at a whole quarter of it
// (wide::ShortRows). ggml gives a K-quant's tensor of such rows one of these formats.
[[nodiscard]] constexpr bool wide_short_rows(WeightCodec codec) noexcept {
    return codec == WeightCodec::Q8 || codec == WeightCodec::GgmlQ40 ||
           codec == WeightCodec::Nvfp4 || codec == WeightCodec::Bf16 || codec == WeightCodec::Fp8 ||
           codec == WeightCodec::Fp8RowF32 || codec == WeightCodec::Fp8B128;
}

// Whether the tile takes rows of k values of a format.
[[nodiscard]] bool wide_takes_k(QType qtype, std::int32_t k);

// The launch of `tokens` tokens (a pass at most) into `rows` output rows on the current device.
// SwiGLU's gate and up rows are both the grid's, interleaved in eights, so one lane holds the two
// factors of an output.
[[nodiscard]] WideGrid wide_launch_grid(std::int32_t k, std::int32_t rows, Epilogue epilogue,
                                        std::int32_t tokens);

// What a call of `tokens` tokens takes of the workspace, in bytes: its widest pass.
[[nodiscard]] std::size_t wide_workspace_bytes(std::int32_t k, std::int32_t rows, Epilogue epilogue,
                                               std::int32_t tokens);
// The most a call of `min_tokens` to `max_tokens` takes where the prefill profile gives it the tile
// (wide_prefill_route); 0 where it gives none (`weight` null: the format and K decide).
[[nodiscard]] std::size_t wide_capacity_bytes(const Problem& problem, const Weight* weight,
                                              std::int32_t min_tokens, std::int32_t max_tokens);

// The tile for a call of the prefill profile, where it takes the weight. The ring tile's rule comes
// first (ring_prefill_route) and takes the calls one pass of it holds; `tokens` is what the profile
// asks for, kPrefillBandMinTokens at least.
[[nodiscard]] std::optional<Route> wide_prefill_route(const Problem& problem, const Weight& weight,
                                                      std::int32_t tokens);

// Beside the four-bit products an NVFP4 matrix of this many output rows or more runs on another
// tile, its activation as two FP4 rows (ops/fp4_pairs/fp4_pairs.cu, decision 455). One of fewer
// fills too few of its CTAs: 256 rows took 20 us for 10 of a short call. By the shape alone, so
// that a token's bytes do not depend on the call's width.
inline constexpr std::int32_t kFp4PairRows = 1024;
[[nodiscard]] bool fp4_pairs_take(WeightCodec codec, Epilogue epilogue, std::int32_t rows);

// Tokens whose first rows lie together in that activation, before their second ones.
inline constexpr int kFp4PairGroup = 8;

[[nodiscard]] constexpr std::int32_t fp4_pair_rows(std::int32_t tokens) noexcept {
    return (tokens + kFp4PairGroup - 1) / kFp4PairGroup * (2 * kFp4PairGroup);
}

// What a call of it uses, never more than wide_workspace_bytes (two codes and their scales take two
// bytes a value, as FP16 does), which is what the plans hold for it; and a pass of it.
[[nodiscard]] std::size_t fp4_pair_workspace_bytes(std::int32_t k, std::int32_t tokens);
void launch_fp4_pairs(Epilogue epilogue, const GemmArgs& args, WorkspaceArena* workspace,
                      cudaStream_t stream);

// Runs the tile: the launch that prepares the activation in `workspace`, then the tile's own. Under
// a kernel describe (kernel_describe_target) it describes the first pass's tile and reads no
// workspace.
void launch_wide(WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                 WorkspaceArena* workspace, cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
