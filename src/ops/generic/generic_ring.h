#pragma once

// The int8 ring tile of the speculative-verify widths (Family::RingMma, generic_ring.cuh): which
// calls take it, the workspace a call reads, and its launch. ring_refusal, its admission of a
// weight, is declared with the other families' (generic_gemm.h).

#include "core/arena.h"
#include "core/cuda_stream.h"
#include "ops/generic/generic_gemm.h"
#include "ops/generic/generic_ring_compiled.h"
#include "ops/generic/generic_ring_shape.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic {

// The narrowest call a duel times the tile for. Below the rule's first width
// (ring_verify_min_tokens) nothing but a board's own timing gives it a call: there it leads the
// vector kernel and R8 on some formats and boards and trails them on others. At one token it leads
// nowhere alone, and beside a companion the rounds decide (rounds_tile). The widest is one pass
// over the weight, ring_pass_tokens; a launch takes any width, a pass at a time.
inline constexpr std::int32_t kRingMinTokens = 2;

// Whether a weight format has a ring codec (NINFERNO_RING_CODECS, generic_ring_compiled.h).
[[nodiscard]] bool ring_supports(QType qtype);
// Whether the tile's units cut rows of `k` weights: in whole superblocks, two of them and more.
[[nodiscard]] bool ring_k(std::int32_t k);
// Whether a device answers and has the tile's instructions: its grid, and so its workspace, is the
// board's (device_class, a selector's substitute included).
[[nodiscard]] bool ring_on_device();

// Whether the schedule runs a kernel of its own for a call of `tokens` tokens in a build of `arch`,
// by its first pass: kRingSplit does at some widths (ring_split_compiled), the others at every one.
[[nodiscard]] bool ring_schedule_runs(int schedule, QType qtype, std::int32_t tokens,
                                      int arch = kRingBuildArch);

// The width from which the tile takes a verify of the format whole on `board`, ahead of what ranks
// a call's routes (ring_verify_schedule); below it the tile is one candidate of the ranking. The
// one place that says so. nullopt: every call is ranked.
[[nodiscard]] std::optional<std::int32_t> ring_verify_min_tokens(const DeviceClass& board,
                                                                 QType qtype);

// The widest call another route may still lead the tile at: one tile of eight columns, where a row
// a warp (R8, the vector kernel) does. To it a duel (route_duel.h) stands over the rule and over
// the ranking; past it the tile takes the formats of the rule and no others.
inline constexpr std::int32_t kRingContestedTokens = 8;

// The first width at which the tile takes the int4 weights with zero points on RTX 40, where it is
// no candidate below either, until #2685: a 12288x4096 SwiGLU, the shape of Qwen3.5 9B and Qwen3
// 8B, has its gate and up rows 24 MiB apart, and the tile of 32 rows reads them a third slower on
// an RTX 4090. An RTX 3090 and an RTX 5070 Ti do not show it and go by the rule (DECISIONS 497).
inline constexpr std::int32_t kRingU4ZpTokens = 17;

// The next launch of a call with `tokens` tokens to go into `rows` output rows on the current
// device: all of them where a pass takes them. SwiGLU's gate and up rows are both the grid's,
// interleaved in eights, so one lane holds the two factors of an output.
struct RingLaunch {
    RingCodec codec;
    RingTile tile;
    RingGrid grid;
    // The bytes of 256 values of a weight row in the format's planes: codes, high, scales.
    std::array<std::int32_t, 3> plane_bytes{};
    // The passes of the call in it, each on grid.ctas / passes shares (ring_passes_together).
    int passes = 1;
    // Whether the tile quantizes its activation itself, a launch fewer: where it can (ring_direct)
    // and the board's memory leaves the tile the time (ring_hides_quantizer).
    bool direct = false;
    // The shared memory a CTA asks for (ring_block_bytes): the tile's, or what leaves an SM room
    // for the CTAs it is to have and no more.
    int block_bytes = 0;
};

// The current device as the tile's geometry takes a board (RingBoard).
[[nodiscard]] RingBoard ring_board(const DeviceClass& board);

[[nodiscard]] RingLaunch ring_launch(int schedule, WeightCodec codec, std::int32_t k,
                                     std::int32_t rows, Epilogue epilogue, std::int32_t tokens);

// Whether the schedule's tile takes a verify of the width whole on the current device
// (ring_verify_pays): enough work for its CTAs, those of the tile its architecture compiles.
[[nodiscard]] bool ring_verify_takes(int schedule, WeightCodec codec, std::int32_t k,
                                     std::int32_t rows, Epilogue epilogue, std::int32_t tokens);

// What the format's codec costs the tile's warps, for a price of the call (route_analyzer.cpp).
[[nodiscard]] RingWork ring_work(WeightCodec codec);
// The codec's shape in shared memory; both throw std::invalid_argument for one the ring lacks.
[[nodiscard]] RingCodec ring_codec(WeightCodec codec);

// The planes a launch takes from the workspace (ring::Activation), in bytes and in the order it
// allocates them, each 256-aligned; no group sums for a codec without mins. Those of its passes one
// after another in each plane but the parts, which are the CTAs'. A tile that quantizes its
// activation itself takes none, its parts being the arena's signals.
struct RingPlanes {
    std::size_t codes = 0, scales = 0, sums = 0, parts = 0;
};

[[nodiscard]] RingPlanes ring_planes(const RingLaunch& launch, std::int32_t k);
// Their bytes for a call of any width.
[[nodiscard]] std::size_t ring_workspace_bytes(int schedule, WeightCodec codec, std::int32_t k,
                                               std::int32_t rows, Epilogue epilogue,
                                               std::int32_t tokens);
// The most a call of [min_tokens, max_tokens] takes on the schedules the dispatch can give it at
// its width (ring_dispatched); 0 where the tile takes none of them (`weight` null: the format,
// policy and K decide).
[[nodiscard]] std::size_t ring_capacity_bytes(const Problem& problem, const Weight* weight,
                                              std::int32_t min_tokens, std::int32_t max_tokens);

// The signals (ArenaPage) with which every tile that can (ring_direct) quantizes its activation
// itself on the current device, in bytes; 0 where the device does not run the family.
// A launch whose arena has fewer takes them from its workspace (launch_pass).
[[nodiscard]] std::size_t ring_signal_bytes();

// Runs the tile on the activation, quantized into `workspace` by a launch before it or by the tile.
// Under a kernel describe (kernel_describe_target) it describes the first pass's tile and reads no
// workspace.
void launch_ring(int schedule, WeightCodec codec, Epilogue epilogue, const GemmArgs& args,
                 WorkspaceArena* workspace, cudaStream_t stream);

} // namespace ninferno::ops::detail::generic
